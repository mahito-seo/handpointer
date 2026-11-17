"""視線の先にある、押せる部品（ボタン・リンクなど）を推定する。

視線の推定は数十ピクセルずれるため、小さなボタンには目だけでは届きにくい。
そこで macOS のアクセシビリティ情報から、視線のまわりにある押せる部品の
位置と大きさを集め、「利用者がどれを狙っているか」を確率で選ぶ。

  尤度   部品までの距離が、学習した視線のずれ（σ）に比べてどれだけ近いか
  事前   小さい部品ほど、視線だけでは当てにくいので補助の価値が高い

選んだ部品の中心へカーソルを寄せる。外れていても、顔の向きで動かせば直せる。

アクセシビリティの問い合わせは 1 回に数十ミリ秒かかることがあるので、
別スレッドで視線のまわりを調べ続け、結果を手元に置いておく。
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

# 押せる部品の役割。文字入力欄や表のような大きい部品は、中心へ寄せると邪魔なので入れない。
CLICKABLE_ROLES = {
    "AXButton", "AXLink", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton",
    "AXMenuItem", "AXMenuBarItem", "AXDisclosureTriangle", "AXComboBox", "AXIncrementor",
    "AXTab", "AXImage", "AXCell", "AXSegment",
}
# これより大きい部品は寄せない（中心が狙った場所とは限らない）。
MAX_SIDE = 260.0
MAX_AREA = 26000.0


@dataclass(frozen=True)
class Target:
    x: float
    y: float
    width: float
    height: float
    role: str = ""

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x + self.width / 2, self.y + self.height / 2])

    def distance(self, point) -> float:
        """点から部品の矩形までの距離。中にあれば 0。"""
        dx = max(self.x - point[0], 0.0, point[0] - (self.x + self.width))
        dy = max(self.y - point[1], 0.0, point[1] - (self.y + self.height))
        return math.hypot(dx, dy)


def choose_target(point, targets: list[Target], sigma: float, accept: float = 1.6) -> Target | None:
    """視線の位置から、狙っている可能性がいちばん高い部品を選ぶ。

    距離が σ の accept 倍より遠い部品は選ばない。
    """
    best, best_score = None, 0.0
    floor = math.exp(-0.5 * accept * accept)
    for target in targets:
        if target.width > MAX_SIDE or target.height > MAX_SIDE or target.width * target.height > MAX_AREA:
            continue
        likelihood = math.exp(-0.5 * (target.distance(point) / sigma) ** 2)
        if likelihood < floor:
            continue
        # 小さい部品ほど少し有利にする。入れ子の部品では内側（小さいほう）が選ばれる。
        prior = 1.0 / (1.0 + target.width * target.height / 6000.0) ** 0.25
        score = likelihood * prior
        if score > best_score:
            best, best_score = target, score
    return best


class TargetFinder:
    """視線のまわりにある部品を、別スレッドで集め続ける。"""

    # 問い合わせの間隔。相手のアプリにも処理をさせるので、詰めすぎない（0.12 秒では Mac 全体が重くなった）。
    def __init__(self, interval: float = 0.5, max_age: float = 1.2) -> None:
        self.interval = interval
        self.max_age = max_age
        self._lock = threading.Lock()
        self._request: tuple[np.ndarray, float] | None = None
        self._found: tuple[np.ndarray, float, list[Target]] | None = None
        self._stopping = False
        self._thread: threading.Thread | None = None

    def start(self) -> "TargetFinder":
        self._thread = threading.Thread(target=self._loop, name="handpointer-targets", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stopping = True

    def look(self, point, radius: float) -> None:
        """調べてほしい場所を伝える。次の周期でそのまわりを調べる。None なら調べるのをやめる。"""
        with self._lock:
            self._request = None if point is None else (np.asarray(point, dtype=np.float64).copy(), float(radius))

    def nearby(self, point, radius: float) -> list[Target]:
        """point の近くで最近集めた部品を返す。古い・遠い結果は使わない。"""
        with self._lock:
            found = self._found
        if found is None:
            return []
        center, stamp, targets = found
        if time.monotonic() - stamp > self.max_age or np.linalg.norm(center - point) > radius:
            return []
        return targets

    def _loop(self) -> None:
        from .pool import autorelease_pool

        while not self._stopping:
            with self._lock:
                request = self._request
            if request is not None:
                center, radius = request
                with autorelease_pool():
                    try:
                        targets = query_targets(center, radius)
                    except Exception:
                        targets = []
                with self._lock:
                    self._found = (center, time.monotonic(), targets)
            time.sleep(self.interval)


def _sample_points(center, radius: float) -> list[tuple[float, float]]:
    points = [(float(center[0]), float(center[1]))]
    for ring, count in ((0.6, 6),):
        for k in range(count):
            angle = 2 * math.pi * k / count
            points.append((center[0] + math.cos(angle) * radius * ring, center[1] + math.sin(angle) * radius * ring))
    return points


def query_targets(center, radius: float) -> list[Target]:
    """center のまわりの押せる部品をアクセシビリティ情報から集める。macOS 専用。"""
    if sys.platform != "darwin":
        return []
    from ApplicationServices import (
        AXUIElementCopyAttributeValue,
        AXUIElementCopyElementAtPosition,
        AXUIElementCreateSystemWide,
        AXValueGetValue,
        kAXValueCGPointType,
        kAXValueCGSizeType,
    )

    system = AXUIElementCreateSystemWide()

    def attribute(element, name):
        error, value = AXUIElementCopyAttributeValue(element, name, None)
        return None if error else value

    found: dict[tuple, Target] = {}
    for x, y in _sample_points(center, radius):
        error, element = AXUIElementCopyElementAtPosition(system, float(x), float(y), None)
        if error or element is None:
            continue
        # 文字やアイコンの部品が返ることが多いので、押せる親までたどる。
        for _ in range(4):
            role = attribute(element, "AXRole")
            if role in CLICKABLE_ROLES:
                position, size = attribute(element, "AXPosition"), attribute(element, "AXSize")
                if position is not None and size is not None:
                    p = AXValueGetValue(position, kAXValueCGPointType, None)[1]
                    s = AXValueGetValue(size, kAXValueCGSizeType, None)[1]
                    target = Target(float(p.x), float(p.y), float(s.width), float(s.height), str(role))
                    found[(round(target.x), round(target.y), round(target.width), round(target.height))] = target
                break
            element = attribute(element, "AXParent")
            if element is None:
                break
    return list(found.values())
