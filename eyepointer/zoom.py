"""細かい部品を押すための拡大鏡（ルーペ）の範囲。開け閉めはウィンクで行う（assist.py）。

手の震えで小さなボタンが押せないのを補う。拡大中は次の 2 つが同時に効く。

  見た目   カーソルのまわりを factor 倍に拡大して、近くの別の場所に表示する
  手の動き カーソルへ伝える手の動きをごく小さくする（assist.py の precision）

拡大はカーソルのまわりを覆わず、その上（入らなければ下）に出す。覆うと、macOS が
いちばん上に描く本物のカーソルと、拡大の中のカーソルの位置が食い違って見える。

勝手には閉じない。閉じるのはウィンクと追跡の終了のとき（assist.py）。
カーソルが範囲の端（follow_margin 以内）に近づいたら、範囲のほうを付いていかせる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ZoomConfig:
    factor: float = 3.0
    region: tuple[float, float] = (150.0, 96.0)  # 拡大する範囲の大きさ（px）
    gap: float = 24.0  # 拡大する範囲と拡大表示の間（px）
    follow_margin: float = 20.0


@dataclass
class ZoomEvent:
    opened: bool = False
    closed: bool = False
    reason: str = ""


class ZoomLens:
    def __init__(self, screen: tuple[int, int, int, int], config: ZoomConfig | None = None) -> None:
        self.cfg = config or ZoomConfig()
        self.screen = screen
        self.is_open = False
        self.center = np.zeros(2)

    # ---- 範囲 ---------------------------------------------------------

    def source_rect(self) -> tuple[float, float, float, float]:
        """拡大する範囲 (x, y, 幅, 高さ)。"""
        w, h = self.cfg.region
        x, y, sw, sh = self.screen
        left = min(max(self.center[0] - w / 2, x), x + sw - w)
        top = min(max(self.center[1] - h / 2, y), y + sh - h)
        return float(left), float(top), w, h

    def display_rect(self) -> tuple[float, float, float, float]:
        """拡大を表示する場所 (x, y, 幅, 高さ)。拡大する範囲の上、入らなければ下。"""
        sx, sy, sw, sh = self.source_rect()
        w, h = sw * self.cfg.factor, sh * self.cfg.factor
        x, y, screen_w, screen_h = self.screen
        top = sy - self.cfg.gap - h
        if top < y:
            top = sy + sh + self.cfg.gap
        left = min(max(sx + sw / 2 - w / 2, x), x + screen_w - w)
        return float(left), float(top), w, h

    def follow(self, cursor) -> None:
        """カーソルが範囲の端に近づいたら、範囲をずらして中に収める。"""
        margin = self.cfg.follow_margin
        for axis, size in enumerate(self.cfg.region):
            low = self.center[axis] - size / 2 + margin
            high = self.center[axis] + size / 2 - margin
            if cursor[axis] < low:
                self.center[axis] -= low - cursor[axis]
            elif cursor[axis] > high:
                self.center[axis] += cursor[axis] - high

    # ---- 開け閉め -----------------------------------------------------

    def open(self, center, now: float) -> ZoomEvent:
        self.is_open = True
        self.center = np.asarray(center, dtype=np.float64).copy()
        return ZoomEvent(opened=True)

    def close(self, now: float, reason: str) -> ZoomEvent:
        if not self.is_open:
            return ZoomEvent()
        self.is_open = False
        return ZoomEvent(closed=True, reason=reason)
