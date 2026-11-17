"""視線と顔の向きからカーソル位置を決める。

2 つの状態を行き来する。

  追従 (follow)   カーソルは視線の推定位置に付いていく
  固定 (lock)     視線がひとところに止まったら、その位置を基準に固定する。
                  以降は顔の向きの変化だけでカーソルを少しずつ動かす

視線の推定は数十ピクセル単位で揺れるため、細かいボタンには届かない。
固定中は視線の揺れを無視し、精度の高い顔の向きで残りの距離を詰める。
視線が固定位置から大きく離れたら（別の場所を見たら）追従に戻る。

固定するとき、assist があれば「狙っていそうな部品の位置」を尋ね、
返ってきた位置を固定位置にする（targets.py）。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

FOLLOW = "follow"
LOCK = "lock"


@dataclass
class PointerConfig:
    fix_radius: float = 70.0  # この半径に視線が収まり続けたら固定する（px）
    fix_time: float = 0.30
    unlock_radius: float = 200.0  # 視線がカーソルからこれ以上離れたら追従に戻る（px）
    unlock_time: float = 0.12
    head_range: float = 160.0  # 顔を「少し」向けたときに動かす量（px）
    head_deadzone: float = 0.06  # 「少し」を 1 としたときの不感帯
    head_limit: float = 3.0
    freeze_rewind: float = 0.12  # 目を閉じ始めたら、この時間だけ前の位置に戻す
    reopen_hold: float = 0.20  # 目を開けてから視線を使い始めるまでの待ち


class GazePointer:
    def __init__(
        self,
        head_basis: np.ndarray,
        screen: tuple[int, int, int, int],
        config: PointerConfig | None = None,
        assist=None,
    ) -> None:
        self.cfg = config or PointerConfig()
        self.assist = assist  # 視線の位置 → 寄せる位置（なければ None）
        self.snapped = False
        self.head_basis = np.asarray(head_basis, dtype=np.float64)
        self.screen = screen
        self.mode = FOLLOW
        self.cursor: np.ndarray | None = None
        self.anchor: np.ndarray | None = None
        self.head0: np.ndarray | None = None
        self.frozen_at: float | None = None
        self._last_frozen = -1e9
        self._window: deque[tuple[float, np.ndarray]] = deque()
        self._history: deque[tuple[float, np.ndarray]] = deque()
        self._far_since: float | None = None

    @property
    def offset(self) -> float:
        """固定位置から顔の向きで動かした距離（px）。"""
        if self.mode != LOCK or self.anchor is None or self.cursor is None:
            return 0.0
        return float(np.linalg.norm(self.cursor - self.anchor))

    def _clamp(self, point: np.ndarray) -> np.ndarray:
        x, y, w, h = self.screen
        return np.array([min(max(point[0], x), x + w - 1), min(max(point[1], y), y + h - 1)])

    def _history_at(self, when: float) -> np.ndarray | None:
        found = None
        for stamp, point in self._history:
            if stamp > when:
                break
            found = point
        return found

    def _lock(self, anchor: np.ndarray, head: np.ndarray) -> None:
        self.mode = LOCK
        self.anchor = anchor.copy()
        self.cursor = anchor.copy()
        self.head0 = head.copy()
        self._far_since = None

    def _follow(self) -> None:
        self.mode = FOLLOW
        self.snapped = False
        self.anchor = None
        self.head0 = None
        self._window.clear()
        self._far_since = None

    def _head_offset(self, head: np.ndarray) -> np.ndarray:
        units = self.head_basis @ (head - self.head0)
        size = float(np.linalg.norm(units))
        if size <= self.cfg.head_deadzone:
            return np.zeros(2)
        # 不感帯の外側だけを使い、境目で跳ねないようにする。
        units = units * ((min(size, self.cfg.head_limit) - self.cfg.head_deadzone) / size)
        return units * self.cfg.head_range

    def update(self, now: float, gaze: np.ndarray | None, head: np.ndarray | None, frozen: bool) -> np.ndarray | None:
        if frozen:
            self._last_frozen = now
            if self.frozen_at is None:
                self.frozen_at = now
                rewound = self._history_at(now - self.cfg.freeze_rewind)
                if rewound is not None:
                    self.cursor = rewound.copy()
            return self.cursor
        if self.frozen_at is not None:
            if now - self._last_frozen < self.cfg.reopen_hold:
                return self.cursor
            self.frozen_at = None
            # 目を閉じている間に顔も動くので、開け直した位置で固定し直す。
            if self.cursor is not None and head is not None:
                self._lock(self.cursor, head)

        if gaze is None or head is None:
            return self.cursor
        gaze = np.asarray(gaze, dtype=np.float64)

        if self.mode == FOLLOW:
            self.cursor = self._clamp(gaze)
            self._window.append((now, gaze))
            while self._window and now - self._window[0][0] > self.cfg.fix_time:
                self._window.popleft()
            points = np.array([p for _, p in self._window])
            span = now - self._window[0][0]
            center = points.mean(axis=0)
            if span >= self.cfg.fix_time * 0.9 and np.all(np.linalg.norm(points - center, axis=1) <= self.cfg.fix_radius):
                snap = self.assist(center) if self.assist else None
                self._lock(self._clamp(center if snap is None else np.asarray(snap, dtype=np.float64)), head)
                self.snapped = snap is not None
        else:
            self.cursor = self._clamp(self.anchor + self._head_offset(head))
            if np.linalg.norm(gaze - self.cursor) > self.cfg.unlock_radius:
                if self._far_since is None:
                    self._far_since = now
                elif now - self._far_since >= self.cfg.unlock_time:
                    self._follow()
                    self.cursor = self._clamp(gaze)
            else:
                self._far_since = None

        self._history.append((now, self.cursor.copy()))
        while self._history and now - self._history[0][0] > 1.0:
            self._history.popleft()
        return self.cursor
