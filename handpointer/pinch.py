"""手元でつまむ操作の判定。「見て、つまむ」と「つまんで、指で詰める」に使う。

  親指と人差し指をつまむ   左クリック（離したときに送る）
  親指と中指をつまむ       右クリック（離したときに送る）
  つまんだまま手を動かす   カーソルを細かく動かす（視線は無視する）

手は膝や机の上に置いたままでよい。手の位置は画面のどこを指すかには使わず、
つまんだ瞬間からの動きだけを使う。手がカメラに写ってさえいれば、高さは問わない。

つまみの判定は元の handpointer の session.py と同じ考え方で作っている。

  - 指先の隔たりは、開いているときの値（直近 2 秒の中央値）に対する割合で見る。
    絶対値だと、手の向きやカメラとの距離で開いたときの値が 0.6〜1.5 まで変わる
  - 入りと戻りで閾値を変える（Hysteresis）。閾値付近の揺れで連打しない
  - 握る途中は親指と人差し指が近づくので、握った形の間はつまみとみなさない
  - 指を閉じ始めた時点（approach）でカーソルを止める。閉じる動きで狙いがずれない

細かく動かす量は手のひらの中心の動きから取る。指先は閉じる動きで動くが、
手のひらの中心はほとんど動かない。手のひらの大きさで割るので、カメラとの
距離に依らず同じ手の動きで同じだけ動く。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .filters import MedianFilter, OneEuroFilter
from .gestures import Hysteresis, PoseThresholds, pinch_allowed
from .hand import Hand

BUTTONS = {"index": "left", "middle": "right"}


@dataclass
class PinchConfig:
    # 以下の 9 つは元の handpointer の SessionConfig と同じ値。理由はそちらの説明を参照。
    pinch_on: float = 0.34
    pinch_off: float = 0.55
    pinch_approach: float = 0.62
    threshold_min: float = 0.24
    threshold_max: float = 0.45
    band_min: float = 1.30
    baseline_window: float = 2.0
    smoothing_index: int = 3
    smoothing_middle: int = 5
    # 手のひら 1 つぶん（約 9 cm）動かしたときのカーソルの移動量（px）。
    # 小さいほど細かく合わせられる。指先で 1 cm 動かすと約 20 px になる。
    fine_gain: float = 180.0
    # つまんだまま手を見失ったら、クリックせずに取り消すまでの時間。
    lost_sec: float = 0.25
    pose_thresholds: PoseThresholds = field(default_factory=PoseThresholds)


@dataclass
class PinchResult:
    present: bool = False
    closing: bool = False  # 閉じ始めている。カーソルを止める
    pressed: str | None = None  # つまんでいるボタン（"left" / "right"）
    released: str | None = None  # このフレームで離した。クリックを送る
    cancelled: bool = False
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))  # 細かく動かした量（px）
    gaps: dict[str, float] = field(default_factory=dict)

    @property
    def holding(self) -> bool:
        return self.closing or self.pressed is not None


class PinchDetector:
    def __init__(self, config: PinchConfig | None = None) -> None:
        self.cfg = config or PinchConfig()
        self._smooth = {
            "index": MedianFilter(self.cfg.smoothing_index),
            "middle": MedianFilter(self.cfg.smoothing_middle),
        }
        self._latch = {finger: Hysteresis(self.cfg.pinch_on, self.cfg.pinch_off) for finger in BUTTONS}
        self._history: dict[str, list[tuple[float, float]]] = {finger: [] for finger in BUTTONS}
        self._pressed: str | None = None  # つまんでいる指
        self._palm0: np.ndarray | None = None  # 閉じ始めたときの手のひらの中心
        self._palm_size = 1.0
        self._filter = OneEuroFilter(min_cutoff=1.3, beta=0.03)
        self._offset = np.zeros(2)
        self._last_seen: float | None = None
        self._last_time: float | None = None

    def reset(self) -> None:
        for latch in self._latch.values():
            latch.suppress()  # 一度はっきり開くまで次を受け付けない
        self._pressed = None
        self._palm0 = None
        self._offset = np.zeros(2)
        self._filter.reset()

    @staticmethod
    def choose(hands: list[Hand]) -> Hand | None:
        """いちばん大きく写っている手（カメラに近い手）を使う。"""
        return max(hands, key=lambda h: h.palm_size) if hands else None

    def _baseline(self, finger: str, gap: float, now: float, pressing: bool) -> float:
        """開いているときの隔たり。押している間は記録しない（元の handpointer と同じ）。"""
        history = self._history[finger]
        if not pressing:
            history.append((now, gap))
            while len(history) > 1 and now - history[0][0] > self.cfg.baseline_window:
                del history[0]
        if not history:
            history.append((now, gap))
        values = sorted(v for _, v in history)
        return max(values[len(values) // 2], self.cfg.threshold_min * 2)

    def update(self, now: float, hands: list[Hand]) -> PinchResult:
        cfg = self.cfg
        dt = 1 / 30 if self._last_time is None else max(now - self._last_time, 1e-3)
        self._last_time = now
        hand = self.choose(hands)
        result = PinchResult(present=hand is not None)

        if hand is None:
            if self._pressed and self._last_seen is not None and now - self._last_seen > cfg.lost_sec:
                # つまんだまま手が画面から外れた。どこで離したか分からないので押さない。
                result.cancelled = True
                self.reset()
            result.pressed = BUTTONS.get(self._pressed) if self._pressed else None
            result.offset = self._offset.copy()
            return result
        self._last_seen = now

        gaps = {finger: hand.pinch_gap(finger) for finger in BUTTONS}
        if not pinch_allowed(hand, cfg.pose_thresholds):
            # 握る途中の指の近づきは、つまみとみなさない（元の handpointer と同じ）。
            gaps = {finger: max(value, cfg.pinch_off + 0.01) for finger, value in gaps.items()}
        gaps = {finger: self._smooth[finger].update(value) for finger, value in gaps.items()}
        result.gaps = gaps

        closing = False
        down: dict[str, bool] = {}
        for finger, gap in gaps.items():
            pressing = self._pressed == finger
            baseline = self._baseline(finger, gap, now, pressing)
            on = float(np.clip(baseline * cfg.pinch_on, cfg.threshold_min, cfg.threshold_max))
            off = float(np.clip(baseline * cfg.pinch_off, max(on + 0.04, on * cfg.band_min), cfg.threshold_max + 0.15))
            approach = float(np.clip(baseline * cfg.pinch_approach, cfg.threshold_min, cfg.threshold_max + 0.25))
            self._latch[finger].set_thresholds(on, off)
            down[finger] = self._latch[finger].update(gap)
            closing = closing or gap < approach

        palm = hand.palm_center
        if self._pressed is None:
            # 先に閉じた指を採る。押している間はもう一方の指を見ない。
            for finger in BUTTONS:
                if down[finger]:
                    self._pressed = finger
                    break
        elif not down[self._pressed]:
            result.released = BUTTONS[self._pressed]
            self._pressed = None

        holding = closing or self._pressed is not None or result.released is not None
        if holding:
            if self._palm0 is None:
                self._palm0 = palm.copy()
                self._palm_size = hand.palm_size
                self._filter.reset()
            raw = (palm - self._palm0) / self._palm_size * cfg.fine_gain
            self._offset = self._filter.update(raw, dt)
        result.offset = self._offset.copy()
        if not holding:
            self._palm0 = None
            self._offset = np.zeros(2)

        result.closing = closing and self._pressed is None and result.released is None
        result.pressed = BUTTONS[self._pressed] if self._pressed else None
        return result
