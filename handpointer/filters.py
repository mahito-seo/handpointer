"""ポインタ座標の平滑化。

単純な指数移動平均だと、静止時の揺れを抑えるほど動かしたときの遅れが増える。
1 ユーロフィルタは移動速度に応じてカットオフ周波数を上げ、
「止めているときは滑らか、動かしたときは追従が速い」を両立させる。
"""

from __future__ import annotations

import math

import numpy as np


class LowPass:
    """1 次のローパスフィルタ。"""

    def __init__(self) -> None:
        self.value: np.ndarray | None = None

    def reset(self) -> None:
        self.value = None

    def update(self, x: np.ndarray, alpha: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.value is None:
            self.value = x.copy()
        else:
            self.value = alpha * x + (1.0 - alpha) * self.value
        return self.value


class MedianFilter:
    """直近いくつかの値の中央値を返す。

    平均と違って、大きく外れた 1 点に引きずられない。landmark は
    ときどき 1 フレームだけ大きく跳ねるため、そのまま閾値と比べると
    クリックが誤って出たり、押しっぱなしになったりする。
    """

    def __init__(self, size: int = 5) -> None:
        self.size = max(1, int(size))
        self._values: list[float] = []

    def reset(self) -> None:
        self._values.clear()

    def update(self, value: float) -> float:
        self._values.append(float(value))
        if len(self._values) > self.size:
            del self._values[0]
        ordered = sorted(self._values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2.0


class OneEuroFilter:
    """1 ユーロフィルタ（2 次元）。

    min_cutoff : 静止時のカットオフ周波数（Hz）。小さいほど滑らかで遅れる
    beta       : 速度に対する追従の強さ。大きいほど速い動きで遅れが減る
    d_cutoff   : 速度推定側のカットオフ周波数（Hz）
    lead       : 速度から先読みする時間（秒）。カメラの取り込みから画面に
                 出るまでの遅れを打ち消すのに使う
    lead_max   : 先読みで動かす量の上限（ピクセル）。landmark が 1 フレーム
                 跳ねたときに、その速度で大きく飛ばさないための歯止め
    lead_from  : 先読みを効かせ始める速さ（ピクセル/秒）
    lead_full  : 先読みを丸ごと効かせる速さ（ピクセル/秒）
    lead_cutoff: 先読みに使う速度推定のカットオフ周波数（Hz）。本体の
                 カットオフ調整に使う速度とは別に持つ。こちらを速くすると
                 止めたときに先読みが早く切れて行き過ぎが減り、本体側の
                 滑らかさ（静止時の揺れ）はそのまま保てる

    止まっているときの速度は landmark の揺れそのもので、そこに先読みを
    掛けると揺れが増える。動かしているときだけ効かせれば、静止時の揺れは
    変わらないまま遅れだけ減る。止めたときも速さが落ちた時点で切れるので、
    行き過ぎが小さくなる。
    """

    def __init__(
        self,
        min_cutoff: float = 1.3,
        beta: float = 0.030,
        d_cutoff: float = 1.0,
        lead: float = 0.0,
        lead_max: float = 40.0,
        lead_from: float = 120.0,
        lead_full: float = 320.0,
        lead_cutoff: float = 6.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.lead = float(lead)
        self.lead_max = float(lead_max)
        self.lead_from = float(lead_from)
        self.lead_full = float(lead_full)
        self.lead_cutoff = float(lead_cutoff)
        self._x = LowPass()
        self._dx = LowPass()
        self._dlead = LowPass()
        self._prev: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        """追従状態を捨てる。次の入力にそのまま飛びつく。"""
        self._x.reset()
        self._dx.reset()
        self._dlead.reset()
        self._prev = None

    def update(self, x, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._prev is None:
            self._prev = x.copy()
            self._x.value = x.copy()
            self._dx.value = np.zeros_like(x)
            self._dlead.value = np.zeros_like(x)
            return x.copy()

        dt = max(float(dt), 1e-4)
        speed = (x - self._prev) / dt
        speed_hat = self._dx.update(speed, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(speed_hat))
        out = self._x.update(x, self._alpha(cutoff, dt))
        self._prev = x.copy()
        lead_speed = self._dlead.update(speed, self._alpha(self.lead_cutoff, dt))
        if self.lead <= 0.0:
            return out.copy()
        speed_hat = lead_speed
        speed = float(np.linalg.norm(speed_hat))
        span = max(self.lead_full - self.lead_from, 1e-6)
        gain = min(max((speed - self.lead_from) / span, 0.0), 1.0)
        if gain <= 0.0:
            return out.copy()
        ahead = speed_hat * (self.lead * gain)
        size = float(np.linalg.norm(ahead))
        if size > self.lead_max:
            ahead = ahead * (self.lead_max / size)
        return out + ahead
