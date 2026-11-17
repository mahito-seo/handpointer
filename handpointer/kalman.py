"""視線の推定位置を均す。

目の動きは、ほとんどの時間が次のどちらかになる。

  固視   ひとところを見ている。位置はほとんど動かない
  跳躍   別の場所へ一気に視線を移す（サッカード）

そこで「位置はその場にとどまり、少しずつしかずれない」という模型の
カルマンフィルタで固視中の揺れを強く均し、跳躍は別に見分けて一気に移す。
速度を状態に持つ模型にすると、揺れから見積もった速度でカーソルが
じわじわ流れてしまう（試験で確かめた）。

固視が長く続くほど、均す時間を tau から tau_max へ延ばす。見続けている
ことが確かになるほど強く均し、視線を移した直後は素早く追う。

観測の揺れの大きさ（共分散）は、キャリブレーションで利用者ごとに測った値を使う。
揺れの大きい人ほど、跳躍とみなすずれの大きさも大きくなる。

推定から大きく外れた観測が 1 フレームだけ来たら、landmark の跳ねとみなして捨てる。
jump_frames フレーム続いたら跳躍とみなし、新しい位置へ推定を移し替える。
"""

from __future__ import annotations

import math

import numpy as np


class GazeKalman:
    def __init__(
        self,
        noise: np.ndarray,
        tau: float = 0.35,
        tau_max: float = 0.9,
        settle: float = 1.0,
        gate: float = 3.5,
        jump_frames: int = 2,
    ) -> None:
        self.R = np.asarray(noise, dtype=np.float64)  # 観測の揺れ（px²）
        self.tau = float(tau)  # 固視の始めに均す時間（秒）。大きいほど滑らかで、ゆっくり追う
        self.tau_max = max(float(tau_max), self.tau)  # 長く見続けたときに均す時間（秒）
        self.settle = float(settle)  # tau_max へ近づく速さ（秒）
        self._fixation = 0.0  # 跳躍してから経った時間
        self.gate = float(gate)  # σ の何倍より外れた観測を疑うか
        self.jump_frames = int(jump_frames)
        self.x: np.ndarray | None = None
        self.P = np.eye(2)
        self._outliers: list[np.ndarray] = []

    def reset(self) -> None:
        self.x = None
        self._outliers.clear()

    def _start(self, z: np.ndarray) -> None:
        self._fixation = 0.0
        self.x = z.copy()
        self.P = self.R.copy()
        self._outliers.clear()

    def update(self, z, dt: float, confidence: float = 1.0) -> np.ndarray:
        """観測 z を取り込んで推定位置を返す。confidence が低いほど観測を信じない。"""
        z = np.asarray(z, dtype=np.float64)
        if self.x is None:
            self._start(z)
            return z.copy()
        dt = min(max(float(dt), 1e-3), 0.2)

        # 位置のずれやすさ。落ち着いたときの取り込み率が 1 - exp(-dt/τ) になる値にする。
        self._fixation += dt
        tau = self.tau + (self.tau_max - self.tau) * (1.0 - math.exp(-self._fixation / self.settle))
        k = 1.0 - math.exp(-dt / tau)
        P = self.P + self.R * (k * k / (1.0 - k))
        R = self.R / max(confidence, 0.05)
        innovation = z - self.x
        S = P + R
        distance = float(np.sqrt(innovation @ np.linalg.solve(S, innovation)))

        if distance > self.gate:
            self._outliers.append(z)
            if len(self._outliers) >= self.jump_frames:
                # 外れた観測が続いた。視線を別の場所へ移したとみなす。
                self._start(np.mean(self._outliers, axis=0))
            else:
                self.P = P  # 1 フレームだけの跳ねは捨てる
            return self.x.copy()
        self._outliers.clear()

        K = P @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.P = (np.eye(2) - K) @ P
        return self.x.copy()
