"""カーソルを目標位置へ滑らかに動かす。

カメラは 1 秒に 15〜30 回しか位置を出さない。そのたびにカーソルを置き直すと、
位置が階段状に飛んでカクつく。そこで、カメラ側は「目標位置」を更新するだけにし、
カーソルはこの module が 120 Hz で目標へ寄せていく。

寄せ方は臨界減衰のばね（smooth damp）で、速度を持って加速・減速する。
目標が急に飛んでも、カーソルは行き過ぎずになめらかに追いつく。

ばねの硬さは一定にする。距離に応じて硬さを変えると、速度を持ったまま
柔らかくなったところで勢いが余り、目標を行き過ぎる（試験で確かめた）。

predict を立てると、目標の動く速さから次のフレームまでの位置を見越して寄せる
（手の操作で使う）。寄せるぶんの遅れを打ち消すため。目標が止まれば見越しも 0 になる。

スクロールも同じ理由でカクつく（カメラ 1 フレームぶんをまとめて送ると、120 Hz のうち 4 回に 3 回は
止まっている）。カメラから来た 1 フレームぶんのスクロール量を、次のフレームまでの時間に均等に
分けて送る。同じ速さで手を動かしていれば、画面も同じ速さで動く。トラックパッドと同じく
始め・途中・終わりの区切り（phase）を付けて送る。

マウスへの出力（移動・ボタン・スクロール）はすべてこの module が 1 つのスレッドから送る。
複数のスレッドから送ると、ボタンの直前に古い位置への移動が割り込むことがある。
ボタンを押す・離すときは、目標の位置へ合わせてから送る。押している間の移動は
ドラッグとして送る。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from .mouse_backend import MouseBackend


@dataclass
class MotionConfig:
    rate: float = 120.0  # 出力の周期（Hz）
    smooth_time: float = 0.08  # 目標へ寄る時間（秒）
    min_step: float = 0.1  # これより小さい移動は送らない（px）
    predict: bool = False
    predict_max_sec: float = 0.05  # 見越す時間の上限（秒）。カメラの 1〜2 フレームぶん
    predict_max_px: float = 30.0
    jump_px: float = 300.0  # 1 フレームでこれ以上動いたら、飛んだとみなして見越さない
    # スクロールを分けて送る時間の、見込みの上下限（秒）。カメラのフレームの間隔から決める。
    scroll_span_min: float = 1 / 60
    scroll_span_max: float = 0.1


class CursorMotion:
    def __init__(self, backend: MouseBackend, screen: tuple[int, int, int, int], config: MotionConfig | None = None) -> None:
        self.backend = backend
        self.screen = screen
        self.cfg = config or MotionConfig()
        self._lock = threading.Lock()
        self._goal: np.ndarray | None = None
        self._goal_time: float | None = None
        self._goal_velocity = np.zeros(2)
        self._buttons: list[tuple[str, bool, int]] = []
        # 分けて送っている途中のスクロール。[残り, 1 秒あたりの量, 送り始め, 送り終わり]。
        self._scrolls: list[list] = []
        self._scroll_last: float | None = None
        self._scroll_span = 1 / 30
        self._scroll_state = "idle"  # idle / began / ending
        self._enabled = True
        self._jump = False  # 立てると、次に受け取る目標へ補間せずに移る
        self._snap = False  # 次の tick で、いまの目標へ補間せずに移る
        self.pressed: list[str] = []
        self.position: np.ndarray | None = None
        self._velocity = np.zeros(2)
        self._sent: np.ndarray | None = None
        self._last: float | None = None

    # ---- カメラ側のスレッドから呼ぶ ---------------------------------

    def set_goal(self, point, now: float | None = None) -> None:
        point = np.asarray(point, dtype=np.float64).copy()
        with self._lock:
            if self.cfg.predict and self._goal is not None and now is not None and self._goal_time is not None:
                dt = now - self._goal_time
                step = point - self._goal
                if dt > 1e-3 and float(np.linalg.norm(step)) < self.cfg.jump_px:
                    # 直近のフレーム間の速さを少しだけ均して使う。
                    self._goal_velocity = self._goal_velocity * 0.3 + (step / dt) * 0.7
                else:
                    self._goal_velocity = np.zeros(2)
            self._goal = point
            self._goal_time = now
            if self._jump:
                self._jump, self._snap = False, True

    def jump(self) -> None:
        """次に受け取る目標へは補間せずに移る。別のディスプレイへ移るときに使う（途中を通らせない）。"""
        with self._lock:
            self._jump = True

    def button(self, button: str, down: bool, count: int = 1) -> None:
        """次の tick で、目標の位置にボタンの押し・離しを送る。"""
        with self._lock:
            self._buttons.append((button, down, count))

    def scroll(self, dx: float, dy: float, phase: str | None, now: float) -> None:
        """カメラ 1 フレームぶんのスクロールを受け取る。次のフレームまでの間に均等に分けて送る。"""
        cfg = self.cfg
        with self._lock:
            if phase == "ended":
                if self._scroll_state != "idle":
                    self._scroll_state = "ending"  # 残りを送り切ってから区切りを送る
                self._scroll_last = None
                return
            if self._scroll_last is not None:
                gap = min(max(now - self._scroll_last, cfg.scroll_span_min), cfg.scroll_span_max)
                self._scroll_span = self._scroll_span * 0.7 + gap * 0.3
            self._scroll_last = now
            if self._scroll_state != "began":
                self._scroll_state = "starting"
            amount = np.array([dx, dy], dtype=np.float64)
            if amount.any():
                span = self._scroll_span
                self._scrolls.append([amount, amount / span, now, now + span])

    def click(self, button: str, count: int = 1) -> None:
        self.button(button, True, count)
        self.button(button, False, count)

    def set_enabled(self, enabled: bool) -> None:
        """停止中は動かさない。再開したら、その時点の位置から動き出す。"""
        with self._lock:
            self._enabled = enabled
            if not enabled:
                self._goal = None
                self._velocity = np.zeros(2)
                self._goal_velocity = np.zeros(2)

    # ---- 出力側のスレッドから呼ぶ ---------------------------------

    def _aim(self, goal: np.ndarray, goal_time: float | None, velocity: np.ndarray, now: float) -> np.ndarray:
        """目標の動く速さから、いまの時点で目標がいそうな位置を見越す。"""
        cfg = self.cfg
        if not cfg.predict or goal_time is None:
            return goal
        ahead = velocity * min(max(now - goal_time, 0.0) + 1.0 / cfg.rate, cfg.predict_max_sec)
        size = float(np.linalg.norm(ahead))
        if size > cfg.predict_max_px:
            ahead = ahead * (cfg.predict_max_px / size)
        return goal + ahead

    def tick(self, now: float) -> np.ndarray | None:
        """1 周期ぶん進めて、マウスへ送る。いまのカーソル位置を返す。"""
        with self._lock:
            goal = None if self._goal is None else self._goal.copy()
            goal_time, velocity = self._goal_time, self._goal_velocity.copy()
            snap, self._snap = self._snap, False
            enabled = self._enabled
            buttons, self._buttons = self._buttons, []
        dt = 1.0 / self.cfg.rate if self._last is None else min(max(now - self._last, 1e-4), 0.1)
        self._last = now
        if goal is None or not enabled:
            # 目標が無くても、ボタンは今の位置で送る（離し忘れを作らない）。
            for name, down, count in buttons:
                self._send_button(name, down, count)
            return self.position

        if snap:
            self.position, self._velocity = goal.copy(), np.zeros(2)
        elif self.position is None:
            self.position = goal.copy()
        else:
            aim = self._aim(goal, goal_time, velocity, now)
            self.position, self._velocity = smooth_damp(self.position, aim, self._velocity, self.cfg.smooth_time, dt)

        if buttons:
            # ボタンは目標の位置へ正確に当てる。
            self.position, self._velocity = goal.copy(), np.zeros(2)
        if self._sent is None or np.linalg.norm(self.position - self._sent) >= self.cfg.min_step or buttons:
            self.backend.move(*self.position, dragging=self.pressed[0] if self.pressed else None)
            self._sent = self.position.copy()
        for name, down, count in buttons:
            self._send_button(name, down, count)
        self._tick_scroll(now, dt)
        return self.position

    def _tick_scroll(self, now: float, dt: float) -> None:
        """分けて送っている途中のスクロールのうち、この周期のぶんを送る。"""
        with self._lock:
            state = self._scroll_state
            if state == "idle":
                return
            total = np.zeros(2)
            start = now - dt
            for chunk in self._scrolls:
                remaining, rate, begin, end = chunk
                overlap = min(now, end) - max(start, begin)
                part = rate * max(overlap, 0.0) if now < end else remaining
                if np.abs(part).sum() > np.abs(remaining).sum():
                    part = remaining
                chunk[0] = remaining - part
                total += part
            self._scrolls = [c for c in self._scrolls if np.abs(c[0]).sum() > 1e-9]
            if state == "starting":
                phase = "began"
                self._scroll_state = "began"
            elif state == "ending" and not self._scrolls:
                phase = "ended"
                self._scroll_state = "idle"
            else:
                phase = "changed"
        if phase == "ended":
            if total.any():
                self.backend.scroll(float(total[0]), float(total[1]), "changed")
            self.backend.scroll(0.0, 0.0, "ended")
        elif total.any() or phase == "began":
            self.backend.scroll(float(total[0]), float(total[1]), phase)

    def _send_button(self, name: str, down: bool, count: int) -> None:
        if down:
            self.backend.press(name, click_state=count)
            if name not in self.pressed:
                self.pressed.append(name)
        else:
            self.backend.release(name, click_state=count)
            if name in self.pressed:
                self.pressed.remove(name)


class SmoothBackend(MouseBackend):
    """元の handpointer の controller から見た出力先。移動・ボタン・スクロールは CursorMotion へ渡して補間して送る。

    キーは急がないので、そのまま元の出力へ送る。
    """

    def __init__(self, motion: CursorMotion, clock) -> None:
        self.motion = motion
        self.inner = motion.backend
        self.clock = clock
        self.name = f"{self.inner.name}+{motion.cfg.rate:.0f}Hz"

    def move(self, x: float, y: float, dragging: str | None = None) -> None:
        self.motion.set_goal((x, y), self.clock())

    def press(self, button: str, click_state: int = 1) -> None:
        self.motion.button(button, True, click_state)

    def release(self, button: str, click_state: int = 1) -> None:
        self.motion.button(button, False, click_state)

    def scroll(self, dx_px: float, dy_px: float, phase: str | None = None) -> None:
        self.motion.scroll(dx_px, dy_px, phase, self.clock())

    def key_combo(self, key: str, modifiers: tuple[str, ...] = ()) -> None:
        self.inner.key_combo(key, modifiers)

    def tap_modifier(self, name: str, times: int = 2, gap: float = 0.12) -> None:
        self.inner.tap_modifier(name, times, gap)

    def close(self) -> None:
        self.inner.close()


def smooth_damp(position, goal, velocity, smooth_time: float, dt: float):
    """臨界減衰のばねで position を goal へ寄せる。(新しい位置, 新しい速度) を返す。

    指数関数を多項式で近似した、よく使われる形。行き過ぎず、dt が揺れても安定する。
    """
    omega = 2.0 / max(smooth_time, 1e-4)
    x = omega * dt
    decay = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)
    change = position - goal
    temp = (velocity + omega * change) * dt
    velocity = (velocity - omega * temp) * decay
    position = goal + (change + temp) * decay
    return position, velocity
