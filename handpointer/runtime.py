"""目線だけで操作するとき（--mode gaze）の、1 フレームの観測からカーソルの目標位置とクリックを決める処理。

既定の操作（手で動かし、目線で補う）は session.py と assist.py が受け持つ。

  見る → 視線を止めると固定 → 顔の向き・つまんだ手で微調整 → 離すかウィンクで押す

マウスへの出力は CursorMotion が別の周期で行う。ここはカメラの周期で動き、
目標位置を渡すだけにする。

カメラと検出器から切り離してあるので、自動試験では仮想の利用者が作った
観測をそのまま渡して、送られる操作を確かめられる。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .face import FaceObservation
from .filters import OneEuroFilter
from .kalman import GazeKalman
from .model import Profile
from .motion import CursorMotion, MotionConfig
from .pinch import PinchConfig, PinchDetector, PinchResult
from .mouse_backend import BUTTON_LEFT, BUTTON_RIGHT, MouseBackend
from .pointer import LOCK, GazePointer, PointerConfig
from .targets import choose_target
from .winks import WinkConfig, WinkDetector, WinkResult

# 同じボタンをこの間隔・距離の内でもう一度押したら、ダブルクリックとして送る。
DOUBLE_CLICK_SEC = 0.5
DOUBLE_CLICK_PX = 30.0
# 頭でこれ以上動かしてからのクリックだけを、視線モデルの追加の標本にする。
ADAPT_MIN_OFFSET = 8.0
# 顔をこの時間見失ったら、見失った扱いにする。
LOST_SEC = 0.5
# 瞳の landmark は 1 フレームだけ大きく跳ねることがある。直近の中央値を使う。
EYE_MEDIAN_FRAMES = 3


@dataclass
class StepResult:
    cursor: np.ndarray | None = None  # 目標位置
    wink: WinkResult | None = None
    click: tuple[str, np.ndarray, int] | None = None  # (ボタン, 位置, 回数)
    paused: bool = False
    toggled: bool = False
    lost: bool = False
    mode: str = ""
    pinch: PinchResult | None = None


class Runtime:
    def __init__(
        self,
        profile: Profile,
        backend: MouseBackend,
        pointer_config: PointerConfig | None = None,
        wink_config: WinkConfig | None = None,
        adapt: bool = True,
        log=print,
        motion_config: MotionConfig | None = None,
        targets=None,
        smooth: float = 0.35,
        pinch_config: PinchConfig | None = None,
    ) -> None:
        self.profile = profile
        self.pinch = PinchDetector(pinch_config)
        # 狙いの部品を探す。nearby(点, 半径) と look(点, 半径) を持つもの（targets.TargetFinder）。
        self.targets = targets
        # 下限は人が狙った点から無意識にずれる大きさ（視角でおよそ 1 度、ノートの画面で 35〜40px）。
        # 学習の誤差が小さく出ても、このずれは学習では測れない。
        self.sigma = float(np.clip(profile.gaze_bias_px, 35.0, 120.0))
        self.adapt = adapt
        self.log = log
        self.paused = False
        self.adapted = 0
        self.winks = WinkDetector(profile.wink, wink_config)
        self.pointer = GazePointer(
            profile.head.basis(), tuple(profile.screen), pointer_config, assist=self._assist if targets else None
        )
        self.motion = CursorMotion(backend, tuple(profile.screen), motion_config)
        # 視線は、学習した揺れの大きさで均す（kalman.py）。
        self.gaze_filter = GazeKalman(np.asarray(profile.gaze_noise), tau=smooth)
        self.head_filter = OneEuroFilter(min_cutoff=1.5, beta=0.3)
        self._eyes: deque[np.ndarray] = deque(maxlen=EYE_MEDIAN_FRAMES)
        self._last_time: float | None = None
        self._last_seen: float | None = None
        self._last_click: dict[str, tuple[float, np.ndarray, int]] = {}
        self._features: deque[tuple[float, np.ndarray, np.ndarray]] = deque()
        # カーソルを止めた時点の目の特徴。つまんでいる時間が長いと、直近の記録からは消えてしまう。
        self._held_features = None

    def step(self, now: float, obs: FaceObservation | None, hands: list | None = None) -> StepResult:
        """hands は手の検出結果（hand.Hand のリスト）。手を使わないなら None。"""
        dt = 1 / 30 if self._last_time is None else now - self._last_time
        self._last_time = now
        result = StepResult(cursor=self.pointer.cursor, paused=self.paused, mode=self.pointer.mode)
        pinch = None if hands is None or self.paused else self.pinch.update(now, hands)
        result.pinch = pinch
        if obs is None:
            result.lost = self._last_seen is None or now - self._last_seen > LOST_SEC
            # 顔を見失っても、つまんで細かく動かす操作は続けられる。
            if pinch is not None and self.pointer.cursor is not None:
                self._apply_pinch(now, pinch, self.pointer.cursor, result)
            return result
        self._last_seen = now

        wink = self.winks.update(now, obs.blink)
        result.wink = wink
        if wink.pause_toggle:
            self._toggle()
            result.toggled = True
        result.paused = self.paused
        if self.paused:
            return result

        # 指を閉じ始めたら、目を閉じ始めたときと同じくカーソルを止める。
        hand_hold = pinch is not None and (pinch.holding or pinch.released is not None)
        frozen = wink.frozen or hand_hold
        if not wink.frozen:
            self._eyes.append(obs.eye.copy())
        eye = np.median(np.array(self._eyes), axis=0) if self._eyes else obs.eye
        self._remember(now, eye, obs.head)
        if frozen and self._held_features is None:
            self._held_features = self._features_at(now - self.pointer.cfg.freeze_rewind)
        elif not frozen:
            self._held_features = None
        profile = self.profile
        gaze = profile.to_screen(profile.gaze.predict(eye, obs.head))
        if not frozen:
            gaze = self.gaze_filter.update(gaze, dt, self._confidence(obs))
        head = self.head_filter.update(obs.head, dt)
        if self.targets is not None and not frozen:
            self.targets.look(gaze, 2.0 * self.sigma)
        cursor = self.pointer.update(now, gaze, head, frozen)
        result.cursor = cursor
        result.mode = self.pointer.mode
        if cursor is None:
            return result
        if hand_hold:
            self._apply_pinch(now, pinch, cursor, result)
            return result
        self.motion.set_goal(cursor)
        if wink.click:
            result.click = self._click(wink.click, cursor, now)
        return result

    def _apply_pinch(self, now: float, pinch: PinchResult, base: np.ndarray, result: StepResult) -> None:
        """止めた位置 base に、つまんだまま動かした分を足す。離したらそこをクリックする。"""
        goal = self.pointer._clamp(base + pinch.offset)
        result.cursor = goal
        self.motion.set_goal(goal)
        if pinch.released:
            result.click = self._click(pinch.released, goal, now, offset=float(np.linalg.norm(pinch.offset)))
            # 離したあとは、その位置で固定し直す（pointer は止めていた位置を持っている）。
            self.pointer.cursor = goal.copy()

    def _confidence(self, obs: FaceObservation) -> float:
        """この観測をどれだけ信じるか。学習したときの姿勢から外れるほど下げる。

        目を細めると瞳が隠れ、顔を大きく向けると目の形が崩れて、どちらも推定がぶれる。
        """
        th = self.profile.wink
        right, left = self.winks.scores(obs.blink)
        squint = max(right / max(th.close["right"], 1e-3), left / max(th.close["left"], 1e-3))
        turned = float(np.linalg.norm(obs.head - np.asarray(self.profile.gaze.head_ref)))
        return float(np.clip(1.0 - 0.8 * max(squint - 0.5, 0.0), 0.2, 1.0) * np.clip(1.0 - (turned - 10.0) / 30.0, 0.3, 1.0))

    def _assist(self, point: np.ndarray):
        """視線が止まった位置から、狙っていそうな部品の中心を返す。"""
        target = choose_target(point, self.targets.nearby(point, self.sigma), self.sigma)
        return None if target is None else target.center

    def _toggle(self) -> None:
        self.paused = not self.paused
        self.motion.set_enabled(not self.paused)
        if not self.paused:
            # 止めている間に見ていた場所の名残を引き継がない。
            self.pointer._follow()
            self.pointer.frozen_at = None
            self.gaze_filter.reset()
            self._eyes.clear()
            self.pinch.reset()
        self.log("停止した（両目を 5 秒閉じると開始）" if self.paused else "開始した")

    def _remember(self, now: float, eye: np.ndarray, head: np.ndarray) -> None:
        """クリックした時点の目の特徴を後で引けるよう、直近 1 秒ぶんを持っておく。"""
        self._features.append((now, eye.copy(), head.copy()))
        while self._features and now - self._features[0][0] > 1.0:
            self._features.popleft()

    def _features_at(self, when: float):
        found = None
        for stamp, eye, head in self._features:
            if stamp > when:
                break
            found = (eye, head)
        return found

    def _click(self, side: str, cursor: np.ndarray, now: float, offset: float | None = None) -> tuple[str, np.ndarray, int]:
        """side は "right" / "left"。offset は手で細かく動かした距離（ウィンクなら None）。"""
        button = BUTTON_RIGHT if side == "right" else BUTTON_LEFT
        count = 1
        previous = self._last_click.get(button)
        if previous and now - previous[0] < DOUBLE_CLICK_SEC and np.linalg.norm(cursor - previous[1]) < DOUBLE_CLICK_PX:
            count = min(previous[2] + 1, 3)
        self._last_click[button] = (now, cursor.copy(), count)
        self.motion.click(button, count)
        label = "右クリック" if button == BUTTON_RIGHT else "左クリック"
        self.log(f"  {label}{'（' + str(count) + ' 回目）' if count > 1 else ''} ({cursor[0]:.0f}, {cursor[1]:.0f})")

        # 頭や手で位置を補ってからのクリックは「本当はここを見ていた」という標本になる。
        # 目や指を閉じ始める前の特徴と、クリックした位置を組にして視線モデルに足す。
        pointer = self.pointer
        corrected = pointer.offset if offset is None else offset
        if self.adapt and (offset is not None or pointer.mode == LOCK) and corrected >= ADAPT_MIN_OFFSET:
            found = self._held_features or self._features_at((pointer.frozen_at or now) - pointer.cfg.freeze_rewind)
            if found is not None:
                self.profile.add_adapt_sample(found[0], found[1], self.profile.to_normalized(cursor))
                self.adapted += 1
        return button, cursor.copy(), count
