"""仮想の利用者（目と頭のモック）。自動試験で使う。

カメラと顔検出器の代わりに、「どこを見ているか」「顔をどれだけ向けているか」
「まぶたをどれだけ閉じているか」から FaceObservation を作る。

実際の人に近づけるため、次のくせを入れてある。どれも学習で吸収できなければ
ならないもので、試験はそれを確かめる。

  - 見ている位置と瞳の位置の関係は人ごとに違い、線形でもない
  - 同じ点を見たまま顔を向けると、瞳は目の中で逆へ寄る
  - 顔を「少し右へ」向けたときの回転の符号や軸の混ざりが人ごとに違う
  - 鏡像の扱いにより、右目の blendshape が eyeBlinkLeft に出る
  - ウィンクすると、開けている側の目も少し細くなる
  - まぶたを閉じかけると、瞳の landmark が崩れて大きく揺れる
  - 視線を向けた点からわずかにずれた所を見てしまう（固視のずれ）
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .calibration import Calibrator
from .face import FaceObservation


@dataclass
class VirtualUser:
    screen: tuple[int, int, int, int] = (0, 0, 1512, 982)
    eye_gain: tuple[float, float] = (0.36, 0.15)
    eye_curve: tuple[float, float] = (0.10, 0.06)
    eye_offset: tuple[float, float] = (0.012, -0.018)
    # 顔の向き 1 度あたりの、瞳の目の中でのずれ (2 特徴 x 2 角度)。
    head_coupling: tuple[tuple[float, float], tuple[float, float]] = ((-0.011, 0.001), (0.0015, -0.013))
    # この人が「少し右へ」「少し上へ」向けたときの (yaw, pitch) の変化。
    right_turn: tuple[float, float] = (-9.0, 1.2)
    up_turn: tuple[float, float] = (0.8, -6.5)
    neutral_head: tuple[float, float] = (2.0, -4.0)
    # 利用者の右目・左目が、どちらの blendshape に出るか。
    blink_key: dict[str, str] = field(default_factory=lambda: {"right": "eyeBlinkLeft", "left": "eyeBlinkRight"})
    open_level: float = 0.07
    closed_level: float = 0.82
    sympathetic: float = 0.22
    noise_eye: float = 0.0025
    noise_head: float = 0.2
    noise_blink: float = 0.025
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.look = np.array([0.5, 0.5])  # 見ている位置（正規化座標）
        self.head_offset = np.zeros(2)  # 正面からの顔の回転（度）
        self.closure = {"right": 0.0, "left": 0.0}  # 0 で開き、1 で閉じ
        # 次の 1 フレームだけ瞳の位置に足すずれ。landmark の跳ねを再現する。
        self.glitch: np.ndarray | None = None

    # ---- 状態の操作 ---------------------------------------------------

    def look_at_px(self, point) -> None:
        x, y, w, h = self.screen
        self.look = np.array([(point[0] - x) / w, (point[1] - y) / h])

    def turn(self, right: float = 0.0, up: float = 0.0) -> None:
        """顔を「少し」を 1 とした量だけ向ける。"""
        self.head_offset = right * np.array(self.right_turn) + up * np.array(self.up_turn)

    def close(self, right: float = 0.0, left: float = 0.0) -> None:
        self.closure = {"right": right, "left": left}

    # ---- 観測 ---------------------------------------------------------

    def observe(self) -> FaceObservation:
        rng = self.rng
        u = self.look - 0.5
        eye = (
            np.array(self.eye_offset)
            + np.array(self.eye_gain) * u
            + np.array(self.eye_curve) * u * np.abs(u)
            + np.asarray(self.head_coupling) @ self.head_offset
        )
        noise = self.noise_eye
        if max(self.closure.values()) > 0.3:
            noise *= 12.0  # まぶたで瞳が隠れて landmark が崩れる
        eye = eye + rng.normal(0, noise, 2)
        if self.glitch is not None:
            eye, self.glitch = eye + self.glitch, None
        head = np.array(self.neutral_head) + self.head_offset + rng.normal(0, self.noise_head, 2)

        blink = {}
        for side, other in (("right", "left"), ("left", "right")):
            level = max(self.closure[side], self.sympathetic * self.closure[other])
            score = self.open_level + (self.closed_level - self.open_level) * level
            blink[self.blink_key[side]] = float(np.clip(score + rng.normal(0, self.noise_blink), 0.0, 1.0))
        return FaceObservation(eye=eye, eyes=np.stack([eye, eye]), head=head, blink=blink, points=np.zeros((478, 2)))


class VirtualClock:
    """1 フレームごとに 1/fps 秒進む時計。実時間を待たずに試験できる。"""

    def __init__(self, fps: float = 30.0) -> None:
        self.now = 1000.0
        self.step = 1.0 / fps

    def __call__(self) -> float:
        return self.now

    def tick(self) -> None:
        self.now += self.step


class CuedSource:
    """キャリブレーション用の入力。読むたびに時計を進め、小さな空の画像を返す。"""

    def __init__(self, clock: VirtualClock) -> None:
        self.clock = clock

    def read(self) -> np.ndarray:
        self.clock.tick()
        return np.zeros((48, 64, 3), dtype=np.uint8)


class CuedTracker:
    """キャリブレーション画面の指示（cue）どおりに動く仮想の利用者を検出器に見せる。

    指示が変わってから反応するまでに reaction 秒かかる。点が出た直後の
    視線の移動を、キャリブレーション側が正しく捨てているかを確かめるため。
    """

    def __init__(self, user: VirtualUser, clock: VirtualClock, reaction: float = 0.3, blink_every: float = 3.1) -> None:
        self.user = user
        self.clock = clock
        self.reaction = reaction
        self.blink_every = blink_every
        self.calibrator = None
        self._cue = None
        self._since = 0.0

    def detect(self, rgb, timestamp_ms) -> FaceObservation:
        cue = self.calibrator.cue
        now = self.clock()
        if cue != self._cue:
            self._cue, self._since = cue, now
        reacted = now - self._since >= self.reaction
        user = self.user
        kind = cue[0]
        if reacted:
            if kind == "point":
                user.look = np.array(cue[1], dtype=np.float64)
            elif kind == "head":
                user.look = np.array([0.5, 0.5])
                direction = cue[1]
                user.turn(
                    right={"right": 1.0, "left": -1.0}.get(direction, 0.0),
                    up={"up": 1.0, "down": -1.0}.get(direction, 0.0),
                )
            elif kind == "wink":
                user.close(right=1.0 if cue[1] == "right" else 0.0, left=1.0 if cue[1] == "left" else 0.0)
            else:
                user.close()
                user.turn()
        # ウィンクの指示以外では、ときどき普通の瞬きをする（0.15 秒）。
        if kind != "wink":
            phase = now % self.blink_every
            level = 1.0 if phase < 0.15 else 0.0
            user.close(right=level, left=level)
        return user.observe()

    def close(self) -> None:
        pass


class HeadlessCalibrator(Calibrator):
    """画面を出さず、説明はすぐ先へ進めるキャリブレーション。"""

    def _open_window(self) -> None:
        pass

    def _close_window(self) -> None:
        pass

    def _show(self, img) -> int:
        return 255

    def _wait(self, lines, extra=None, cue=("text",)) -> int:
        self.cue = cue
        for _ in range(10):  # 説明を読むあいだも観測は流れる
            self._observe()
        return ord(" ")


class CuedHandTracker:
    """手の範囲の学習で、画面の点を指すつもりで手を動かして止める仮想の手。

    box はこの人が楽に動かせる手首の範囲（鏡像の正規化座標の (左上, 右下)）。画面の点 t を指すとき、
    手首を box の中の t の位置へ reaction 秒遅れて glide 秒かけて動かし、そこで止める。
    """

    def __init__(self, hand: VirtualHand, clock: VirtualClock, box, reaction: float = 0.4, glide: float = 0.35) -> None:
        self.hand = hand
        self.clock = clock
        self.box = (np.asarray(box[0], dtype=np.float64), np.asarray(box[1], dtype=np.float64))
        self.reaction = reaction
        self.glide = glide
        self.calibrator = None
        self._cue = None
        self._since = 0.0
        self._from = hand.center.copy()

    def wrist_for(self, target) -> np.ndarray:
        low, high = self.box
        return low + np.asarray(target, dtype=np.float64) * (high - low)

    def detect(self, rgb, timestamp_ms) -> list:
        cue = self.calibrator.cue
        now = self.clock()
        if cue != self._cue:
            self._cue, self._since, self._from = cue, now, self.hand.center.copy()
        if cue[0] == "hand":
            t = min(max((now - self._since - self.reaction) / self.glide, 0.0), 1.0)
            t = t * t * (3 - 2 * t)
            self.hand.center = self._from + (self.wrist_for(cue[1]) - self._from) * t
        return self.hand.observe()

    def close(self) -> None:
        pass


def calibrate_virtual_user(user: VirtualUser, fps: float = 30.0, hand: VirtualHand | None = None, box=None, gaze: bool = True):
    """仮想の利用者で、画面を出さずにキャリブレーションを最後まで通す。

    hand を渡すと、手の範囲の学習も行う（box はその手が楽に動かせる範囲）。gaze を落とすと目線を学習しない。
    """
    clock = VirtualClock(fps)
    tracker = CuedTracker(user, clock)
    hand_tracker = None
    if hand is not None:
        hand_tracker = CuedHandTracker(hand, clock, box or ((0.35, 0.62), (0.68, 0.86)))
    calibrator = HeadlessCalibrator(CuedSource(clock), tracker, user.screen, clock=clock, hand_tracker=hand_tracker, gaze=gaze)
    tracker.calibrator = calibrator
    if hand_tracker is not None:
        hand_tracker.calibrator = calibrator
    return calibrator.run(), calibrator


class VirtualHand:
    """仮想の手。膝や机の上に置いた手を想定し、画面の下のほうに小さく写る。

    synth.py（元の handpointer から流用）で 21 点を組み立てる。つまむ指の隔たり gap は
    手のひら比で、1.0 前後が開いた状態、0.15 でつまんだ状態。
    """

    # つまむ指以外は伸ばしておく。曲げると、つまむ途中で親指が別の指にも近づく。
    _CURLS = {
        "index": {"index": 0.55, "middle": 0.0, "ring": 0.1, "pinky": 0.15},
        "middle": {"index": 0.1, "middle": 0.55, "ring": 0.15, "pinky": 0.2},
    }

    def __init__(
        self, center=(0.62, 0.82), scale: float = 0.13, noise: float = 0.0015, seed: int = 0, frame_edge: bool = False
    ) -> None:
        self.center = np.array(center, dtype=np.float64)  # 手首の位置（鏡像の正規化座標）
        self.scale = scale
        self.noise = noise
        self.finger = "index"
        self.gap = 1.0
        self.fist = False
        self.peace = False
        self.thumbs_up = False  # 👍（4 本を握り、親指を上へ立てる）
        # 手の震え（手のひら比の振れ幅）。tremor_hz で揺れる。手が震えて小さなボタンを押せない場面に使う。
        self.tremor = 0.0
        self.tremor_hz = 9.0
        self.visible = True
        # 立てると、手の一部でも映像の外（0〜1 の外）へ出たら検出されない。実際のカメラで
        # 画面の下のほうを指すと手首が見切れて手を見失う、という状況を再現する。
        self.frame_edge = frame_edge
        self._t = 0.0
        self._seed = seed

    def observe(self) -> list:
        from . import synth

        if not self.visible:
            return []
        self._seed += 1
        self._t += 1 / 30
        center = self.center
        if self.tremor:
            # 震えは 2 方向に少しずれた周期で揺らす。手のひらの大きさ（scale）に比例させる。
            phase = 2 * np.pi * self.tremor_hz * self._t
            shake = np.array([np.sin(phase), np.sin(phase * 1.13 + 1.0)]) * self.tremor * self.scale
            center = center + shake
        common = dict(center=tuple(center), scale=self.scale, noise=self.noise, seed=self._seed)
        if self.fist:
            return [synth.fist(**common)]
        if self.thumbs_up:
            # 握った手を横へ倒し、親指を真上へ立てる（実際の 👍 の写り方）。
            return [synth.make_hand(curls={f: 1.0 for f in ("index", "middle", "ring", "pinky")}, thumb_curl=0.0, rotation_deg=75.0, **common)]
        if self.peace:
            hand = synth.peace(**common)
        else:
            hand = synth.pinch(finger=self.finger, ratio=self.gap, curls=dict(self._CURLS[self.finger]), **common)
        if self.frame_edge and (hand.xy_raw.min() < 0.0 or hand.xy_raw.max() > 1.0):
            return []
        return [hand]

    def move_iso(self, delta) -> None:
        """手のひらの中心を、距離が等方的な座標で delta だけ動かす。"""
        aspect = 4 / 3
        self.center = self.center + np.array([delta[0] / aspect, delta[1]])

    def palm_size(self) -> float:
        return self.observe()[0].palm_size if self.visible else 0.0
