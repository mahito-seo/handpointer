"""目線とウィンクによる補助。手の操作は元の handpointer の session.py にそのまま任せる。

手の操作（ピースでの開始・終了、つまんでクリック・ドラッグ、中指で右クリック、
グーでスクロール、ピースで横に振ってデスクトップ切り替え、電話の手つきで音声入力）と、
手の位置からカーソル位置を決める方法（有効領域の絶対対応・平滑化・先読み）は
元の handpointer と同じにしている。ここでは、その上に次の 2 つを重ねるだけにする。

  飛ぶ     行き先を見てから、止めていた手をその方向へ動かし始めると、見ている場所へ飛ぶ。
           既定では使わない（--warp で使う）。人は手を動かす向きを自然に見るので、
           腕を元の位置へ戻すだけの動きでも飛んでしまい、手の位置と画面の対応がずれた
           （試験で確かめた）。
  拡大鏡   どちらかの目でウィンクすると開く。開いている間は
           手の動きを precision 倍（既定 0.18、約 1/5.5）にして、ごくゆっくり動かす

どちらも元の handpointer にある「有効領域のずらし」（mapping.py の rebase）で実現する。
いまの手の位置が狙った場所を指すように対応をずらすので、カーソルは飛ばない。
手の位置と画面の対応はなるべく一致させておきたい（session_sync.py）ので、飛んだあとや
拡大鏡を閉じたあとのずれは、手を動かしている間に少しずつ戻す（offset_recover）。

以前は左目のウィンクで手を切り離せた（手を置き直すための一時停止）。手を置き直すのは
対応をずらすことと同じで、手と画面の対応を一致させる方針と矛盾するのでやめた。
片目だけのウィンクが苦手な人も多いので、どちらの目のウィンクでも拡大鏡を開け閉めできる。

拡大鏡は勝手には閉じない。閉じるのはウィンクと、追跡の終了のときだけ。
押そうとしている最中に消えると操作できないため。カーソルが拡大の範囲の端に
近づいたら、範囲のほうを付いていかせる。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .face import FaceObservation
from .gestures import Pose
from .kalman import GazeKalman
from .mapping import Mapper
from .model import Profile
from .session import Session, SessionStatus, State
from .targets import choose_target
from .winks import WinkConfig, WinkDetector, WinkResult
from .zoom import ZoomConfig, ZoomLens

# 瞳の landmark は 1 フレームだけ大きく跳ねることがある。直近の中央値を使う。
EYE_MEDIAN_FRAMES = 3


@dataclass
class PrecisionMapper(Mapper):
    """拡大鏡を開いている間だけ、手の動きを precision 倍にして伝える対応。

    開いた時点の手の位置とカーソル位置を基準にし、そこからの手の動きを縮める。
    閉じるときは、いまの手の位置がいまのカーソル位置を指すように有効領域をずらす。
    """

    precision: float = 1.0
    anchor_screen: np.ndarray | None = None
    anchor_base: np.ndarray | None = None
    # 速く動かしたときの倍率の上げ方（accelerate）。速さは画面の高さに対する割合 / 秒。
    accel_slow: float = 0.12  # これより遅ければ precision 倍のまま（狙いを定める動き）
    accel_fast: float = 0.30  # これより速ければ等倍（遠くへ運ぶ動き）
    accel_window: float = 0.1  # 速さを測る時間
    # まっすぐさを測る時間と、倍率を上げ始めるまっすぐさ。行って戻る手の震えは、道のりが長いのに
    # 始点と終点が近い（3Hz の震えの 1 周期が約 0.3 秒）。運ぶ動きはほぼ 1。
    straight_window: float = 0.3
    straight_min: float = 0.5
    straight_full: float = 0.8
    # 直前 straight_window 秒の移動がこれ（画面の高さに対する割合）に満たなければ倍率を上げない。
    # 止めていた手がぴくっと動くと、その一瞬はまっすぐ速く動いたように見える。運ぶ動きはすぐ超える。
    accel_min_move: float = 0.05
    _trail: list | None = None

    @classmethod
    def from_mapper(cls, mapper: Mapper) -> "PrecisionMapper":
        return cls(
            region=mapper.region,
            screen_w=mapper.screen_w,
            screen_h=mapper.screen_h,
            screen_x=mapper.screen_x,
            screen_y=mapper.screen_y,
            offset=mapper.offset.copy(),
            outside_allow=mapper.outside_allow,
        )

    @property
    def precise(self) -> bool:
        return self.anchor_screen is not None

    def to_screen(self, point, clamp_to_screen: bool = True) -> np.ndarray:
        if self.anchor_screen is None:
            return super().to_screen(point, clamp_to_screen)
        base = super().to_screen(point, clamp_to_screen=False)
        out = self.anchor_screen + (base - self.anchor_base) * self.precision
        if clamp_to_screen:
            out = np.array([
                min(max(out[0], self.screen_x), self.screen_x + self.screen_w - 1),
                min(max(out[1], self.screen_y), self.screen_y + self.screen_h - 1),
            ])
        return out

    def rebase(self, point, target_screen) -> None:
        if self.anchor_screen is None:
            super().rebase(point, target_screen)
            return
        # 縮めている間は基準のほうを取り直す。有効領域をずらすと縮める前の対応が変わってしまう。
        self.anchor_screen = np.asarray(target_screen, dtype=np.float64).copy()
        self.anchor_base = super().to_screen(point, clamp_to_screen=False)

    def accelerate(self, point, now: float) -> float:
        """拡大鏡を開いている間、手を速く動かした分だけ倍率を上げる。毎フレーム 1 回呼ぶ。いまの倍率を返す。

        一律に precision 倍だと、拡大鏡の外のボタンへ運ぶには手を 1/precision 倍も動かすことになり、
        手がカメラの外へ出てしまう。マウスの加速と同じく、ゆっくりの動き（狙いを定める）は precision 倍、
        速い動き（運ぶ）は等倍に近づける。上げた分は基準の位置（anchor_screen）をずらして伝える。
        """
        if self.anchor_screen is None:
            return 1.0
        base = super().to_screen(point, clamp_to_screen=False)
        trail = self._trail if self._trail is not None else []
        last = trail[-1][1] if trail else base
        trail.append((now, base.copy()))
        while len(trail) > 2 and now - trail[1][0] >= self.straight_window:
            del trail[0]
        self._trail = trail
        recent = [entry for entry in trail if now - entry[0] <= self.accel_window + 1e-6] or trail[-1:]
        span = max(now - recent[0][0], 1e-3)
        speed = float(np.linalg.norm(base - recent[0][1])) / span / max(self.screen_h, 1)
        t = min(max((speed - self.accel_slow) / max(self.accel_fast - self.accel_slow, 1e-6), 0.0), 1.0)
        path = sum(float(np.linalg.norm(b[1] - a[1])) for a, b in zip(trail, trail[1:]))
        net = float(np.linalg.norm(base - trail[0][1]))
        straight = net / path if path > 1e-6 else 0.0
        if net < self.accel_min_move * max(self.screen_h, 1):
            t = 0.0
        t *= min(max((straight - self.straight_min) / (self.straight_full - self.straight_min), 0.0), 1.0)
        gain = self.precision + (1.0 - self.precision) * t
        self.anchor_screen = self.anchor_screen + (base - last) * (gain - self.precision)
        # 画面の外まで基準をずらすと、戻すときに同じだけ手を戻すまで端に張り付く。画面の中に留める。
        out = self.anchor_screen + (base - self.anchor_base) * self.precision
        low = np.array([self.screen_x, self.screen_y], dtype=np.float64)
        high = low + np.array([self.screen_w - 1, self.screen_h - 1], dtype=np.float64)
        self.anchor_screen = self.anchor_screen + (np.clip(out, low, high) - out)
        return gain

    def enter_precision(self, point, cursor, precision: float) -> None:
        self._trail = None
        self.precision = float(precision)
        self.anchor_screen = np.asarray(cursor, dtype=np.float64).copy()
        self.anchor_base = super().to_screen(point, clamp_to_screen=False)

    def leave_precision(self, point, cursor) -> None:
        self.anchor_screen = None
        self.anchor_base = None
        if point is not None and cursor is not None:
            super().rebase(point, cursor)


class Fixation:
    """視線がひとところに止まっているかを見る。止まった場所と、その時の目の特徴を覚える。"""

    # hold は止まったとみなすまでの時間。0.2 秒では、視線の均しの遅れでちらっと見ただけの
    # 場所（0.1 秒）まで止まったとみなした（試験で確かめた）。
    def __init__(self, radius: float = 60.0, hold: float = 0.3, fresh: float = 0.4) -> None:
        self.radius = radius
        self.hold = hold
        self.fresh = fresh  # 視線が離れてからも、この時間は止まっていた場所を使う
        self._window: list[tuple[float, np.ndarray]] = []
        self.center: np.ndarray | None = None
        self.features = None
        self.since: float | None = None  # 同じ場所を見続け始めた時刻
        self._last = -1e9

    def update(self, now: float, gaze, features=None) -> None:
        gaze = np.asarray(gaze, dtype=np.float64)
        self._window.append((now, gaze))
        while self._window and now - self._window[0][0] > self.hold:
            self._window.pop(0)
        points = np.array([p for _, p in self._window])
        center = points.mean(axis=0)
        span = now - self._window[0][0]
        if span >= self.hold * 0.8 and np.all(np.linalg.norm(points - center, axis=1) <= self.radius):
            same = (
                self.center is not None
                and now - self._last <= self.fresh
                and float(np.linalg.norm(center - self.center)) <= self.radius
            )
            if not same:
                self.since = now - span
            self.center, self.features, self._last = center, features, now

    def get(self, now: float):
        if self.center is None or now - self._last > self.fresh:
            return None
        return self.center

    def reset(self) -> None:
        self._window.clear()
        self.center = None
        self.since = None


@dataclass
class AssistConfig:
    warp: bool = False
    # 飛ぶ条件。視線とカーソルの距離（px）、手の動く向きと視線の方向のなす角の cos。
    warp_min: float = 220.0
    warp_cos: float = 0.5
    # 手が止まっているとみなす速さ（手のひら / 秒、session.py の status.speed）。
    # 元の handpointer の実測では、静止していても landmark の揺れで 0.6 前後まで出る。
    still_speed: float = 0.7
    still_sec: float = 0.25
    # 止まっていた位置からこれだけ動いたら動き出しとみなす（正規化カメラ座標）。
    onset_dist: float = 0.012
    onset_window: float = 0.4
    # 飛んだあと、手がまた止まるまでカーソルを飛んだ先に留める最長の時間（秒）。
    # 動き始めの手は合図で、そのまま伝えると飛んだ先を行き過ぎる。
    settle: float = 0.4
    # 拡大鏡を開いている間の手の動きの倍率。「ごくゆっくり」動かすための値。
    # 1/8（0.125）では遅すぎるという声があり、少しだけ上げた。
    precision: float = 0.18
    # 飛んだあと・拡大鏡を閉じたあとのずれを戻す速さ。手を手のひら 1 つぶん動かすと、
    # ずれが exp(-offset_recover) 倍になる（2.0 で約 1/7）。
    offset_recover: float = 2.0
    # 飛んだあと手で直して押したら、視線モデルの標本にする（この時間内・この距離以上）。
    adapt: bool = True
    adapt_sec: float = 5.0
    adapt_min_px: float = 8.0
    zoom: ZoomConfig = field(default_factory=ZoomConfig)


@dataclass
class AssistResult:
    gaze: np.ndarray | None = None
    warped: bool = False
    zoom_opened: str = ""  # 開いたきっかけ
    zoom_closed: str = ""
    wink: WinkResult | None = None


class EyeAssist:
    def __init__(
        self,
        profile: Profile,
        session: Session,
        targets=None,
        config: AssistConfig | None = None,
        wink_config: WinkConfig | None = None,
        log=print,
    ) -> None:
        self.profile = profile
        self.session = session
        if not isinstance(session.mapper, PrecisionMapper):
            session.mapper = PrecisionMapper.from_mapper(session.mapper)
        self.mapper: PrecisionMapper = session.mapper
        self.targets = targets
        self.cfg = config or AssistConfig()
        self.log = log
        # 下限は人が狙った点から無意識にずれる大きさ（視角でおよそ 1 度、ノートの画面で 35〜40px）。
        self.sigma = float(np.clip(profile.gaze_bias_px, 35.0, 120.0))
        self.winks = WinkDetector(profile.wink, wink_config)
        self.zoom = ZoomLens(tuple(profile.screen), self.cfg.zoom)
        self.gaze_filter = GazeKalman(np.asarray(profile.gaze_noise))
        self.fixation = Fixation()
        self.gaze: np.ndarray | None = None
        self.adapted = 0
        self._eyes: deque[np.ndarray] = deque(maxlen=EYE_MEDIAN_FRAMES)
        self._last_time: float | None = None
        self._rest_point: np.ndarray | None = None
        self._still_since: float | None = None
        self._moving_since: float | None = None
        self._settle_until = -1.0
        self._warp: tuple[np.ndarray, tuple | None, float] | None = None
        self._was_down = False

    # ---- 視線 ---------------------------------------------------------

    def _update_gaze(self, now: float, obs: FaceObservation, dt: float, frozen: bool) -> None:
        if frozen or not self.profile.gaze_ready:
            return
        self._eyes.append(obs.eye.copy())
        eye = np.median(np.array(self._eyes), axis=0)
        profile = self.profile
        gaze = self.gaze_filter.update(profile.to_screen(profile.gaze.predict(eye, obs.head)), dt)
        self.gaze = gaze
        self.fixation.update(now, gaze, (eye.copy(), obs.head.copy()))

    def _snap(self, point):
        """point の近くの押せる部品の中心。"""
        if self.targets is None or point is None:
            return None
        candidates = self.targets.nearby(point, self.sigma)
        target = choose_target(point, candidates, self.sigma)
        return None if target is None else target.center

    # ---- 毎フレーム ---------------------------------------------------

    def update(self, now: float, obs: FaceObservation | None, status: SessionStatus) -> AssistResult:
        """session.update の直後に呼ぶ。"""
        dt = 1 / 30 if self._last_time is None else max(now - self._last_time, 1e-3)
        self._last_time = now
        result = AssistResult()
        session = self.session
        active = status.state is State.ACTIVE

        wink = None
        if obs is not None:
            wink = self.winks.update(now, obs.blink)
            result.wink = wink
            self._update_gaze(now, obs, dt, wink.frozen)
        result.gaze = self.gaze

        if not active:
            # 追跡が終わった。拡大鏡を閉じ、対応のずれも捨てる。
            if self.zoom.is_open:
                self.zoom.close(now, "追跡の終了")
                self.mapper.leave_precision(None, None)
                result.zoom_closed = "追跡の終了"
            self.mapper.reset_offset()
            self._rest_point = None
            return result

        # ウィンク（どちらの目でもよい）で拡大鏡の開け閉め。
        if wink is not None and wink.click in ("right", "left"):
            if self.zoom.is_open:
                self._close_zoom(now, status, "ウィンク", result)
            else:
                self._open_zoom(now, status, "ウィンク", result)
        if status.hand is None or status.pointer_raw is None:
            return result

        busy = status.left_down or status.scrolling or status.pose in (Pose.PEACE, Pose.FIST)
        self._track_hand(now, status)
        fixed = self.fixation.get(now)
        # 見た方へ手を動かし始めたら飛ぶ。飛ぶ先の部品は、視線が止まっている間だけ探す（targets.py）。
        if self.targets is not None:
            self.targets.look(fixed if self.cfg.warp and not busy and fixed is not None else None, 2.0 * self.sigma)
        if self.cfg.warp and not busy and not self.zoom.is_open and fixed is not None:
            self._maybe_warp(now, status, fixed, result)
        if now < self._settle_until:
            # 飛んだ先に留める。いまの手の位置が飛んだ先を指すように対応をずらし続ける。
            target = self._warp[0]
            self.mapper.rebase(status.pointer_raw, target)
            session._filter.reset()
            session.controller.move_to(float(target[0]), float(target[1]))
        elif not self.zoom.is_open:
            self._recover_offset(status, dt)

        if self.zoom.is_open:
            self.mapper.accelerate(status.pointer_raw, now)
        if self.zoom.is_open and session.controller.position is not None:
            self.zoom.follow(session.controller.position)

        self._learn_from_warp(now, status)
        return result

    # ---- 手の動き出し -------------------------------------------------

    def _track_hand(self, now: float, status: SessionStatus) -> None:
        """止めた手の位置（rest）と、そこからの動き出し（onset）を見る。

        止めた位置は、ごく小さなずれにだけ付いていかせる。速さが閾値を下回っている間ずっと
        取り直すと、加速しきる前の動き出しにまで付いていき、短く動かしただけでは
        動き出しとみなせない（試験で確かめた）。
        """
        cfg = self.cfg
        point = status.pointer_raw
        still = status.speed <= cfg.still_speed
        if still:
            if self._still_since is None:
                self._still_since = now
            if now - self._still_since >= cfg.still_sec:
                self._settle_until = -1.0  # 手が止まった。ここからの動きは合わせに使う
        else:
            self._still_since = None

        if self._rest_point is None:
            if still and now - self._still_since >= cfg.still_sec:
                self._rest_point = point.copy()
                self._moving_since = None
            return
        distance = float(np.linalg.norm(point - self._rest_point))
        if distance < cfg.onset_dist * 0.5:
            if still:
                self._rest_point = self._rest_point * 0.9 + point * 0.1
            self._moving_since = None
        elif distance >= cfg.onset_dist and self._moving_since is None:
            self._moving_since = now

    def _maybe_warp(self, now: float, status: SessionStatus, fixed, result: AssistResult) -> None:
        cfg = self.cfg
        cursor = self.session.controller.position
        if self._rest_point is None or cursor is None or now < self._settle_until:
            return
        if self._moving_since is None:
            return
        if now - self._moving_since > cfg.onset_window:
            self._rest_point = None  # 動き出しの合図ではなかった。次に止まるまで飛ばない
            return
        moved = status.pointer_raw - self._rest_point
        target = self._snap(fixed)
        target = np.asarray(fixed if target is None else target, dtype=np.float64)
        to_gaze = target - cursor
        distance = float(np.linalg.norm(to_gaze))
        if distance <= cfg.warp_min:
            return
        cos = float(to_gaze @ moved) / (distance * float(np.linalg.norm(moved)))
        self._rest_point = None
        if cos < cfg.warp_cos:
            return
        self.mapper.rebase(status.pointer_raw, target)
        self.session._filter.reset()
        self.session.controller.move_to(float(target[0]), float(target[1]))
        self._warp = (target.copy(), self.fixation.features, now)
        self._settle_until = now + cfg.settle
        result.warped = True

    # ---- 拡大鏡と切り離し ---------------------------------------------

    def _open_zoom(self, now: float, status: SessionStatus, reason: str, result: AssistResult) -> None:
        """拡大鏡を開く。いまのカーソルの位置を中心にし、カーソルは一切動かさない。

        以前は凝視していた場所（部品があればその中心）へカーソルを移していた。目線の推定は数十〜
        200px ずれるので、開くたびにカーソルが飛び、手と画面の対応もずれた（試験で 21〜147px）。
        カーソルの均しの状態にも触らない。触ると、均しの遅れの分だけカーソルが動く。
        """
        cursor = self.session.controller.position
        if cursor is None or status.pointer_raw is None:
            return
        self.mapper.enter_precision(status.pointer_raw, cursor, self.cfg.precision)
        self.zoom.open(cursor, now)
        result.zoom_opened = reason
        self.log(f"拡大した（{reason}）")

    def move_to_display(self, screen: tuple[int, int, int, int], now: float) -> None:
        """操作するディスプレイが変わった。拡大鏡を閉じ、拡大する範囲をそのディスプレイに収める。"""
        if self.zoom.is_open:
            self.zoom.close(now, "ディスプレイの切り替え")
            self.mapper.leave_precision(None, None)
        self.zoom.screen = tuple(screen)
        self._rest_point = None

    def _close_zoom(self, now: float, status: SessionStatus, reason: str, result: AssistResult) -> None:
        self.zoom.close(now, reason)
        # いまの手の位置がいまのカーソル位置を指すように対応をずらす。カーソルは動かない。
        self.mapper.leave_precision(status.pointer_raw, self.session.controller.position)
        result.zoom_closed = reason
        self.log(f"拡大を閉じた（{reason}）")

    def _recover_offset(self, status: SessionStatus, dt: float) -> None:
        """飛んだあと・拡大鏡を閉じたあとの対応のずれを、手を動かしている間に少しずつ戻す。

        止めている手では戻さない（カーソルが勝手に動いて見えるため）。動かしている間なら、
        手の動きに紛れて気づきにくい。
        """
        offset = self.mapper.offset
        if not offset.any() or status.speed <= self.cfg.still_speed or status.left_down:
            return
        offset *= float(np.exp(-self.cfg.offset_recover * status.speed * dt))
        if float(np.abs(offset).max()) < 1e-4:
            offset[:] = 0.0

    # ---- 使いながらの学習 ---------------------------------------------

    def _learn_from_warp(self, now: float, status: SessionStatus) -> None:
        """飛んだ先から手で直して押したなら、押した位置を「本当に見ていた場所」として覚える。"""
        pressed = status.left_down and not self._was_down
        self._was_down = status.left_down
        if not pressed or self._warp is None:
            return
        point, features, stamp = self._warp
        self._warp = None
        cursor = self.session.controller.position
        if (
            not self.cfg.adapt
            or features is None
            or cursor is None
            or now - stamp > self.cfg.adapt_sec
            or np.linalg.norm(cursor - point) < self.cfg.adapt_min_px
        ):
            return
        self.profile.add_adapt_sample(features[0], features[1], self.profile.to_normalized(cursor))
        self.adapted += 1

    def zoom_info(self):
        """画面表示に渡す (拡大する範囲, 出す場所)。閉じていれば None。"""
        if not self.zoom.is_open:
            return None
        return self.zoom.source_rect(), self.zoom.display_rect()
