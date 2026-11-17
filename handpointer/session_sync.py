"""手の位置と画面の対応をずらさない Session。元の handpointer の session.py を継承して 1 か所だけ変える。

元の handpointer は、グーでスクロールしている間・ピースの間・音声入力の手つきの間・手を見失った間は
カーソルを止め、再開するときに「いまの手の位置が止めた位置を指す」ように対応をずらす
（_resume_pointer で mapping.rebase）。カーソルは飛ばないが、ずれが積み重なって、
画面の上を指しているのに腕は下がっている、という食い違いが起きる。

handpointer は手の動かす範囲を学習して画面全体に対応させているので、ずらす必要がない。
再開しても対応はずらさず、カーソルは手の位置へ戻る（motion.py の補間で滑らかに移る）。

カーソルを止めている間（ピースなど）も、手の形のカーソル（HUD）は手の位置に置く（status.glyph_at）。
手の絵の位置にも、カーソルと同じ平滑化（1€ フィルタ）を掛ける。生の位置のまま置くと、landmark の揺れでガタつく。
スクロールしている間は、実際のカーソルも手の絵と同じ位置へ動かす（元の handpointer はスクロール中カーソルを止める）。

目線で飛んだあとや拡大鏡を閉じたあとは、assist.py が意図して対応をずらす。そのずれは
手を動かしている間に少しずつ戻す（assist.py）。

ピースでの終了は、ピースを止めて stop_delay 秒（既定 1 秒）たってから円を出し始め、そこから
stop_hold 秒（既定 0.7 秒）で円が一周して終了する。元の handpointer はピースにした瞬間から解除の円を出すので、
ウィンドウの切り替えのように一瞬ピースにするだけでも円が出て目障りだった。

ピースのまま上下に振る操作も足している（元の handpointer は左右に振るとデスクトップの切り替え）。

  上に振る   Mission Control を開く（Control + ↑。macOS の既定のショートカット）
  下に振る   開いている Mission Control を閉じて元の画面に戻る（Esc）

判定は元の handpointer の左右に振る判定（gestures.SwipeDetector）に、縦と横を入れ替えた位置を渡して使う。
条件（手のひら 1 つぶん以上・逆向きの動きが小さい・ピースを解くまで次を受け付けない）も同じになる。
下に振ったときに Esc を送るのは、こちらで Mission Control を開いたあとだけにする。開いていないのに
Esc を送ると、使っているアプリのダイアログなどを閉じてしまう。Mission Control でウィンドウを
クリックすると閉じるので、そのときも閉じたとみなす。

👍（親指を立てた手）を display_hold 秒（既定 1 秒）保つと、操作するディスプレイを次へ切り替える
（switch_display を渡したときだけ）。切り替える先と、手と画面の対応の作り直しは app.py が受け持つ。
👍 はグーと同じく 4 本の指を握るので、元の handpointer の判定ではグー（スクロール）になる。
グーより先に見分けて、👍 の間はスクロールもクリックもしない。続けて切り替えるときは、👍 を一度解く。
"""

from __future__ import annotations

import numpy as np

from .controller import BUTTON_LEFT
from .filters import OneEuroFilter
from .gestures import HoldTimer, PoseThresholds, SwipeDetector, is_curled, is_fist_shape
from .hand import FINGER_CHAINS, LONG_FINGERS, NUM_LANDMARKS, THUMB_CMC, THUMB_TIP, Hand
from .session import Session, SessionStatus, State

# 👍 の判定。値は合成モデルでの実測から決めている。
# 親指を立てた 👍 は、伸び具合 1.00・指先と手のひらの距離 1.19・手のいちばん上の点との差 0.41 以上
# （手のひら比）。親指を握り込まないグー（親指を少し曲げて添える）は 0.97・0.87・-0.36 で、差で外れる。
THUMB_STRAIGHT_MIN = 0.90
THUMB_REACH_MIN = 1.0  # 親指の先と手のひらの中心の距離（手のひら比）
THUMB_LEAD_MIN = 0.20  # 親指の先が、ほかのどの点よりどれだけ上にあるか（手のひら比）
THUMB_UP_MAX_DEG = 50.0  # 親指の向きと真上のなす角
THUMB_GRACE_SEC = 0.3  # 判定が途切れても、握った手のままならこの間は 👍 の続きとみなす

_OTHER_POINTS = [i for i in range(NUM_LANDMARKS) if i not in FINGER_CHAINS["thumb"]]


def is_thumbs_up(hand: Hand, th: PoseThresholds | None = None) -> bool:
    """親指だけを上へ立てて、ほかの 4 本を握った手か。"""
    th = th or PoseThresholds()
    if not all(is_curled(hand, finger, th) for finger in LONG_FINGERS):
        return False
    if hand.straightness("thumb") < THUMB_STRAIGHT_MIN or hand.tip_to_palm_ratio("thumb") < THUMB_REACH_MIN:
        return False
    pts = hand.pts
    direction = pts[THUMB_TIP] - pts[THUMB_CMC]
    length = float(np.linalg.norm(direction))
    if length < 1e-9:
        return False
    # 画像の y は下向き。真上は (0, -1)。
    if np.degrees(np.arccos(np.clip(-direction[1] / length, -1.0, 1.0))) > THUMB_UP_MAX_DEG:
        return False
    lead = (float(pts[_OTHER_POINTS, 1].min()) - float(pts[THUMB_TIP, 1])) / hand.palm_size
    return lead >= THUMB_LEAD_MIN


class SyncSession(Session):
    def __init__(
        self,
        *args,
        stop_delay: float = 1.0,
        stop_hold: float = 0.7,
        switch_display=None,
        display_hold: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        # 呼ぶと操作するディスプレイを次へ移し、移った向き（"up" / "down" / "left" / "right"）を返す。
        # 移る先が無ければ None。None を渡すと 👍 を見ない。
        self.switch_display = switch_display
        self._display_hold = HoldTimer(max(float(display_hold), 0.1), self.cfg.hold_grace_sec)
        self._display_locked = False
        self._thumb_until = 0.0
        self._display_progress = 0.0
        self._display_switch: str | None = None
        # 終了の計測は stop_delay + stop_hold 秒。始めの stop_delay 秒の間は、表示に進み具合を出さない。
        self.stop_delay = max(float(stop_delay), 0.0)
        self.stop_hold = max(float(stop_hold), 0.1)
        self._deactivate = HoldTimer(self.stop_delay + self.stop_hold, self.cfg.hold_grace_sec)
        # カーソルと同じ強さで均す。先読みは掛けない（止めたときに行き過ぎるため）。
        self._glyph_filter = OneEuroFilter(self.cfg.smooth_min_cutoff, self.cfg.smooth_beta, d_cutoff=self.cfg.smooth_d_cutoff)
        self._glyph_time: float | None = None
        cfg = self.cfg
        self._vswipe = SwipeDetector(
            distance_palms=cfg.swipe_distance_palms,
            window_sec=cfg.swipe_window_sec,
            arm_sec=cfg.swipe_arm_sec,
            cooldown_sec=cfg.swipe_cooldown_sec,
            vertical_tolerance=cfg.swipe_vertical_tolerance,
            grace_sec=cfg.swipe_grace_sec,
        )
        self._vswipe_locked = False
        self.mission_control = False  # こちらで Mission Control を開いているか

    def _resume_pointer(self, hand: Hand) -> None:
        """止めていたポインタを、手の位置のまま再開する（対応をずらさない）。"""
        self._frozen_at = None

    def update(self, hands, now: float | None = None) -> SessionStatus:
        self._display_progress = 0.0
        self._display_switch = None
        status = super().update(hands, now)
        status.display_progress = self._display_progress
        status.display_switch = self._display_switch
        status.deactivate_progress = self._stop_progress(status.deactivate_progress)
        status.vswipe = self._update_vertical_swipe(status, now)
        # カーソルを止めている間（スクロール・ピースなど）も、手の絵は手の位置に置く。
        status.glyph_at = None
        if self._frozen_at is not None and status.hand is not None and now is not None:
            target = self.mapper.to_screen(self._pointer_raw(status.hand))
            if self._glyph_time is None:
                # 止め始め。いまのカーソル位置から均し始め、手の位置へ滑らかに移す。
                self._glyph_filter.reset()
                start = self.controller.position if self.controller.position is not None else target
                self._glyph_filter.update(start, 1 / 30)
            dt = 1 / 30 if self._glyph_time is None else max(now - self._glyph_time, 1e-3)
            status.glyph_at = self._glyph_filter.update(target, dt)
            self._glyph_time = now
            if status.scrolling:
                self._follow_while_scrolling(status, dt)
        else:
            self._glyph_time = None
        return status

    def _update_active(self, hands, now: float, dt: float, status: SessionStatus) -> None:
        if self.switch_display is not None:
            hand = self._match_locked(hands, now)
            if hand is not None and BUTTON_LEFT not in self.controller.pressed:
                thumb = is_thumbs_up(hand, self.cfg.pose_thresholds)
                if thumb:
                    self._thumb_until = now + THUMB_GRACE_SEC
                if thumb or (now < self._thumb_until and is_fist_shape(hand, self.cfg.pose_thresholds)):
                    self._hold_thumb(hand, thumb, now, status)
                    return
            self._display_hold.update(False, now)
            if hand is not None:
                self._display_locked = False  # 👍 を解いた。次の切り替えを受け付ける
        super()._update_active(hands, now, dt, status)

    def _hold_thumb(self, hand: Hand, thumb: bool, now: float, status: SessionStatus) -> None:
        """👍 を保っている間。カーソルを止め、保った時間が display_hold に達したらディスプレイを移る。"""
        status.hand = hand
        self._last_seen = now
        self._last_pos = hand.palm_center_raw.copy()
        self.controller.release_all(now)
        self._index_pinch.suppress()
        self._middle_pinch.suppress()
        self._pending_press_at = None
        self._click_hold = None
        self._reset_scroll()
        self._freeze_pointer()
        self._deactivate.update(False, now)
        if self._display_locked:
            self.note = "thumbs up (release once to switch again)"
            return
        fired = self._display_hold.update(thumb, now)
        self._display_progress = max(self._display_hold.progress, 0.01)
        self.note = f"hold thumbs up to switch display... {int(self._display_hold.progress * 100)}%"
        if not fired:
            return
        self._display_locked = True
        self._display_progress = 0.0
        direction = self.switch_display()
        if direction is None:
            self.note = "no other display"
            return
        # 新しいディスプレイで、いまの手の位置が指す所へカーソルを置く（平滑化は前の画面から引きずらない）。
        self.mapper.reset_offset()
        self._filter.reset()
        target = self.mapper.to_screen(self._pointer_raw(hand))
        self._filter.update(target, 1 / 30)
        self.controller.move_to(float(target[0]), float(target[1]))
        self._frozen_at = target.copy()
        self._glyph_time = None
        self._display_switch = direction
        self.note = f"display {direction}"

    def _follow_while_scrolling(self, status: SessionStatus, dt: float) -> None:
        """スクロールしている間も、カーソルを手の絵と同じ位置へ動かす。

        元の handpointer はスクロールの間カーソルを止める。止めたままだと、スクロールを終えたときに
        カーソルが手の位置へ急に動き、手の絵もカーソルの側へ引き寄せられて見えた（試験で 1 フレームに
        192px）。スクロールの量は手の動きから決まるので（session.py）、カーソルを動かしても変わらない。

        カーソルの均し（元の handpointer の 1€ フィルタ）も、この位置から続くように合わせておく。
        合わせないと、スクロールを終えた所で、スクロールを始める前の古い位置から均し直してしまう。
        """
        point = status.glyph_at
        self.controller.move_to(float(point[0]), float(point[1]))
        status.cursor = point.copy()
        self._filter.reset()
        self._filter.update(point, dt)

    def _stop_progress(self, shown: float) -> float:
        """終了の進み具合を、ピースを stop_delay 秒止めたあとの分だけに直す。それまでは 0（表示しない）。

        元の handpointer は計測が始まる前でも 0.01 を出して円を見せる。ここではそれも出さない。
        """
        if shown <= 0.0:
            return 0.0
        held = self._deactivate.progress * self._deactivate.hold_sec
        if held < self.stop_delay:
            return 0.0
        return max(min((held - self.stop_delay) / self.stop_hold, 1.0), 0.01)

    def _update_vertical_swipe(self, status: SessionStatus, now: float | None) -> int:
        """ピースのまま上下に振ったら Mission Control を開け閉めする。上で -1、下で +1、それ以外は 0。"""
        if now is None or self.state is not State.ACTIVE or status.hand is None:
            self._vswipe.reset()
            return 0
        if self.mission_control and self.controller.pressed:
            self.mission_control = False  # Mission Control でウィンドウを選んだ。閉じている
        # ピースを解いたら、次に振るのを受け付ける（左右に振る判定と同じ決まり）。
        if self._vswipe_locked and now >= self._peace_until:
            self._vswipe_locked = False
        watching = now < self._peace_until and not self._vswipe_locked
        point = status.hand.pinch_point(self.cfg.pointer_bias)
        direction = self._vswipe.update((point[1], point[0]), status.hand.palm_size, watching, now)
        if not direction:
            return 0
        self._vswipe_locked = True
        self._deactivate.reset()  # 振ったあとピースを保っていても、終了へ進まないようにする
        self._swipe.reset()
        if direction < 0:
            self.controller.backend.key_combo("up", ("ctrl",))
            self.mission_control = True
            self.note = "mission control"
        elif self.mission_control:
            self.controller.backend.key_combo("escape")
            self.mission_control = False
            self.note = "back from mission control"
        return direction
