"""画面に重ねる表示（HUD）。元の handpointer の hud.py をそのまま流用し、拡大鏡（lens.py）を足した。

カメラ映像は出さず、状態だけを画面の上に示す。

  待機中     画面上部に小さく「ピースをすると開始」
  認識中     ピースの保持進捗を帯で表示
  追跡中     カーソル位置に手の形を描く（指の開閉がそのまま反映される）

macOS では透過・クリック透過・最前面のウィンドウを 2 枚使う。1 枚はカーソルに
追従する手の形、もう 1 枚は状態表示。全画面のウィンドウを 1 枚置いて毎フレーム
描き直すより、小さいウィンドウを動かすほうが負荷が小さい。

Cocoa の UI はメインスレッドからしか触れない。そのため撮影と検出は別スレッドで
動かし、このモジュールがメインスレッドで実行ループを持つ構成にしている。
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from .gestures import PoseThresholds, pose_report
from . import hand as H
from .hand import CONNECTIONS, FINGER_CHAINS, Hand
from .session import SessionStatus, State

# 追跡開始・終了を知らせる文字を出しておく時間。
FLASH_SEC = 1.4

# 手の形カーソルで、指先を強調する landmark。
FINGERTIPS = tuple(chain[-1] for chain in FINGER_CHAINS.values())

# 手の絵を当たり位置からどれだけ下へずらすか（手のひらの大きさを 1 とした値）。
# 当たり位置につまむ点が来るので、そこを手の絵で隠さないよう少しだけ下げる。
FINGERTIP_ANCHOR = 0.30

# 手を肉付きで描くための、landmark ごとの太さ（手のひらの大きさを 1 とした半径）。
# 骨の 1 本ずつを丸い端の太線で描き、根元から先へ細くしていくと、
# 線の集まりのまま指の形になる。実際の手の指の太さの比から決めている。
JOINT_RADIUS: dict[int, float] = {
    H.WRIST: 0.300,
    H.THUMB_CMC: 0.170, H.THUMB_MCP: 0.140, H.THUMB_IP: 0.115, H.THUMB_TIP: 0.098,
    H.INDEX_MCP: 0.120, H.INDEX_PIP: 0.104, H.INDEX_DIP: 0.090, H.INDEX_TIP: 0.080,
    H.MIDDLE_MCP: 0.124, H.MIDDLE_PIP: 0.108, H.MIDDLE_DIP: 0.093, H.MIDDLE_TIP: 0.082,
    H.RING_MCP: 0.118, H.RING_PIP: 0.102, H.RING_DIP: 0.088, H.RING_TIP: 0.078,
    H.PINKY_MCP: 0.106, H.PINKY_PIP: 0.090, H.PINKY_DIP: 0.078, H.PINKY_TIP: 0.070,
}

# 手のひらの輪郭に使う landmark。ここを塗って指の付け根をつなぐ。
PALM_OUTLINE = (H.WRIST, H.THUMB_CMC, H.INDEX_MCP, H.MIDDLE_MCP, H.RING_MCP, H.PINKY_MCP)

# 肌の色。上から順に、影・本体・当たった光。
SKIN = (0.93, 0.76, 0.65)
SKIN_SHADE = (0.72, 0.50, 0.42)
SKIN_LIGHT = (0.99, 0.89, 0.82)
NAIL = (0.99, 0.93, 0.91)


def bone_widths(size: float) -> list[tuple[int, int, float]]:
    """骨ごとの（始点, 終点, 線幅）。根元から先へ細くする。

    線幅は両端の太さの平均にする。1 本ずつ太さを変えて丸い端でつなぐと、
    間が埋まって先細りの指になる。
    """
    return [
        (a, b, (JOINT_RADIUS[a] + JOINT_RADIUS[b]) * size)
        for a, b in CONNECTIONS
    ]


def hand_glyph(hand: Hand, size: float, origin_raw=None) -> np.ndarray:
    """手の形をカーソル用の相対座標へ変換する。

    ポインタの位置を原点に置き、手のひらの大きさが size ピクセルになるよう
    拡大する。カメラからの距離が変わってもカーソルの大きさは一定になる。

    そのうえで全体を少し下へずらす。当たり位置に手の絵が重なると、
    クリックしたい対象が隠れてしまう。ずらす量は固定なので、指を曲げても
    カーソルの位置は動かない。

    返す座標は画面と同じ向き（y が下）。
    """
    if origin_raw is None:
        origin = hand.pinch_point()
    else:
        origin = np.array([float(origin_raw[0]) * hand.aspect, float(origin_raw[1])])
    scale = size / hand.palm_size
    return (hand.xy - origin) * scale + np.array([0.0, FINGERTIP_ANCHOR * size])


@dataclass
class HudFrame:
    """描画側が読み取る 1 枚分の状態。"""

    seq: int = 0
    kind: str = "idle"  # idle / arming / active / paused / lost
    label: str = "ピースをすると開始"
    progress: float = 0.0
    progress_kind: str = ""  # start / stop
    cursor: tuple[float, float] | None = None
    glyph: np.ndarray | None = None
    # 手の絵の大きさ（手のひらの長さ、ピクセル）。線の太さの基準にする。
    glyph_size: float = 64.0
    highlight: str = ""  # "" / click / scroll
    hint: str = ""
    flash: str = ""
    # 円形の進捗表示。0 なら出さない。
    ring: float = 0.0
    ring_label: str = ""
    ring_kind: str = ""  # start / stop / done
    # 実際には操作していないこと（--dry-run）を伝える。
    dry_run: bool = False
    # 上部の状態表示を出すか。
    show_pill: bool = True
    running: bool = True


class HudState:
    """撮影スレッドが書き、描画スレッドが読む状態。

    両者は別スレッドで動くので、受け渡しは lock で守り、
    描画側には毎回作り直した HudFrame を渡す（途中の値を見せない）。
    """

    def __init__(
        self,
        cursor_size: float = 72.0,
        pointer_source: str = "pinch",
        activate_hold: float = 1.2,
        dry_run: bool = False,
        debug: bool = False,
        warning: str = "",
        thresholds: PoseThresholds | None = None,
        status_bar: bool = True,
    ) -> None:
        self.cursor_size = float(cursor_size)
        self.pointer_source = str(pointer_source)
        self.activate_hold = float(activate_hold)
        self.dry_run = bool(dry_run)
        self.debug = bool(debug)
        # 権限が無いなど、真っ先に伝えるべきこと。あれば説明文の代わりに出す。
        self.warning = str(warning)
        self.thresholds = thresholds or PoseThresholds()
        self.status_bar = bool(status_bar)
        self._lock = threading.Lock()
        self._frame = HudFrame()
        self._seq = 0
        self._prev_kind = "idle"
        self._flash = ""
        self._flash_until = 0.0
        # 拡大鏡の (拡大する範囲, 出す場所)。撮影スレッドが書き、表示側が読む。閉じていれば None。
        self.zoom = None
        # 実際に出しているカーソル位置を返す関数（motion.py が 120 Hz で補間した位置）。
        # 手の形をカメラの周期の位置に置くと、補間して動くカーソルから遅れて飛び飛びに動く。
        self.cursor_source = None
        # 操作しているディスプレイ (x, y, 幅, 高さ)。変わったら、終了の円などをそのディスプレイへ移す。
        self.screen_rect = None
        # 手の絵を置く位置。カーソルを止めている間（スクロールなど）も手の位置に置くために使う。
        # None ならカーソルの位置に置く。
        self.glyph_at = None

    def read(self) -> HudFrame:
        with self._lock:
            return self._frame

    def stop(self) -> None:
        with self._lock:
            self._frame = HudFrame(seq=self._seq + 1, running=False, show_pill=False)

    def update(self, status: SessionStatus, now: float | None = None) -> HudFrame:
        """1 フレーム分の状態を作る。"""
        now = time.monotonic() if now is None else now
        kind, label, hint, progress, progress_kind, highlight = _describe(
            status, self.activate_hold, self.thresholds
        )
        if self.debug:
            hint = metrics_text(status)
        if self.dry_run:
            # 「確認のみ」の札だけでは気づかれないことがあったので、説明文でも言う。
            hint = "確認のみ・マウスは操作しない（--dry-run）"
        if self.warning:
            hint = self.warning

        # ウィンドウを切り替えたことを知らせる。一瞬の操作なので文字を残す。
        if status.swipe:
            self._flash = "右の画面へ →" if status.swipe > 0 else "← 左の画面へ"
            self._flash_until = now + FLASH_SEC
        moved = getattr(status, "display_switch", None)  # handpointer で足した、👍 でディスプレイを移る操作
        if moved:
            self._flash = DISPLAY_FLASH.get(moved, "別の画面へ")
            self._flash_until = now + FLASH_SEC
        vswipe = getattr(status, "vswipe", 0)  # handpointer で足した、ピースで上下に振る操作
        if vswipe:
            self._flash = "↑ Mission Control" if vswipe < 0 else "↓ 元の画面へ"
            self._flash_until = now + FLASH_SEC

        # 開始と終了は一瞬しか状態が変わらないので、少しの間だけ文字を残す。
        if kind == "active" and self._prev_kind in ("idle", "arming"):
            self._flash, self._flash_until = "追跡を開始", now + FLASH_SEC
        elif kind in ("idle", "arming") and self._prev_kind in ("active", "paused", "lost"):
            self._flash, self._flash_until = "追跡を終了", now + FLASH_SEC
        self._prev_kind = kind
        if now >= self._flash_until:
            self._flash = ""

        cursor = None if status.cursor is None else (float(status.cursor[0]), float(status.cursor[1]))
        glyph = None
        if kind in ("active", "paused", "voice") and status.hand is not None:
            glyph = hand_glyph(status.hand, self.cursor_size, status.pointer_raw)

        # 保持を求めている間は円形の表示を出す。開始直後は完了の印として満円を見せる。
        ring, ring_label, ring_kind = 0.0, "", ""
        if progress_kind == "start":
            ring, ring_label, ring_kind = max(progress, 0.02), "ピース", "start"
        elif progress_kind == "stop":
            ring, ring_label, ring_kind = max(progress, 0.02), "解除", "stop"
        elif progress_kind == "display":
            ring, ring_label, ring_kind = max(progress, 0.02), "画面移動", "display"
        elif progress_kind == "voice":
            label_text = "音声 切" if status.voice_on else "音声 入"
            ring, ring_label, ring_kind = max(progress, 0.02), label_text, "voice"
        elif self._flash == "追跡を開始":
            ring, ring_label, ring_kind = 1.0, "開始", "done"

        # 上部の表示は、ピースを認識している間だけ出す。ほかの場面では
        # 円と手の形カーソルだけで状況が分かるので、文字が出続けると目障りになる。
        # 権限の警告と、値を見たいとき、確認のみのときは例外として出す。
        show_pill = self.status_bar and (
            bool(self.warning)
            or self.debug
            or self.dry_run
            or kind == "arming"
            # 音声入力は画面に何も出ないので、入っていることを出し続ける。
            or status.voice_on
        )

        self._seq += 1
        frame = HudFrame(
            seq=self._seq,
            kind=kind,
            label=label,
            progress=progress,
            progress_kind=progress_kind,
            cursor=cursor,
            glyph=glyph,
            glyph_size=self.cursor_size,
            highlight=highlight,
            hint=hint,
            flash=self._flash,
            ring=ring,
            ring_label=ring_label,
            ring_kind=ring_kind,
            dry_run=self.dry_run,
            show_pill=show_pill,
        )
        with self._lock:
            self._frame = frame
        return frame


DISPLAY_FLASH = {"up": "↑ 上の画面へ", "down": "↓ 下の画面へ", "left": "← 左の画面へ", "right": "右の画面へ →"}

USAGE_HINT = "つまむ=クリック / グーで移動=スクロール / ピース=終了"


def metrics_text(status: SessionStatus) -> str:
    """判定に使っている実測値を 1 行にまとめる。

    クリックできないときに、つまみ距離が閾値まで下がっているのかを
    その場で確かめられるようにするためのもの。
    """
    hand = status.hand or status.debug_hand
    parts = []
    if hand is not None and hand.handedness != "Unknown":
        parts.append({"Left": "左手", "Right": "右手"}.get(hand.handedness, hand.handedness))
    parts.append(f"pose {status.pose.value}")
    if status.pinch:
        pinch = " ".join(f"{name[0]}={value:.2f}" for name, value in status.pinch.items())
        parts.append(f"つまみ {pinch}")
    parts.append(f"速さ {status.speed:.2f}")
    if abs(status.swipe_progress) > 0.05:
        parts.append(f"振り {status.swipe_progress:+.2f}")
    return "  ".join(parts)


# ピースが成立しないときの直し方。
_PEACE_ADVICE = {
    "人差し指が伸びている": "人差し指を伸ばす",
    "中指が伸びている": "中指を伸ばす",
    "薬指が曲がっている": "薬指を折りたたむ",
    "小指が曲がっている": "小指を折りたたむ",
    "2 本指が開いている": "2 本の指を開く",
    "親指が離れている": "親指を指先から離す",
    "立てた指と畳んだ指の差がある": "薬指と小指を手のひらに寄せる",
}


def peace_advice(hand: Hand, thresholds: PoseThresholds) -> str:
    """ピースに足りないものを短く伝える。

    何も出ないと、カメラに写っていないのか形が違うのか判断できない。
    足りない条件をそのまま出せば、直し方が一目で分かる。
    """
    report = pose_report(hand, thresholds)
    # 条件が増えたときに助言の登録漏れで落ちないよう、名前をそのまま出す。
    missing = [
        _PEACE_ADVICE.get(name, name) for name, ok in report["peace"].items() if not ok
    ]
    if not missing:
        return "そのまま保持する"
    return "・".join(missing[:2])


def _describe(
    status: SessionStatus,
    activate_hold: float = 1.2,
    thresholds: PoseThresholds | None = None,
) -> tuple[str, str, str, float, str, str]:
    """状態から、表示する種別・文言・補助説明・進捗を決める。"""
    if status.paused:
        return "paused", "一時停止中", "手の操作を受け付けていない", 0.0, "", ""
    if status.state is State.ACTIVE:
        if status.voice_progress > 0:
            return (
                "voice",
                "音声入力を切り替え",
                "そのまま保持する",
                status.voice_progress,
                "voice",
                "voice",
            )
        if getattr(status, "display_progress", 0.0) > 0:
            return "active", "別のディスプレイへ移る", "そのまま保持する", status.display_progress, "display", ""
        if status.deactivate_progress > 0:
            return (
                "active",
                "そのまま保持で終了",
                "横に振るとウィンドウ切り替え",
                status.deactivate_progress,
                "stop",
                "",
            )
        if status.hand is None:
            return (
                "lost",
                "手を見失った",
                f"カメラに手を戻すと続けられる（あと {status.lost_remaining:.0f} 秒）",
                0.0,
                "",
                "",
            )
        if status.voice_on:
            return "active", "音声入力中", "電話の手つきで止める", 0.0, "", "voice"
        if status.scrolling:
            return "active", "スクロール", "手を動かした向きに送る", 0.0, "", "scroll"
        if status.left_down:
            return "active", "クリック / ドラッグ", "指を離すと確定する", 0.0, "", "click"
        return "active", "追跡中", USAGE_HINT, 0.0, "", ""
    if status.state is State.ARMING:
        return "arming", "ピースを認識", "", status.arming_progress, "start", ""
    if status.debug_hand is not None:
        # 手は写っているがピースではない。何が足りないのかを具体的に出す。
        advice = peace_advice(status.debug_hand, thresholds or PoseThresholds())
        return "seen", "手を認識", advice, 0.0, "", ""
    return "idle", "ピースをすると開始", f"カメラの前でピースを {activate_hold:.1f} 秒", 0.0, "", ""


# ---- macOS の描画 -------------------------------------------------------


def is_available() -> bool:
    """この環境で HUD を出せるか。"""
    if sys.platform != "darwin":
        return False
    try:
        import AppKit  # noqa: F401
    except Exception:
        return False
    return True


def create(state: HudState, screen_rect: tuple[int, int, int, int]):
    """HUD を作る。使えない環境では None を返す。

    screen_rect は対象ディスプレイの (x, y, 幅, 高さ)。Quartz の座標系
    （左上が原点、y は下向き）で渡す。
    """
    if not is_available():
        return None
    try:
        return MacHud(state, screen_rect)
    except Exception as exc:  # 権限や描画環境の問題
        print(f"画面表示を初期化できなかった: {exc}", file=sys.stderr)
        return None


class MacHud:
    """透過ウィンドウ 2 枚による表示。"""

    def __init__(self, state: HudState, screen_rect: tuple[int, int, int, int]) -> None:
        from AppKit import (
            NSApplication,
            NSApplicationActivationPolicyAccessory,
            NSBackingStoreBuffered,
            NSColor,
            NSScreen,
            NSScreenSaverWindowLevel,
            NSWindow,
            NSWindowCollectionBehaviorCanJoinAllSpaces,
            NSWindowCollectionBehaviorFullScreenAuxiliary,
            NSWindowCollectionBehaviorIgnoresCycle,
            NSWindowCollectionBehaviorStationary,
            NSWindowStyleMaskBorderless,
        )

        self.state = state
        self.screen_rect = screen_rect
        self._app = NSApplication.sharedApplication()
        self._app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

        # Quartz は左上が原点、Cocoa は主ディスプレイの左下が原点。
        # 変換に使う高さは「原点 (0,0) にあるディスプレイ」の高さ。
        self._origin_height = _primary_height(NSScreen)

        behavior = (
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
            | NSWindowCollectionBehaviorIgnoresCycle
        )

        def make_window(width, height, view):
            window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                ((0, 0), (width, height)), NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False
            )
            window.setOpaque_(False)
            window.setBackgroundColor_(NSColor.clearColor())
            window.setIgnoresMouseEvents_(True)  # 下のウィンドウを操作できるようにする
            window.setLevel_(NSScreenSaverWindowLevel)
            window.setCollectionBehavior_(behavior)
            window.setHasShadow_(False)
            window.setContentView_(view)
            return window

        views = _ensure_view_classes()
        # 下へずらしたぶんも収まる大きさにする。
        self._cursor_size = max(280, int(4.6 * state.cursor_size))
        cursor_view = views["cursor"].alloc().initWithFrame_(((0, 0), (self._cursor_size, self._cursor_size)))
        cursor_view.hud_state = state
        self._cursor_window = make_window(self._cursor_size, self._cursor_size, cursor_view)
        self._cursor_view = cursor_view

        self._ring_size = 168
        ring_view = views["ring"].alloc().initWithFrame_(((0, 0), (self._ring_size, self._ring_size)))
        ring_view.hud_state = state
        self._ring_window = make_window(self._ring_size, self._ring_size, ring_view)
        self._ring_view = ring_view
        self._place_ring()

        self._pill_size = (232, 38)
        pill_view = views["pill"].alloc().initWithFrame_(((0, 0), self._pill_size))
        pill_view.hud_state = state
        self._pill_window = make_window(self._pill_size[0], self._pill_size[1], pill_view)
        self._pill_view = pill_view
        self._place_pill()

        self._cursor_visible = False
        self._ring_visible = False
        self._pill_visible = False
        self._last_cursor_seq = -1
        self._last_pill_key = None
        from .lens import LensWindow

        self._lens = LensWindow(self._origin_height)

    # ---- 位置合わせ ---------------------------------------------------

    def _to_cocoa(self, x: float, y: float) -> tuple[float, float]:
        """Quartz の画面座標を Cocoa の座標へ直す。"""
        return x, self._origin_height - y

    def _place_pill(self) -> None:
        sx, sy, sw, _sh = self.screen_rect
        width, height = self._pill_size
        # 対象ディスプレイの上部中央、メニューバーの少し下に置く。
        left = sx + (sw - width) / 2
        top = sy + 46
        cocoa_x, cocoa_y = self._to_cocoa(left, top + height)
        self._pill_window.setFrameOrigin_((cocoa_x, cocoa_y))

    def _place_ring(self) -> None:
        sx, sy, sw, sh = self.screen_rect
        size = self._ring_size
        left = sx + (sw - size) / 2
        top = sy + (sh - size) / 2
        cocoa_x, cocoa_y = self._to_cocoa(left, top + size)
        self._ring_window.setFrameOrigin_((cocoa_x, cocoa_y))

    def _place_cursor(self, x: float, y: float) -> None:
        half = self._cursor_size / 2
        cocoa_x, cocoa_y = self._to_cocoa(x - half, y + half)
        self._cursor_window.setFrameOrigin_((cocoa_x, cocoa_y))

    # ---- 実行 ---------------------------------------------------------

    def run(self, worker) -> int:
        """worker を別スレッドで動かし、メインスレッドで描画を回す。"""
        from AppKit import NSTimer

        result: dict = {"code": 0}

        def target():
            try:
                result["code"] = worker() or 0
            except BaseException as exc:  # 撮影側の例外は呼び出し元へ返す
                result["error"] = exc
                result["code"] = 1

        thread = threading.Thread(target=target, name="handpointer-capture", daemon=True)
        thread.start()

        ticker = _ensure_view_classes()["ticker"].alloc().init()
        ticker.hud = self
        ticker.worker_thread = thread
        # 60 Hz。Python の処理がここで動くため、Ctrl+C もこの間隔で拾える。
        self._timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            # 元の handpointer と同じ 60 Hz。カーソルは別のスレッドが 120 Hz で出す。表示まで 120 Hz にすると
            # Python の処理が混み合い、カメラの映像の処理が後回しになって手の動きから遅れた。
            1.0 / 60.0, ticker, b"tick:", None, True
        )
        self._app.run()

        thread.join(timeout=3.0)
        error = result.get("error")
        if error is not None:
            raise error
        return int(result.get("code", 0))

    def refresh(self) -> None:
        """1 tick 分の更新。ウィンドウの移動と、変化したときだけの再描画。"""
        frame = self.state.read()
        cursor = frame.cursor
        if self.state.cursor_source is not None:
            shown = self.state.cursor_source()
            if shown is not None:
                cursor = (float(shown[0]), float(shown[1]))

        screen_rect = self.state.screen_rect
        if screen_rect is not None and tuple(screen_rect) != tuple(self.screen_rect):
            # 操作するディスプレイが変わった。円と状態の帯をそちらへ移し、手の絵は寄せずに置き直す。
            self.screen_rect = tuple(screen_rect)
            self._place_ring()
            self._place_pill()
            self._glyph_pos = None
        place = self._glyph_place(cursor)
        show_cursor = frame.running and frame.glyph is not None and place is not None
        if show_cursor:
            self._place_cursor(*place)
            if not self._cursor_visible or not on_screen(self._cursor_window):
                self._cursor_window.orderFrontRegardless()
                self._cursor_visible = True
            if frame.seq != self._last_cursor_seq:
                self._last_cursor_seq = frame.seq
                self._cursor_view.setNeedsDisplay_(True)
        elif self._cursor_visible:
            self._cursor_window.orderOut_(None)
            self._cursor_visible = False

        show_ring = frame.running and frame.ring > 0
        if show_ring:
            if not self._ring_visible or not on_screen(self._ring_window):
                self._ring_window.orderFrontRegardless()
                self._ring_visible = True
            # 独楽を回すため、値が変わらなくても毎回描き直す。
            self._ring_view.setNeedsDisplay_(True)
        elif self._ring_visible:
            self._ring_window.orderOut_(None)
            self._ring_visible = False

        show_pill = frame.running and frame.show_pill
        if show_pill:
            if not self._pill_visible or not on_screen(self._pill_window):
                self._pill_window.orderFrontRegardless()
                self._pill_visible = True
            key = (frame.kind, frame.label, frame.hint, frame.flash, frame.dry_run)
            if key != self._last_pill_key:
                self._last_pill_key = key
                self._pill_view.setNeedsDisplay_(True)
        elif self._pill_visible:
            self._pill_window.orderOut_(None)
            self._pill_visible = False

        zoom = self.state.zoom if frame.running else None
        self._lens.refresh(zoom, cursor, pressed=frame.highlight == "click")

    def _glyph_place(self, cursor):
        """手の絵を置く位置。カーソルを止めている間は手の位置へ、それ以外はカーソルの位置へ。

        行き先が切り替わる所（スクロールの始めと終わり）で飛ばないよう、表示の周期で寄せる。
        カーソルに付いている間は寄せずにそのまま置く（遅れるとカーソルと絵がずれて見える）。
        """
        from .motion import smooth_damp

        now = time.monotonic()
        glyph_at = self.state.glyph_at
        target = cursor if glyph_at is None else (float(glyph_at[0]), float(glyph_at[1]))
        if target is None:
            self._glyph_pos = None
            return None
        target = np.asarray(target, dtype=np.float64)
        if glyph_at is not None:
            self._glyph_glide_until = now + 0.4
        last = getattr(self, "_glyph_last", now)
        self._glyph_last = now
        pos = getattr(self, "_glyph_pos", None)
        if pos is None or now >= getattr(self, "_glyph_glide_until", 0.0):
            self._glyph_pos, self._glyph_vel = target, np.zeros(2)
        else:
            self._glyph_pos, self._glyph_vel = smooth_damp(
                pos, target, getattr(self, "_glyph_vel", np.zeros(2)), 0.05, min(max(now - last, 1e-3), 0.1)
            )
        return float(self._glyph_pos[0]), float(self._glyph_pos[1])

    def stop(self) -> None:
        """実行ループを抜ける。"""
        from AppKit import NSApp, NSEvent, NSEventTypeApplicationDefined

        try:
            self._timer.invalidate()
        except Exception:
            pass
        self._cursor_window.orderOut_(None)
        self._ring_window.orderOut_(None)
        self._pill_window.orderOut_(None)
        self._lens.close()
        NSApp().stop_(None)
        # stop_ は次のイベントを処理して初めて効くので、空のイベントを送る。
        event = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            NSEventTypeApplicationDefined, (0, 0), 0, 0, 0, None, 0, 0, 0
        )
        NSApp().postEvent_atStart_(event, True)


def on_screen(window) -> bool:
    """ウィンドウがいまの画面に実際に出ているか。

    Mission Control やデスクトップの切り替えのあと、macOS が透過のウィンドウを勝手に隠すことがある。
    こちらは出したつもりのままなので、毎回確かめて、隠れていたら前に出し直す。
    出し直さないと、カーソルは動くのに手の形だけが出なくなる。
    """
    try:
        return bool(window.isVisible() and window.isOnActiveSpace())
    except Exception:
        return True


_last_error: dict = {"text": "", "at": 0.0}


def report_error() -> None:
    import traceback

    text = traceback.format_exc()
    now = time.monotonic()
    if text != _last_error["text"] or now - _last_error["at"] > 10.0:
        _last_error.update(text=text, at=now)
        print("画面表示の更新でエラー（手の形が出なくなる原因）:\n" + text, file=sys.stderr, flush=True)


_VIEW_CLASSES: dict = {}


def _ensure_view_classes() -> dict:
    """Cocoa のビュークラスを一度だけ定義する。

    Objective-C のクラスは実行時に登録されるので、同じ名前を二度定義できない。
    module 読み込み時に AppKit を import しないよう、ここで遅延して作る。
    """
    if _VIEW_CLASSES:
        return _VIEW_CLASSES

    from AppKit import (
        NSBezierPath,
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSAttributedString,
        NSGraphicsContext,
        NSView,
    )
    from Foundation import NSObject
    from Quartz import (
        CGContextBeginTransparencyLayer,
        CGContextEndTransparencyLayer,
        CGContextRestoreGState,
        CGContextSaveGState,
        CGContextSetAlpha,
        CGContextTranslateCTM,
    )

    import AppKit as _ak

    CAP_ROUND = getattr(_ak, "NSLineCapStyleRound", getattr(_ak, "NSRoundLineCapStyle", 1))
    JOIN_ROUND = getattr(_ak, "NSLineJoinStyleRound", getattr(_ak, "NSRoundLineJoinStyle", 1))

    # 状態ごとの色。背景が明るくても暗くても見えるよう、暗い縁取りの上に描く。
    COLORS = {
        "click": (1.00, 0.44, 0.40),
        "scroll": (0.42, 0.72, 1.00),
        "active": (0.46, 0.94, 0.58),
        "arming": (0.99, 0.75, 0.28),
        "paused": (0.72, 0.72, 0.74),
        "lost": (0.99, 0.60, 0.30),
        "idle": (0.70, 0.72, 0.76),
        "seen": (0.62, 0.80, 1.00),
        "voice": (0.78, 0.58, 1.00),
    }

    def rgba(rgb, alpha):
        return NSColor.colorWithCalibratedRed_green_blue_alpha_(rgb[0], rgb[1], rgb[2], alpha)

    def _attributed(value, size, rgb, alpha, bold):
        font = NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size)
        attributes = {NSFontAttributeName: font, NSForegroundColorAttributeName: rgba(rgb, alpha)}
        return NSAttributedString.alloc().initWithString_attributes_(value, attributes)

    def text(value, x, y, size, rgb, alpha=1.0, bold=False):
        _attributed(value, size, rgb, alpha, bold).drawAtPoint_((x, y))

    def centered(value, cx, cy, size, rgb, alpha=1.0, bold=False):
        """(cx, cy) を中心に文字を置く。反転していないビューで使う。"""
        string = _attributed(value, size, rgb, alpha, bold)
        extent = string.size()
        string.drawAtPoint_((cx - extent.width / 2, cy - extent.height / 2))

    def limbs(points, size, grow=0.0, palm_fill=True):
        """手のひらと骨をまとめた塗り用の図形を返す。

        重なった塗りが濃くならないよう、呼ぶ側で透明レイヤに描く。
        palm_fill を落とすと手のひらの面を塗らない。面は輪郭どおりの多角形
        なので、内側を明るくする重ね描きに使うと角が見えてしまう。
        """
        palm = NSBezierPath.bezierPath()
        palm.setLineWidth_(max(JOINT_RADIUS[H.WRIST] * size + grow, 0.1))
        palm.setLineCapStyle_(CAP_ROUND)
        palm.setLineJoinStyle_(JOIN_ROUND)
        palm.moveToPoint_(points[PALM_OUTLINE[0]])
        for index in PALM_OUTLINE[1:]:
            palm.lineToPoint_(points[index])
        palm.closePath()
        shapes = [(palm, palm_fill)]
        for a, b, width in bone_widths(size):
            bone = NSBezierPath.bezierPath()
            bone.setLineWidth_(max(width + grow, 0.1))
            bone.setLineCapStyle_(CAP_ROUND)
            bone.moveToPoint_(points[a])
            bone.lineToPoint_(points[b])
            shapes.append((bone, False))
        return shapes

    def paint(points, size, rgb, alpha, grow=0.0, palm_fill=True):
        rgba(rgb, alpha).set()
        for path, filled in limbs(points, size, grow, palm_fill):
            path.stroke()
            if filled:
                path.fill()

    class _CursorView(NSView):
        """カーソル位置に手の形を描く。"""

        def isOpaque(self):
            return False

        def isFlipped(self):
            # 画面と同じく y を下向きにして、landmark の座標をそのまま使う。
            return True

        def drawRect_(self, rect):
            frame = self.hud_state.read()
            if frame.glyph is None or not frame.running:
                return
            bounds = self.bounds().size
            cx, cy = bounds.width / 2, bounds.height / 2
            points = [(cx + float(p[0]), cy + float(p[1])) for p in frame.glyph]
            size = float(getattr(frame, "glyph_size", 0.0)) or 64.0
            color = COLORS.get(frame.highlight or frame.kind, COLORS["active"])
            # 確認のみのときは薄く描き、実際には操作していないことを見て分かるようにする。
            strength = 0.45 if frame.dry_run else 1.0

            context = NSGraphicsContext.currentContext().CGContext()
            CGContextSaveGState(context)
            CGContextSetAlpha(context, strength)
            # 重ねた図形の集まりを 1 つの形として合成する。透明レイヤに入れないと
            # 重なった部分だけ色が濃くなり、骨の継ぎ目が出てしまう。
            CGContextBeginTransparencyLayer(context, None)

            # 落ち影。背景が明るくても輪郭が沈まないようにする。
            CGContextSaveGState(context)
            CGContextTranslateCTM(context, 0.0, size * 0.05)
            paint(points, size, (0.0, 0.0, 0.0), 0.28, grow=size * 0.09)
            CGContextRestoreGState(context)
            # 状態の色は縁にだけ出す。先に太く塗り、その上に肌の色を重ねると
            # はみ出した分が縁として残る。手そのものを色で塗ると肌に見えない。
            paint(points, size, color, 0.92, grow=size * 0.062)
            paint(points, size, SKIN_SHADE, 0.90, grow=size * 0.024)
            paint(points, size, SKIN, 1.0)
            # 上から当たる光。手のひらの面は塗らずに骨だけ明るくする。
            CGContextSaveGState(context)
            CGContextTranslateCTM(context, -size * 0.020, -size * 0.032)
            paint(points, size, SKIN_LIGHT, 0.40, grow=-size * 0.042, palm_fill=False)
            CGContextRestoreGState(context)

            # 爪。指先の向きに合わせて少し小さめに置く。
            for finger, chain in FINGER_CHAINS.items():
                tip, dip = np.array(points[chain[-1]]), np.array(points[chain[-2]])
                span = tip - dip
                length = float(np.linalg.norm(span))
                if length < 1e-6:
                    continue
                radius = JOINT_RADIUS[chain[-1]] * size
                centre = tip - span / length * radius * 0.45
                rgba(NAIL, 0.75).set()
                NSBezierPath.bezierPathWithOvalInRect_(
                    ((centre[0] - radius * 0.52, centre[1] - radius * 0.52),
                     (radius * 1.04, radius * 1.04))
                ).fill()

            # 関節のしわ。線の集まりに見えないようにする。根元の関節は
            # 手のひらに隠れるので入れない。
            for chain in FINGER_CHAINS.values():
                for a, b in zip(chain[1:], chain[2:]):
                    mid = (np.array(points[a]) + np.array(points[b])) / 2.0
                    radius = (JOINT_RADIUS[a] + JOINT_RADIUS[b]) / 2.0 * size
                    crease = NSBezierPath.bezierPathWithOvalInRect_(
                        ((mid[0] - radius * 0.62, mid[1] - radius * 0.62),
                         (radius * 1.24, radius * 1.24))
                    )
                    crease.setLineWidth_(max(1.0, size * 0.018))
                    rgba(SKIN_SHADE, 0.11).set()
                    crease.stroke()

            CGContextEndTransparencyLayer(context)
            CGContextRestoreGState(context)

            # 実際にクリックが当たる位置。指先がここに来るように手を描いている。
            # 明暗どちらの背景でも見えるよう、暗い輪の上に明るい輪を重ねる。
            for width, rgb, alpha in ((4.0, (0.0, 0.0, 0.0), 0.45), (1.8, (1.0, 1.0, 1.0), 0.95)):
                ring = NSBezierPath.bezierPathWithOvalInRect_(((cx - 9, cy - 9), (18, 18)))
                ring.setLineWidth_(width)
                rgba(rgb, alpha).set()
                ring.stroke()
            rgba((0.0, 0.0, 0.0), 0.5).set()
            NSBezierPath.bezierPathWithOvalInRect_(((cx - 3.5, cy - 3.5), (7, 7))).fill()
            rgba(color, 1.0).set()
            NSBezierPath.bezierPathWithOvalInRect_(((cx - 2.5, cy - 2.5), (5, 5))).fill()

    class _PillView(NSView):
        """画面上部の状態表示。"""

        def isOpaque(self):
            return False

        def isFlipped(self):
            return True

        def drawRect_(self, rect):
            frame = self.hud_state.read()
            if not frame.running:
                return
            bounds = self.bounds().size
            width, height = bounds.width, bounds.height
            color = COLORS.get(frame.kind, COLORS["idle"])
            dim = frame.kind == "idle" and not frame.flash

            background = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                ((0, 0), (width, height)), 12, 12
            )
            rgba((0.04, 0.05, 0.07), 0.55 if dim else 0.78).set()
            background.fill()
            background.setLineWidth_(1.0)
            rgba(color, 0.30 if dim else 0.55).set()
            background.stroke()

            rgba(color, 0.65 if dim else 1.0).set()
            NSBezierPath.bezierPathWithOvalInRect_(((13, 16), (8, 8))).fill()

            title = frame.flash or frame.label
            has_hint = bool(frame.hint) and (frame.dry_run or frame.kind in ("idle", "seen"))
            text(title, 28, 5 if has_hint else 11, 13, (1.0, 1.0, 1.0), 0.8 if dim else 1.0, bold=True)
            if has_hint:
                text(frame.hint, 28, 21, 9.5, (0.80, 0.82, 0.86), 0.7 if dim else 0.95)

            if frame.dry_run:
                # 実際には操作していないことを、常に見える形で出しておく。
                label = "確認のみ"
                tag = _attributed(label, 9, (1.0, 1.0, 1.0), 0.95, True)
                extent = tag.size()
                pad = 5.0
                box_w, box_h = extent.width + pad * 2, extent.height + 3
                box_x, box_y = width - box_w - 9, (height - box_h) / 2
                badge = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    ((box_x, box_y), (box_w, box_h)), 5, 5
                )
                rgba(COLORS["arming"], 0.85).set()
                badge.fill()
                tag.drawAtPoint_((box_x + pad, box_y + 1))

    class _RingView(NSView):
        """保持の進捗を円で示す。読み込み中と分かるよう独楽も回す。"""

        def isOpaque(self):
            return False

        def drawRect_(self, rect):
            frame = self.hud_state.read()
            if not frame.running or frame.ring <= 0:
                return
            bounds = self.bounds().size
            cx, cy = bounds.width / 2, bounds.height / 2
            radius = 44.0
            stroke = 9.0
            color = {
                "stop": COLORS["lost"],
                "done": COLORS["active"],
                "voice": COLORS["voice"],
            }.get(frame.ring_kind, COLORS["arming"])

            # 背景の丸。どんな壁紙の上でも輪が見えるようにする。
            rgba((0.04, 0.05, 0.07), 0.62).set()
            NSBezierPath.bezierPathWithOvalInRect_(
                ((cx - radius - 14, cy - radius - 14), ((radius + 14) * 2, (radius + 14) * 2))
            ).fill()

            def arc(start_deg, end_deg, width, rgb, alpha, r=radius):
                path = NSBezierPath.bezierPath()
                path.setLineWidth_(width)
                path.setLineCapStyle_(CAP_ROUND)
                path.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_clockwise_(
                    (cx, cy), r, start_deg, end_deg, True
                )
                rgba(rgb, alpha).set()
                path.stroke()

            # 下地の輪
            track = NSBezierPath.bezierPathWithOvalInRect_(
                ((cx - radius, cy - radius), (radius * 2, radius * 2))
            )
            track.setLineWidth_(stroke)
            rgba((1.0, 1.0, 1.0), 0.16).set()
            track.stroke()

            # 進捗。12 時から時計回りに伸びる。
            filled = max(0.0, min(frame.ring, 1.0))
            if filled > 0.004:
                arc(90.0, 90.0 - filled * 360.0, stroke, color, 0.98)

            # 読み込み中を示す独楽。進捗とは別に一定の速さで回す。
            if frame.ring_kind != "done":
                spin = (time.monotonic() * 200.0) % 360.0
                arc(90.0 - spin, 90.0 - spin - 46.0, 3.0, (1.0, 1.0, 1.0), 0.55, r=radius + 12.0)

            percent = "✓" if frame.ring_kind == "done" else f"{int(filled * 100)}%"
            centered(percent, cx, cy + 2, 24, (1.0, 1.0, 1.0), 1.0, bold=True)
            if frame.ring_label:
                centered(frame.ring_label, cx, cy - 24, 12, color, 0.95)

    class _Ticker(NSObject):
        """一定間隔で位置合わせと再描画を促す。"""

        def tick_(self, timer):
            try:
                self.hud.refresh()
            except Exception:
                # 元の handpointer は黙って捨てていた。表示だけが出なくなったときに原因が分からないので、
                # 同じエラーは 10 秒に 1 回だけ端末に出す。
                report_error()
            if not self.worker_thread.is_alive():
                self.hud.stop()

    _VIEW_CLASSES.update(
        {"cursor": _CursorView, "pill": _PillView, "ring": _RingView, "ticker": _Ticker}
    )
    return _VIEW_CLASSES


def _primary_height(NSScreen) -> float:
    """Cocoa の原点になっているディスプレイの高さ。"""
    for screen in NSScreen.screens():
        frame = screen.frame()
        if abs(frame.origin.x) < 0.5 and abs(frame.origin.y) < 0.5:
            return float(frame.size.height)
    return float(NSScreen.screens()[0].frame().size.height)
