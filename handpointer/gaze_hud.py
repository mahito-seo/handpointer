"""目線だけで操作するとき（--mode gaze）の画面表示（HUD）。元の handpointer の hud.py と同じ作りにしている。

既定の操作では元の handpointer の表示をそのまま使う（hand_hud.py）。

カメラ映像は出さず、状態だけを画面の上に示す。

  上部の帯     停止中・顔を見失ったとき・開始/停止の直後などに状態を出す
  中央の円     両目を閉じている間、停止・開始までの進み具合を出す
  カーソルの輪 カーソルの位置に重ねる。追従中は緑、固定中は青で十字が付く。
               ウィンク中は外周に進み具合が伸びる。指を閉じ始めると黄、
               つまんでいる間は赤（右クリックは紫）で、中心に点が付く

macOS では透過・クリック透過・最前面のウィンドウを使う。Cocoa の UI は
メインスレッドからしか触れないため、撮影と検出は別スレッドで動かし、
このモジュールがメインスレッドで実行ループを持つ。

実行ループの周期（120 Hz）でカーソルの出力も回す。表示とカーソルを同じ
周期・同じ位置で動かすので、輪とカーソルがずれない。
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

from .pointer import LOCK
from .runtime import StepResult

# 開始・停止を知らせる文字を出しておく時間。
FLASH_SEC = 1.6
# 両目をこれだけ閉じたら、中央の円を出し始める。普通の瞬きでは出さない。
RING_FROM = 0.2


@dataclass
class HudFrame:
    """描画側が読み取る 1 枚分の状態。"""

    seq: int = 0
    kind: str = "follow"  # follow / lock / stopped / lost
    label: str = ""
    hint: str = ""
    flash: str = ""
    ring: float = 0.0
    ring_label: str = ""
    ring_kind: str = ""  # start / stop / done
    wink_eye: str = ""
    wink_progress: float = 0.0
    pinch_button: str = ""  # つまんでいるボタン（"left" / "right"）
    dry_run: bool = False
    show_pill: bool = True
    show_cursor: bool = True
    running: bool = True


LABELS = {
    "follow": ("視線で操作中", "つまむ=クリック / 両目を 5 秒閉じる=停止"),
    "lock": ("固定中", "つまんだまま動かす=微調整 / 別の場所を見ると解除"),
    "closing": ("つまみ始め", "このまま閉じるとカーソルを止めて押せる"),
    "pinch": ("つまんでいる", "手を動かすと細かく動く / 離すとクリック"),
    "stopped": ("停止中", "両目を 5 秒閉じると開始"),
    "lost": ("顔が見つからない", "カメラに顔を向ける"),
}


class HudState:
    """撮影スレッドが書き、描画スレッドが読む状態。"""

    def __init__(self, dry_run: bool = False, debug: bool = False, warning: str = "", status_bar: bool = True) -> None:
        self.dry_run = dry_run
        self.debug = debug
        self.warning = warning
        self.status_bar = status_bar
        self._lock = threading.Lock()
        self._frame = HudFrame()
        self._seq = 0
        self._flash = ""
        self._flash_until = 0.0

    def read(self) -> HudFrame:
        with self._lock:
            return self._frame

    def stop(self) -> None:
        with self._lock:
            self._frame = HudFrame(seq=self._seq + 1, running=False, show_pill=False, show_cursor=False)

    def update(self, result: StepResult, now: float | None = None, metrics: str = "") -> HudFrame:
        now = time.monotonic() if now is None else now
        pinch = result.pinch
        pinch_button = ""
        if result.paused:
            kind = "stopped"
        elif pinch is not None and pinch.pressed:
            kind, pinch_button = "pinch", pinch.pressed
        elif pinch is not None and pinch.closing:
            kind = "closing"
        elif result.lost:
            kind = "lost"
        else:
            kind = "lock" if result.mode == LOCK else "follow"
        label, hint = LABELS[kind]
        if self.debug and metrics:
            hint = metrics
        if self.dry_run:
            hint = "確認のみ・マウスは操作しない（--dry-run）"
        if self.warning:
            hint = self.warning

        if result.toggled:
            self._flash = "停止した" if result.paused else "開始した"
            self._flash_until = now + FLASH_SEC
        if now >= self._flash_until:
            self._flash = ""

        wink = result.wink
        ring, ring_label, ring_kind = 0.0, "", ""
        if wink is not None and wink.both_progress >= RING_FROM:
            ring = wink.both_progress
            ring_label, ring_kind = ("開始", "start") if result.paused else ("停止", "stop")
        elif self._flash:
            ring, ring_label, ring_kind = 1.0, self._flash, "done"

        wink_eye, wink_progress = "", 0.0
        if wink is not None and wink.candidate in ("left", "right") and not result.paused:
            wink_eye, wink_progress = wink.candidate, wink.progress
        if result.click:
            wink_eye, wink_progress = ("right" if result.click[0] == "right" else "left"), 1.0

        # 元の handpointer と同じく、待機中は帯を出さない（出し続けると目障り）。ピースの認識中と、
        # 手を切り離している・拡大中など、いつもと動きが違う間だけ出す。
        show_pill = self.status_bar and (
            bool(self.warning)
            or self.debug
            or self.dry_run
            or kind in ("stopped", "lost")
            or bool(self._flash)
        )
        self._seq += 1
        frame = HudFrame(
            seq=self._seq,
            kind=kind,
            label=label,
            hint=hint,
            flash=self._flash,
            ring=ring,
            ring_label=ring_label,
            ring_kind=ring_kind,
            wink_eye=wink_eye,
            wink_progress=wink_progress,
            pinch_button=pinch_button,
            dry_run=self.dry_run,
            show_pill=show_pill,
            show_cursor=kind != "stopped",
        )
        with self._lock:
            self._frame = frame
        return frame


def is_available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import AppKit  # noqa: F401
    except Exception:
        return False
    return True


def create(state: HudState, screen_rect: tuple[int, int, int, int]):
    """HUD を作る。使えない環境では None を返す。"""
    if not is_available():
        return None
    try:
        return MacHud(state, screen_rect)
    except Exception as exc:
        print(f"画面表示を初期化できなかった: {exc}", file=sys.stderr)
        return None


def play_sound(name: str) -> None:
    """macOS の通知音を鳴らす。目を閉じたままでも開始・停止が分かるようにする。"""
    if sys.platform != "darwin":
        return
    import subprocess

    try:
        subprocess.Popen(
            ["afplay", f"/System/Library/Sounds/{name}.aiff"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


class MacHud:
    """透過ウィンドウ 4 枚による表示。"""

    CURSOR_SIZE = 72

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
        size = self.CURSOR_SIZE
        self._cursor_view = views["cursor"].alloc().initWithFrame_(((0, 0), (size, size)))
        self._cursor_view.hud_state = state
        self._cursor_window = make_window(size, size, self._cursor_view)

        self._ring_size = 168
        self._ring_view = views["ring"].alloc().initWithFrame_(((0, 0), (self._ring_size, self._ring_size)))
        self._ring_view.hud_state = state
        self._ring_window = make_window(self._ring_size, self._ring_size, self._ring_view)
        self._place_ring()


        self._pill_size = (340, 38)
        self._pill_view = views["pill"].alloc().initWithFrame_(((0, 0), self._pill_size))
        self._pill_view.hud_state = state
        self._pill_window = make_window(self._pill_size[0], self._pill_size[1], self._pill_view)
        self._place_pill()

        self._cursor_visible = False
        self._ring_visible = False
        self._pill_visible = False
        self._last_cursor_key = None
        self._last_pill_key = None

    def _to_cocoa(self, x: float, y: float) -> tuple[float, float]:
        """Quartz の画面座標（左上が原点）を Cocoa の座標（左下が原点）へ直す。"""
        return x, self._origin_height - y

    def _place_pill(self) -> None:
        sx, sy, sw, _sh = self.screen_rect
        width, height = self._pill_size
        self._pill_window.setFrameOrigin_(self._to_cocoa(sx + (sw - width) / 2, sy + 46 + height))

    def _place_ring(self) -> None:
        sx, sy, sw, sh = self.screen_rect
        size = self._ring_size
        self._ring_window.setFrameOrigin_(self._to_cocoa(sx + (sw - size) / 2, sy + (sh - size) / 2 + size))

    def _place_cursor(self, x: float, y: float) -> None:
        half = self.CURSOR_SIZE / 2
        self._cursor_window.setFrameOrigin_(self._to_cocoa(x - half, y + half))

    def run(self, worker, on_tick, rate: float = 120.0) -> int:
        """worker を別スレッドで動かし、メインスレッドで on_tick と描画を回す。

        on_tick はカーソルの位置（なければ None）を返す。
        """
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
        ticker.on_tick = on_tick
        ticker.worker_thread = thread
        self._timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            1.0 / rate, ticker, b"tick:", None, True
        )
        self._app.run()

        thread.join(timeout=3.0)
        error = result.get("error")
        if error is not None:
            raise error
        return int(result.get("code", 0))

    def refresh(self, cursor) -> None:
        frame = self.state.read()

        show_cursor = frame.running and frame.show_cursor and cursor is not None
        if show_cursor:
            self._place_cursor(float(cursor[0]), float(cursor[1]))
            if not self._cursor_visible:
                self._cursor_window.orderFrontRegardless()
                self._cursor_visible = True
            key = (frame.kind, frame.pinch_button, frame.wink_eye, round(frame.wink_progress, 2), frame.dry_run)
            if key != self._last_cursor_key:
                self._last_cursor_key = key
                self._cursor_view.setNeedsDisplay_(True)
        elif self._cursor_visible:
            self._cursor_window.orderOut_(None)
            self._cursor_visible = False

        if frame.running and frame.ring > 0:
            if not self._ring_visible:
                self._ring_window.orderFrontRegardless()
                self._ring_visible = True
            self._ring_view.setNeedsDisplay_(True)  # 独楽を回すため毎回描き直す
        elif self._ring_visible:
            self._ring_window.orderOut_(None)
            self._ring_visible = False

        if frame.running and frame.show_pill:
            if not self._pill_visible:
                self._pill_window.orderFrontRegardless()
                self._pill_visible = True
            key = (frame.kind, frame.label, frame.hint, frame.flash, frame.dry_run)
            if key != self._last_pill_key:
                self._last_pill_key = key
                self._pill_view.setNeedsDisplay_(True)
        elif self._pill_visible:
            self._pill_window.orderOut_(None)
            self._pill_visible = False

    def stop(self) -> None:
        from AppKit import NSApp, NSEvent, NSEventTypeApplicationDefined

        try:
            self._timer.invalidate()
        except Exception:
            pass
        self._cursor_window.orderOut_(None)
        self._ring_window.orderOut_(None)
        self._pill_window.orderOut_(None)
        NSApp().stop_(None)
        # stop_ は次のイベントを処理して初めて効くので、空のイベントを送る。
        event = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            NSEventTypeApplicationDefined, (0, 0), 0, 0, 0, None, 0, 0, 0
        )
        NSApp().postEvent_atStart_(event, True)


_VIEW_CLASSES: dict = {}


def _ensure_view_classes() -> dict:
    """Cocoa のビュークラスを一度だけ定義する（同じ名前を二度登録できないため）。"""
    if _VIEW_CLASSES:
        return _VIEW_CLASSES

    from AppKit import (
        NSAttributedString,
        NSBezierPath,
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSView,
    )
    from Foundation import NSObject

    import AppKit as _ak

    CAP_ROUND = getattr(_ak, "NSLineCapStyleRound", getattr(_ak, "NSRoundLineCapStyle", 1))

    # 元の handpointer と同じ色づかい。
    COLORS = {
        "follow": (0.46, 0.94, 0.58),
        "lock": (0.42, 0.72, 1.00),
        "left": (1.00, 0.44, 0.40),
        "right": (0.78, 0.58, 1.00),
        "stopped": (0.72, 0.72, 0.74),
        "lost": (0.99, 0.60, 0.30),
        "closing": (0.99, 0.85, 0.30),
        "start": (0.99, 0.75, 0.28),
        "dry": (0.99, 0.75, 0.28),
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
        string = _attributed(value, size, rgb, alpha, bold)
        extent = string.size()
        string.drawAtPoint_((cx - extent.width / 2, cy - extent.height / 2))

    def circle(cx, cy, r, width, rgb, alpha):
        path = NSBezierPath.bezierPathWithOvalInRect_(((cx - r, cy - r), (r * 2, r * 2)))
        path.setLineWidth_(width)
        rgba(rgb, alpha).set()
        path.stroke()

    def arc(cx, cy, r, start_deg, end_deg, width, rgb, alpha):
        path = NSBezierPath.bezierPath()
        path.setLineWidth_(width)
        path.setLineCapStyle_(CAP_ROUND)
        path.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_clockwise_((cx, cy), r, start_deg, end_deg, True)
        rgba(rgb, alpha).set()
        path.stroke()

    def line(x0, y0, x1, y1, width, rgb, alpha):
        path = NSBezierPath.bezierPath()
        path.setLineWidth_(width)
        path.setLineCapStyle_(CAP_ROUND)
        path.moveToPoint_((x0, y0))
        path.lineToPoint_((x1, y1))
        rgba(rgb, alpha).set()
        path.stroke()

    class _CursorView(NSView):
        """カーソルの位置に重ねる輪。"""

        def isOpaque(self):
            return False

        def drawRect_(self, rect):
            frame = self.hud_state.read()
            if not frame.running or not frame.show_cursor:
                return
            bounds = self.bounds().size
            cx, cy = bounds.width / 2, bounds.height / 2
            if frame.kind == "pinch":
                color = COLORS[frame.pinch_button or "left"]
            else:
                color = COLORS.get(frame.kind, COLORS["follow"])
            strength = 0.5 if frame.dry_run else 1.0
            locked = frame.kind in ("lock", "closing", "pinch")
            radius = 10.0 if locked else 14.0

            # 明暗どちらの背景でも見えるよう、暗い輪の上に色の輪を重ねる。
            circle(cx, cy, radius, 5.0, (0.0, 0.0, 0.0), 0.40 * strength)
            circle(cx, cy, radius, 2.4, color, 0.95 * strength)
            if locked:
                # 固定中は十字を出し、細かく狙える状態だと分かるようにする。
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x0, y0 = cx + dx * (radius + 3), cy + dy * (radius + 3)
                    x1, y1 = cx + dx * (radius + 9), cy + dy * (radius + 9)
                    line(x0, y0, x1, y1, 4.0, (0.0, 0.0, 0.0), 0.40 * strength)
                    line(x0, y0, x1, y1, 2.0, color, 0.95 * strength)
            if frame.kind == "pinch":
                # つまんでいる間は中心に点を出す。離した位置がクリックされる。
                rgba((0.0, 0.0, 0.0), 0.5 * strength).set()
                NSBezierPath.bezierPathWithOvalInRect_(((cx - 4, cy - 4), (8, 8))).fill()
                rgba(color, strength).set()
                NSBezierPath.bezierPathWithOvalInRect_(((cx - 3, cy - 3), (6, 6))).fill()

            # ウィンクの進み具合。12 時から時計回りに伸びる。
            if frame.wink_eye and frame.wink_progress > 0:
                wink_color = COLORS[frame.wink_eye]
                outer = radius + 7.0
                arc(cx, cy, outer, 90.0, 90.0 - 360.0 * min(frame.wink_progress, 1.0), 5.0, (0.0, 0.0, 0.0), 0.35 * strength)
                arc(cx, cy, outer, 90.0, 90.0 - 360.0 * min(frame.wink_progress, 1.0), 3.0, wink_color, strength)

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
            color = COLORS.get(frame.kind, COLORS["stopped"])

            background = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((0, 0), (width, height)), 12, 12)
            rgba((0.04, 0.05, 0.07), 0.78).set()
            background.fill()
            background.setLineWidth_(1.0)
            rgba(color, 0.55).set()
            background.stroke()

            rgba(color, 1.0).set()
            NSBezierPath.bezierPathWithOvalInRect_(((13, 15), (8, 8))).fill()

            title = frame.flash or frame.label
            has_hint = bool(frame.hint) and not frame.flash
            text(title, 28, 5 if has_hint else 11, 13, (1.0, 1.0, 1.0), 1.0, bold=True)
            if has_hint:
                text(frame.hint, 28, 21, 9.5, (0.80, 0.82, 0.86), 0.95)

            if frame.dry_run:
                tag = _attributed("確認のみ", 9, (1.0, 1.0, 1.0), 0.95, True)
                extent = tag.size()
                pad = 5.0
                box_w, box_h = extent.width + pad * 2, extent.height + 3
                box_x, box_y = width - box_w - 9, (height - box_h) / 2
                badge = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((box_x, box_y), (box_w, box_h)), 5, 5)
                rgba(COLORS["dry"], 0.85).set()
                badge.fill()
                tag.drawAtPoint_((box_x + pad, box_y + 1))

    class _RingView(NSView):
        """両目を閉じている間の、停止・開始までの進み具合。"""

        def isOpaque(self):
            return False

        def drawRect_(self, rect):
            frame = self.hud_state.read()
            if not frame.running or frame.ring <= 0:
                return
            bounds = self.bounds().size
            cx, cy = bounds.width / 2, bounds.height / 2
            radius, stroke = 44.0, 9.0
            color = {"stop": COLORS["lost"], "done": COLORS["follow"]}.get(frame.ring_kind, COLORS["start"])

            rgba((0.04, 0.05, 0.07), 0.62).set()
            NSBezierPath.bezierPathWithOvalInRect_(
                ((cx - radius - 14, cy - radius - 14), ((radius + 14) * 2, (radius + 14) * 2))
            ).fill()
            circle(cx, cy, radius, stroke, (1.0, 1.0, 1.0), 0.16)
            filled = max(0.0, min(frame.ring, 1.0))
            if filled > 0.004:
                arc(cx, cy, radius, 90.0, 90.0 - filled * 360.0, stroke, color, 0.98)
            if frame.ring_kind != "done":
                spin = (time.monotonic() * 200.0) % 360.0
                arc(cx, cy, radius + 12.0, 90.0 - spin, 90.0 - spin - 46.0, 3.0, (1.0, 1.0, 1.0), 0.55)

            mark = "✓" if frame.ring_kind == "done" else f"{int(filled * 100)}%"
            centered(mark, cx, cy + 2, 24, (1.0, 1.0, 1.0), 1.0, bold=True)
            if frame.ring_label:
                centered(frame.ring_label, cx, cy - 24, 12, color, 0.95)

    class _Ticker(NSObject):
        """一定間隔でカーソルの出力と表示の更新を行う。"""

        def tick_(self, timer):
            try:
                cursor = self.on_tick()
                self.hud.refresh(cursor)
            except Exception as exc:
                print(f"表示の更新に失敗した: {exc}", file=sys.stderr)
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
