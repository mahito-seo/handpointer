"""拡大鏡の表示（macOS）。拡大する範囲と出す場所は zoom.py が決める。

拡大鏡のウィンドウは透過・クリック透過・最前面で、拡大する範囲の画面の画像を
factor 倍に描き、カーソルの位置に十字を出す。画像は別スレッド（LensCapture）で取る。
1 回に 20ms 前後、遅いと 90ms かかる（実測）ため、表示と同じスレッドで取ると
カーソルの動きが止まる。macOS の「画面収録」の許可が要る。許可が無いと、取れる画像には
自分のウィンドウ（手の形のカーソル）しか写らないので、取らずに許可が要ることを出す。

ウィンドウの操作はメインスレッドから行う（Cocoa の決まり）。
"""

from __future__ import annotations

import threading
import time

_VIEW_CLASS: dict = {}


class LensCapture:
    """拡大する範囲の画面の画像を、別スレッドで取り続ける。

    拡大鏡自身が写り込まないよう、拡大鏡のウィンドウより下にあるものだけを取る。
    """

    def __init__(self, window_number: int, interval: float = 0.05) -> None:
        self.window_number = int(window_number)
        self.interval = interval
        self._lock = threading.Lock()
        self._request = None
        self._image = None
        self._stopping = False
        self.failed = False
        from .permissions import check_screen_recording

        self.allowed = check_screen_recording() is not False
        threading.Thread(target=self._loop, name="handpointer-lens", daemon=True).start()

    def request(self, rect) -> None:
        with self._lock:
            self._request = rect

    def latest(self):
        with self._lock:
            return self._image

    def stop(self) -> None:
        self._stopping = True

    def _loop(self) -> None:
        import Quartz

        from .pool import autorelease_pool

        while not self._stopping:
            with self._lock:
                rect = self._request
            if rect is not None and self.allowed:
                with autorelease_pool():
                    try:
                        image = Quartz.CGWindowListCreateImage(
                            Quartz.CGRectMake(*rect),
                            Quartz.kCGWindowListOptionOnScreenBelowWindow,
                            self.window_number,
                            Quartz.kCGWindowImageBestResolution,
                        )
                    except Exception:
                        image = None
                self.failed = image is None
                with self._lock:
                    self._image = image
            time.sleep(self.interval)


class LensWindow:
    """拡大鏡のウィンドウ。refresh を表示の周期で呼ぶ。"""

    def __init__(self, origin_height: float) -> None:
        from AppKit import (
            NSBackingStoreBuffered,
            NSColor,
            NSScreenSaverWindowLevel,
            NSWindow,
            NSWindowCollectionBehaviorCanJoinAllSpaces,
            NSWindowCollectionBehaviorFullScreenAuxiliary,
            NSWindowCollectionBehaviorIgnoresCycle,
            NSWindowCollectionBehaviorStationary,
            NSWindowStyleMaskBorderless,
        )

        self._origin_height = origin_height
        view = _lens_view_class().alloc().initWithFrame_(((0, 0), (450, 288)))
        view.source = None
        view.cursor = None
        view.pressed = False
        window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (450, 288)), NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False
        )
        window.setOpaque_(False)
        window.setBackgroundColor_(NSColor.clearColor())
        window.setIgnoresMouseEvents_(True)
        # 手の形のカーソルや状態の帯より 1 段上に置く。
        window.setLevel_(NSScreenSaverWindowLevel + 1)
        window.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
            | NSWindowCollectionBehaviorIgnoresCycle
        )
        window.setHasShadow_(True)
        window.setContentView_(view)
        self._window = window
        self._view = view
        self.capture = LensCapture(window.windowNumber())
        view.capture = self.capture
        self._visible = False
        self._rect = None

    def refresh(self, zoom, cursor, pressed: bool = False) -> None:
        """zoom は (拡大する範囲, 出す場所) か None。cursor は画面上のカーソル位置。"""
        if zoom is None:
            if self._visible:
                self.capture.request(None)
                self._window.orderOut_(None)
                self._visible = False
                self._rect = None
            return
        source, display = zoom
        if self._rect != display:
            self._rect = display
            x, y, w, h = display
            self._window.setFrame_display_(((x, self._origin_height - (y + h)), (w, h)), True)
        self.capture.request(source)
        self._view.source = source
        self._view.cursor = None if cursor is None else (float(cursor[0]), float(cursor[1]))
        self._view.pressed = pressed
        from .hand_hud import on_screen

        if not self._visible or not on_screen(self._window):
            self._window.orderFrontRegardless()
            self._visible = True
        self._view.setNeedsDisplay_(True)

    def close(self) -> None:
        self.capture.stop()
        self._window.orderOut_(None)


def _lens_view_class():
    if _VIEW_CLASS:
        return _VIEW_CLASS["lens"]

    import AppKit as _ak
    from AppKit import (
        NSAttributedString,
        NSBezierPath,
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSGraphicsContext,
        NSImage,
        NSView,
    )

    COPY = getattr(_ak, "NSCompositingOperationCopy", getattr(_ak, "NSCompositeCopy", 1))
    CAP_ROUND = getattr(_ak, "NSLineCapStyleRound", getattr(_ak, "NSRoundLineCapStyle", 1))
    FRAME = (0.42, 0.72, 1.00)
    PRESS = (1.00, 0.44, 0.40)

    def rgba(rgb, alpha):
        return NSColor.colorWithCalibratedRed_green_blue_alpha_(rgb[0], rgb[1], rgb[2], alpha)

    def line(x0, y0, x1, y1, width, rgb, alpha):
        path = NSBezierPath.bezierPath()
        path.setLineWidth_(width)
        path.setLineCapStyle_(CAP_ROUND)
        path.moveToPoint_((x0, y0))
        path.lineToPoint_((x1, y1))
        rgba(rgb, alpha).set()
        path.stroke()

    class _LensView(NSView):
        def isOpaque(self):
            return False

        def isFlipped(self):
            return True  # 画面と同じく y を下向きにする

        def drawRect_(self, rect):
            if self.source is None:
                return
            bounds = self.bounds().size
            width, height = bounds.width, bounds.height
            shape = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((0, 0), (width, height)), 14, 14)
            rgba((0.04, 0.05, 0.07), 0.92).set()
            shape.fill()
            image = self.capture.latest()
            if image is not None:
                NSGraphicsContext.saveGraphicsState()
                shape.addClip()
                picture = NSImage.alloc().initWithCGImage_size_(image, (width, height))
                picture.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(
                    ((0, 0), (width, height)), ((0, 0), (0, 0)), COPY, 1.0, True, None
                )
                NSGraphicsContext.restoreGraphicsState()
            else:
                message = (
                    "画面収録の許可が要る（起動したアプリを許可して起動し直す）"
                    if not self.capture.allowed or self.capture.failed
                    else "読み込み中"
                )
                font = NSFont.systemFontOfSize_(13)
                text = NSAttributedString.alloc().initWithString_attributes_(
                    message, {NSFontAttributeName: font, NSForegroundColorAttributeName: rgba((1, 1, 1), 0.9)}
                )
                extent = text.size()
                text.drawAtPoint_(((width - extent.width) / 2, (height - extent.height) / 2))
            sx, sy, sw, _ = self.source
            factor = width / sw
            if self.cursor is not None:
                cx, cy = (self.cursor[0] - sx) * factor, (self.cursor[1] - sy) * factor
                color = PRESS if self.pressed else FRAME
                for w, rgb, alpha in ((4.0, (0.0, 0.0, 0.0), 0.55), (1.6, color, 1.0)):
                    line(cx - 16, cy, cx - 4, cy, w, rgb, alpha)
                    line(cx + 4, cy, cx + 16, cy, w, rgb, alpha)
                    line(cx, cy - 16, cx, cy - 4, w, rgb, alpha)
                    line(cx, cy + 4, cx, cy + 16, w, rgb, alpha)
            shape.setLineWidth_(2.0)
            rgba(FRAME, 0.9).set()
            shape.stroke()

    _VIEW_CLASS["lens"] = _LensView
    return _LensView
