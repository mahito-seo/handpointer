"""OS へ入力を送る層。マウスの移動・ボタン・スクロールとキー操作を扱う。

macOS では Quartz を直接使う。pynput 経由でも押下・移動はできるが、
ダブルクリックの判定に必要な clickState を with 文の内側でしか設定できず、
フレームをまたいでドラッグを維持する使い方と噛み合わない。
Quartz を直接使えば clickState を明示でき、スクロールもピクセル単位で
滑らかに送れる。macOS 以外では pynput を使う。
"""

from __future__ import annotations

import platform
import sys
import time
from dataclasses import dataclass

BUTTON_LEFT = "left"
BUTTON_RIGHT = "right"


class MouseBackend:
    """マウス出力の共通インタフェース。"""

    name = "none"

    def move(self, x: float, y: float, dragging: str | None = None) -> None:
        raise NotImplementedError

    def press(self, button: str, click_state: int = 1) -> None:
        raise NotImplementedError

    def release(self, button: str, click_state: int = 1) -> None:
        raise NotImplementedError

    def scroll(self, dx_px: float, dy_px: float, phase: str | None = None) -> None:
        """スクロールを送る。phase は began / changed / ended。"""
        raise NotImplementedError

    def key_combo(self, key: str, modifiers: tuple[str, ...] = ()) -> None:
        """修飾キーを押しながら 1 打鍵する。ウィンドウの切り替えに使う。"""
        raise NotImplementedError

    def tap_modifier(self, name: str, times: int = 2, gap: float = 0.12) -> None:
        """修飾キーだけを続けて打つ。

        macOS の音声入力は、既定で修飾キーの 2 度押しに割り当てられている。
        文字キーを伴わないので key_combo では送れない。
        """
        raise NotImplementedError

    def close(self) -> None:
        pass


class NullBackend(MouseBackend):
    """何も送らない。--dry-run で挙動を確かめるために使う。"""

    name = "null"

    def move(self, x: float, y: float, dragging: str | None = None) -> None:
        pass

    def press(self, button: str, click_state: int = 1) -> None:
        pass

    def release(self, button: str, click_state: int = 1) -> None:
        pass

    def scroll(self, dx_px: float, dy_px: float, phase: str | None = None) -> None:
        pass

    def key_combo(self, key: str, modifiers: tuple[str, ...] = ()) -> None:
        pass

    def tap_modifier(self, name: str, times: int = 2, gap: float = 0.12) -> None:
        pass


class RecordingBackend(MouseBackend):
    """送るはずのイベントを記録するだけの実装。

    --dry-run での確認とテストに使う。move は件数が多いので座標だけ別に持つ。
    """

    name = "recording"

    def __init__(self) -> None:
        self.events: list[tuple[str, tuple]] = []
        self.moves: list[tuple[float, float, str | None]] = []

    def move(self, x: float, y: float, dragging: str | None = None) -> None:
        self.moves.append((float(x), float(y), dragging))

    def press(self, button: str, click_state: int = 1) -> None:
        self.events.append(("press", (button, click_state)))

    def release(self, button: str, click_state: int = 1) -> None:
        self.events.append(("release", (button, click_state)))

    def scroll(self, dx_px: float, dy_px: float, phase: str | None = None) -> None:
        self.events.append(("scroll", (float(dx_px), float(dy_px), phase)))

    def key_combo(self, key: str, modifiers: tuple[str, ...] = ()) -> None:
        self.events.append(("key", (key, tuple(modifiers))))

    def tap_modifier(self, name: str, times: int = 2, gap: float = 0.12) -> None:
        self.events.append(("tap", (name, int(times))))


class QuartzBackend(MouseBackend):
    """macOS 向け。CGEvent を直接生成して送る。"""

    name = "quartz"

    def __init__(self) -> None:
        import Quartz  # 遅延 import。macOS 以外には存在しない

        self._q = Quartz
        self._button_num = {BUTTON_LEFT: 0, BUTTON_RIGHT: 1}
        self._down = {
            BUTTON_LEFT: Quartz.kCGEventLeftMouseDown,
            BUTTON_RIGHT: Quartz.kCGEventRightMouseDown,
        }
        self._up = {
            BUTTON_LEFT: Quartz.kCGEventLeftMouseUp,
            BUTTON_RIGHT: Quartz.kCGEventRightMouseUp,
        }
        self._drag = {
            BUTTON_LEFT: Quartz.kCGEventLeftMouseDragged,
            BUTTON_RIGHT: Quartz.kCGEventRightMouseDragged,
        }
        self._PHASES = {
            "began": Quartz.kCGScrollPhaseBegan,
            "changed": Quartz.kCGScrollPhaseChanged,
            "ended": Quartz.kCGScrollPhaseEnded,
        }
        # 丸めで捨てた端数。次のフレームへ持ち越す。
        self._scroll_rest = [0.0, 0.0]

    def _post(self, event_type: int, x: float, y: float, button: str, click_state: int | None):
        q = self._q
        event = q.CGEventCreateMouseEvent(
            None, event_type, (float(x), float(y)), self._button_num.get(button, 0)
        )
        if click_state is not None:
            q.CGEventSetIntegerValueField(event, q.kCGMouseEventClickState, int(click_state))
        q.CGEventPost(q.kCGHIDEventTap, event)

    def _position(self) -> tuple[float, float]:
        q = self._q
        event = q.CGEventCreate(None)
        pos = q.CGEventGetLocation(event)
        return float(pos.x), float(pos.y)

    def move(self, x: float, y: float, dragging: str | None = None) -> None:
        if dragging:
            self._post(self._drag[dragging], x, y, dragging, None)
        else:
            self._post(self._q.kCGEventMouseMoved, x, y, BUTTON_LEFT, None)

    def press(self, button: str, click_state: int = 1) -> None:
        x, y = self._position()
        self._post(self._down[button], x, y, button, click_state)

    def release(self, button: str, click_state: int = 1) -> None:
        x, y = self._position()
        self._post(self._up[button], x, y, button, click_state)

    # macOS の仮想キーコード。
    _KEYCODES = {
        "left": 123, "right": 124, "tab": 48, "up": 126, "down": 125, "grave": 50,
        "escape": 53, "return": 36, "space": 49,
        "f5": 96, "f6": 97, "f13": 105,
        # 英字。音声入力のように、自分で割り当てた組み合わせを送るのに使う。
        "a": 0, "b": 11, "c": 8, "d": 2, "e": 14, "f": 3, "g": 5, "h": 4,
        "i": 34, "j": 38, "k": 40, "l": 37, "m": 46, "n": 45, "o": 31, "p": 35,
        "q": 12, "r": 15, "s": 1, "t": 17, "u": 32, "v": 9, "w": 13, "x": 7,
        "y": 16, "z": 6,
    }
    # 左右のある修飾キーは、keycode と「どちら側か」を表すビットの両方で決まる。
    # 右側を送れないと、音声入力を「右の Command キーを 2 回押す」に割り当てた
    # ときに反応しない。
    _MODIFIER_KEYS = {
        "ctrl": 59, "cmd": 55, "shift": 56, "alt": 58,
        "rctrl": 62, "rcmd": 54, "rshift": 60, "ralt": 61,
    }
    # 右側であることを表すビット（IOKit の NX_DEVICER*KEYMASK）。
    _RIGHT_BITS = {"rctrl": 0x2000, "rcmd": 0x0010, "rshift": 0x0004, "ralt": 0x0040}
    _FLAG_NAMES = {
        "ctrl": "kCGEventFlagMaskControl",
        "cmd": "kCGEventFlagMaskCommand",
        "shift": "kCGEventFlagMaskShift",
        "alt": "kCGEventFlagMaskAlternate",
        "rctrl": "kCGEventFlagMaskControl",
        "rcmd": "kCGEventFlagMaskCommand",
        "rshift": "kCGEventFlagMaskShift",
        "ralt": "kCGEventFlagMaskAlternate",
    }
    # 矢印キーは、実際に打鍵すると Fn とテンキーのフラグが一緒に立つ。
    # macOS のショートカット（操作スペースの移動など）もその組み合わせで
    # 登録されているため、Control だけを付けても一致せず何も起きない。
    _ARROW_KEYS = ("left", "right", "up", "down")

    def key_flags(self, modifiers: tuple[str, ...], key: str | None = None) -> int:
        """修飾キーの組み合わせをフラグ値にする。"""
        q = self._q
        flags = 0
        for name in modifiers:
            flags |= getattr(q, self._FLAG_NAMES[name])
        if key in self._ARROW_KEYS:
            flags |= q.kCGEventFlagMaskSecondaryFn | q.kCGEventFlagMaskNumericPad
        return flags

    def _post_flags_changed(self, keycode: int, flags: int) -> None:
        """修飾キーの状態変化を伝える。"""
        q = self._q
        event = q.CGEventCreateKeyboardEvent(None, keycode, True)
        q.CGEventSetType(event, q.kCGEventFlagsChanged)
        q.CGEventSetFlags(event, flags)
        q.CGEventPost(q.kCGHIDEventTap, event)

    def key_combo(self, key: str, modifiers: tuple[str, ...] = ()) -> None:
        """修飾キーを付けて 1 打鍵する。

        実際の打鍵と同じ順序で送る。修飾キーの状態は flagsChanged で伝え、
        打鍵そのものにも同じフラグを付ける。どちらか一方だけだと、
        受け取る側によっては組み合わせとして認識されない。
        """
        q = self._q
        flags = self.key_flags(modifiers, key)
        code = self._KEYCODES[key]

        held = 0
        for name in modifiers:
            held |= getattr(q, self._FLAG_NAMES[name])
            self._post_flags_changed(self._MODIFIER_KEYS[name], held)
            time.sleep(0.01)
        for down in (True, False):
            event = q.CGEventCreateKeyboardEvent(None, code, down)
            q.CGEventSetFlags(event, flags)
            q.CGEventPost(q.kCGHIDEventTap, event)
            time.sleep(0.02)
        for name in reversed(modifiers):
            held &= ~getattr(q, self._FLAG_NAMES[name])
            self._post_flags_changed(self._MODIFIER_KEYS[name], held)
            time.sleep(0.01)

    def tap_modifier(self, name: str, times: int = 2, gap: float = 0.12) -> None:
        """修飾キーだけを続けて打つ。押して離すを times 回くり返す。"""
        q = self._q
        code = self._MODIFIER_KEYS[name]
        flag = getattr(q, self._FLAG_NAMES[name]) | self._RIGHT_BITS.get(name, 0)
        for index in range(max(1, int(times))):
            self._post_flags_changed(code, flag)
            time.sleep(0.03)
            self._post_flags_changed(code, 0)
            if index + 1 < times:
                time.sleep(gap)

    def scroll(self, dx_px: float, dy_px: float, phase: str | None = None) -> None:
        """ピクセル単位の連続スクロールとして送る。

        端数は次のフレームへ持ち越す。毎回そのまま丸めると、同じ速さで
        動かしていても送る量が 1 ピクセル単位で揺れて、動きががたつく。

        始め・途中・終わりの区切り（phase）も付ける。これがあると macOS は
        トラックパッドの操作と同じ扱いにして、フレームの間を補間しながら
        滑らかに動かす。付けないと 1 回ずつの独立したホイール操作になる。
        """
        q = self._q
        self._scroll_rest[0] += float(dx_px)
        self._scroll_rest[1] += float(dy_px)
        dx, dy = int(self._scroll_rest[0]), int(self._scroll_rest[1])
        self._scroll_rest[0] -= dx
        self._scroll_rest[1] -= dy
        if not dx and not dy and phase is None:
            return
        event = q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitPixel, 2, dy, dx)
        q.CGEventSetIntegerValueField(event, q.kCGScrollWheelEventIsContinuous, 1)
        if phase is not None:
            q.CGEventSetIntegerValueField(
                event, q.kCGScrollWheelEventScrollPhase, self._PHASES[phase]
            )
        q.CGEventPost(q.kCGHIDEventTap, event)
        if phase == "ended":
            self._scroll_rest = [0.0, 0.0]


class PynputBackend(MouseBackend):
    """macOS 以外向けの汎用実装。"""

    name = "pynput"

    # pynput のスクロールは 1 単位が数行ぶんなので、ピクセルから換算する。
    _PIXELS_PER_STEP = 40.0

    def __init__(self) -> None:
        from pynput import mouse

        self._mouse_mod = mouse
        self._ctrl = mouse.Controller()
        self._buttons = {BUTTON_LEFT: mouse.Button.left, BUTTON_RIGHT: mouse.Button.right}
        self._accum = [0.0, 0.0]
        self._keyboard = None

    def move(self, x: float, y: float, dragging: str | None = None) -> None:
        self._ctrl.position = (int(round(x)), int(round(y)))

    def press(self, button: str, click_state: int = 1) -> None:
        self._ctrl.press(self._buttons[button])

    def release(self, button: str, click_state: int = 1) -> None:
        self._ctrl.release(self._buttons[button])

    def key_combo(self, key: str, modifiers: tuple[str, ...] = ()) -> None:
        from pynput import keyboard

        if self._keyboard is None:
            self._keyboard = keyboard.Controller()
        names = {
            "left": keyboard.Key.left,
            "right": keyboard.Key.right,
            "tab": keyboard.Key.tab,
            "up": keyboard.Key.up,
            "down": keyboard.Key.down,
            "ctrl": keyboard.Key.ctrl,
            "cmd": keyboard.Key.cmd,
            "shift": keyboard.Key.shift,
            "alt": keyboard.Key.alt,
        }
        pressed = [names[name] for name in modifiers]
        # 英字などは名前を持たないので、文字そのものを打つ。
        target = names.get(key, key)
        for modifier in pressed:
            self._keyboard.press(modifier)
        self._keyboard.press(target)
        self._keyboard.release(target)
        for modifier in reversed(pressed):
            self._keyboard.release(modifier)

    def scroll(self, dx_px: float, dy_px: float, phase: str | None = None) -> None:
        self._accum[0] += dx_px / self._PIXELS_PER_STEP
        self._accum[1] += dy_px / self._PIXELS_PER_STEP
        steps = [int(self._accum[0]), int(self._accum[1])]
        if steps[0] or steps[1]:
            self._accum[0] -= steps[0]
            self._accum[1] -= steps[1]
            self._ctrl.scroll(steps[0], steps[1])

    def tap_modifier(self, name: str, times: int = 2, gap: float = 0.12) -> None:
        from pynput import keyboard

        if self._keyboard is None:
            self._keyboard = keyboard.Controller()
        key = {
            "ctrl": keyboard.Key.ctrl,
            "cmd": keyboard.Key.cmd,
            "shift": keyboard.Key.shift,
            "alt": keyboard.Key.alt,
        }[name]
        for index in range(max(1, int(times))):
            self._keyboard.press(key)
            time.sleep(0.03)
            self._keyboard.release(key)
            if index + 1 < times:
                time.sleep(gap)



def create_backend(dry_run: bool = False, prefer: str | None = None) -> MouseBackend:
    """実行環境に合ったバックエンドを返す。"""
    if dry_run:
        return NullBackend()
    order = [prefer] if prefer else (["quartz", "pynput"] if sys.platform == "darwin" else ["pynput"])
    errors = []
    for name in order:
        try:
            return {
                "quartz": QuartzBackend,
                "pynput": PynputBackend,
                "null": NullBackend,
                "recording": RecordingBackend,
            }[name]()
        except Exception as exc:  # 依存が無い / 権限が無い
            errors.append(f"{name}: {exc}")
    raise RuntimeError("マウス出力を初期化できなかった -> " + "; ".join(errors))


@dataclass
class Display:
    """ディスプレイ 1 台の位置と大きさ（Quartz の座標、左上が原点）。"""

    index: int
    x: int
    y: int
    width: int
    height: int
    is_main: bool = False

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    def describe(self) -> str:
        mark = " (主ディスプレイ)" if self.is_main else ""
        return f"{self.index}: {self.width}x{self.height} 位置 ({self.x},{self.y}){mark}"


def list_displays() -> list[Display]:
    """接続されているディスプレイを列挙する。

    Quartz の座標系では主ディスプレイの左上が原点で、他のディスプレイは
    その相対位置に並ぶ。負の座標も普通に出てくる。
    """
    if sys.platform == "darwin":
        try:
            from Quartz import CGDisplayBounds, CGGetActiveDisplayList, CGMainDisplayID

            error, ids, count = CGGetActiveDisplayList(16, None, None)
            if not error and count:
                main = CGMainDisplayID()
                displays = []
                for index, display_id in enumerate(ids[:count]):
                    bounds = CGDisplayBounds(display_id)
                    displays.append(
                        Display(
                            index=index,
                            x=int(bounds.origin.x),
                            y=int(bounds.origin.y),
                            width=int(bounds.size.width),
                            height=int(bounds.size.height),
                            is_main=display_id == main,
                        )
                    )
                return displays
        except Exception:
            pass
    width, height = detect_screen_size()
    return [Display(index=0, x=0, y=0, width=width, height=height, is_main=True)]


def main_display() -> Display:
    """主ディスプレイ（メニューバーがあり、座標の原点になる画面）。"""
    displays = list_displays()
    for display in displays:
        if display.is_main:
            return display
    return displays[0]


def detect_screen_size() -> tuple[int, int]:
    """主ディスプレイの論理解像度（ポイント単位）を返す。"""
    if sys.platform == "darwin":
        try:
            from Quartz import CGDisplayBounds, CGMainDisplayID

            bounds = CGDisplayBounds(CGMainDisplayID())
            return int(bounds.size.width), int(bounds.size.height)
        except Exception:
            pass
    try:
        import tkinter

        root = tkinter.Tk()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            import ctypes

            user32 = ctypes.windll.user32
            user32.SetProcessDPIAware()
            return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        except Exception:
            pass
    return 1920, 1080
