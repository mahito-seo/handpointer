"""ジェスチャの結果をマウス操作に翻訳する。

ボタンの押下状態をここで一元管理する。押したまま異常終了すると
マウスが押されっぱなしになり PC が操作不能になるため、
release_all を必ず通る作りにしている。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .mouse_backend import BUTTON_LEFT, BUTTON_RIGHT, MouseBackend


@dataclass
class ControllerConfig:
    """クリックとスクロールの挙動。"""

    # 前のクリックからこの時間・距離以内なら、続けてのクリックとして扱う。
    # 手のつまみは検出に時間がかかるぶん、マウスより間隔が開く。実測では
    # 素早く 2 回つまんでも 0.4 秒を超えるため、余裕を持たせている。
    double_click_sec: float = 0.60
    double_click_px: float = 45.0
    max_click_state: int = 3
    # 手の移動量（画面ピクセル）に対するスクロール量の倍率。
    scroll_gain: float = 1.0
    # 手を下げたときに紙面が下へ動く（macOS のナチュラルスクロール相当）。
    natural_scroll: bool = True
    # 横に振ったときの動作。spaces はデスクトップ（フルスクリーンアプリ）の
    # 切り替え、apps はアプリの切り替え。
    swipe_action: str = "spaces"
    # 手を動かした向きと反対のページへ移る。紙を左へ送ると右の面が出るのと
    # 同じで、画面をつかんで引っ張る感覚になる。macOS のナチュラルスクロールや
    # トラックパッドの 3 本指スワイプと同じ向き。
    natural_swipe: bool = True
    # 音声入力の入り切りに送るキー（システム設定 > キーボード > 音声入力）。
    # "ctrl+alt+cmd+d" のように書くと組み合わせの 1 打鍵、"rcmd2" のように
    # 修飾キー名と回数を並べるとその連打になる。
    #
    # 既定を修飾キーの連打にしない。macOS は Siri も修飾キーの連打に
    # 割り当てており、音声入力と同時に Siri が起動してしまう。どちらが
    # 取るかはこちらから決められないので、両者が使わない組み合わせを送る。
    # 修飾キー 3 つ + 英字なら、他の操作とも重ならない。
    voice_shortcut: str = "ctrl+alt+cmd+d"


# 長い名前を先に見る。"rcmd" を "cmd" として拾わないようにする。
_MODIFIER_NAMES = ("rctrl", "rcmd", "rshift", "ralt", "ctrl", "cmd", "shift", "alt")


def parse_shortcut(spec: str) -> tuple[str, tuple, int]:
    """キーの指定を（種類, 中身, 回数）に分ける。

    種類は "tap"（修飾キーの連打）か "combo"（組み合わせの 1 打鍵）。
    """
    text = spec.strip().lower()
    for name in _MODIFIER_NAMES:
        if text.startswith(name) and text[len(name):].isdigit():
            return "tap", (name,), max(1, int(text[len(name):]))
    parts = [part for part in text.replace("-", "+").split("+") if part]
    if not parts:
        raise ValueError(f"キーの指定が空: {spec!r}")
    return "combo", (parts[-1], tuple(parts[:-1])), 1


@dataclass
class PointerController:
    """マウスの位置・ボタン・スクロールの現在状態を持つ。"""

    backend: MouseBackend
    config: ControllerConfig = field(default_factory=ControllerConfig)
    # 実際に送ったイベントの通知先。動かないときの切り分けに使う。
    on_event: Callable[[str], None] | None = None
    position: np.ndarray | None = field(default=None, init=False)
    pressed: set[str] = field(default_factory=set, init=False)
    last_action: str = field(default="", init=False)
    last_action_at: float = field(default=0.0, init=False)
    _last_release_at: float = field(default=-1e9, init=False)
    _last_press_pos: np.ndarray | None = field(default=None, init=False)
    _click_state: int = field(default=0, init=False)
    _scrolling: bool = field(default=False, init=False)

    # ---- 位置 ---------------------------------------------------------

    def move_to(self, x: float, y: float) -> None:
        """絶対座標へ移動する。ボタンを押している間はドラッグとして送る。"""
        dragging = BUTTON_LEFT if BUTTON_LEFT in self.pressed else (
            BUTTON_RIGHT if BUTTON_RIGHT in self.pressed else None
        )
        self.backend.move(x, y, dragging=dragging)
        self.position = np.array([x, y], dtype=np.float64)

    # ---- ボタン -------------------------------------------------------

    def set_button(self, button: str, want_pressed: bool, now: float | None = None) -> None:
        """押す・離すを状態遷移として扱う。同じ状態の再送はしない。

        now を渡すと、その時刻でダブルクリックの間隔を判定する。渡さないと
        実時間を使う。呼び出し側と時計を揃えられるようにしてある。
        """
        held = button in self.pressed
        if want_pressed and not held:
            self._press(button, now)
        elif not want_pressed and held:
            self._release(button, now)

    def _next_click_state(self, now: float) -> int:
        """直前のクリックとの間隔と距離から、何回目のクリックかを決める。

        macOS はイベントの clickState を見てダブルクリックを判定するため、
        単発クリックを速く 2 回送るだけではダブルクリックにならない。
        """
        cfg = self.config
        close_in_time = (now - self._last_release_at) <= cfg.double_click_sec
        close_in_space = True
        if self._last_press_pos is not None and self.position is not None:
            close_in_space = (
                float(np.linalg.norm(self.position - self._last_press_pos)) <= cfg.double_click_px
            )
        if close_in_time and close_in_space and self._click_state:
            return min(self._click_state + 1, cfg.max_click_state)
        return 1

    def _press(self, button: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if button == BUTTON_LEFT:
            self._click_state = self._next_click_state(now)
        else:
            self._click_state = 1
        self.backend.press(button, click_state=self._click_state)
        self.pressed.add(button)
        self._last_press_pos = None if self.position is None else self.position.copy()
        label = {1: "press", 2: "double", 3: "triple"}.get(self._click_state, "press")
        self._note(f"{button} {label}", now)

    def _release(self, button: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self.backend.release(button, click_state=max(self._click_state, 1))
        self.pressed.discard(button)
        if button == BUTTON_LEFT:
            self._last_release_at = now
        self._note(f"{button} release", now)

    def click(self, button: str, now: float | None = None) -> None:
        """押してすぐ離す。右クリックのような単発操作に使う。"""
        self.set_button(button, True, now)
        self.set_button(button, False, now)

    def release_all(self, now: float | None = None) -> None:
        """押しているボタンをすべて離す。終了時と無効化時に必ず呼ぶ。"""
        for button in list(self.pressed):
            self._release(button, now)

    # ---- スクロール ---------------------------------------------------

    def scroll_by(self, dx_px: float, dy_px: float) -> None:
        """手の移動量（画面ピクセル）ぶんスクロールする。

        小さい量も切り捨てずに渡す。端数は出力側で持ち越すので、
        ここで捨てると同じ速さで動かしていても送る量が飛び飛びになる。
        """
        gain = self.config.scroll_gain
        sign = 1.0 if self.config.natural_scroll else -1.0
        dy = dy_px * gain * sign
        dx = dx_px * gain * sign
        phase = "changed" if self._scrolling else "began"
        self._scrolling = True
        self.backend.scroll(dx, dy, phase)
        if abs(dx) >= 0.5 or abs(dy) >= 0.5:
            self._note(f"scroll {dy:+.0f}", time.monotonic())

    def scroll_end(self) -> None:
        """スクロールの区切りを伝える。同じ状態の再送はしない。"""
        if not self._scrolling:
            return
        self._scrolling = False
        self.backend.scroll(0.0, 0.0, "ended")

    # 振った向きに対して送るキー。
    _SWIPE_KEYS = {
        # デスクトップ（操作スペース）の切り替え。切り替える先が無いと何も起きない。
        "spaces": {1: ("right", ("ctrl",)), -1: ("left", ("ctrl",))},
        # アプリの切り替え。常に効く。
        "apps": {1: ("tab", ("cmd",)), -1: ("tab", ("cmd", "shift"))},
        # 同じアプリのウィンドウの切り替え。
        "windows": {1: ("grave", ("cmd",)), -1: ("grave", ("cmd", "shift"))},
    }

    def switch_window(self, direction: int) -> int:
        """横に振った向きに応じてウィンドウを切り替える。

        実際に切り替えた向き（右で +1、左で -1）を返す。振った向きとは
        反対になることがあるので、表示にはこちらを使う。
        """
        if not direction:
            return 0
        if self.config.natural_swipe:
            direction = -direction
        table = self._SWIPE_KEYS.get(self.config.swipe_action)
        if table is None:
            return 0
        key, modifiers = table[1 if direction > 0 else -1]
        self.backend.key_combo(key, modifiers)
        self._note(f"switch {'right' if direction > 0 else 'left'}", time.monotonic())
        return direction

    def toggle_dictation(self) -> str:
        """音声入力の入り切りを切り替える。送った指定をそのまま返す。

        文字起こしは OS に任せる。こちらは割り当てられたキーを送るだけなので、
        入力先は「いま文字を受け取っている場所」になる。
        """
        kind, payload, times = parse_shortcut(self.config.voice_shortcut)
        if kind == "tap":
            self.backend.tap_modifier(payload[0], times)
        else:
            self.backend.key_combo(payload[0], payload[1])
        self._note(f"dictation {self.config.voice_shortcut}", time.monotonic())
        return self.config.voice_shortcut

    def _note(self, action: str, now: float) -> None:
        self.last_action = action
        self.last_action_at = now
        if self.on_event is not None:
            self.on_event(action)
