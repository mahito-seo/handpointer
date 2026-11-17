"""macOS の権限まわり。

マウス操作にはアクセシビリティの許可が要る。許可が無いと macOS は
イベントを黙って捨てるため、送信側からは成否が分からない。
しかも許可は「プロセス」ではなく「起動元の アプリ」に対して与えるので、
どのアプリを許可すればよいかが分かりにくい。

そこでプロセスの親をたどり、起動元の アプリを突き止めて名前で案内する。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass

# 実行ファイルの場所から アプリ名を取り出す。
_APP_PATTERN = re.compile(r"^(?P<bundle>.*/(?P<name>[^/]+)\.app)/Contents/MacOS/")

# アプリの形をしているが起動元ではないもの。
# Python は自身の framework の中に Python.app を持っているため、そのまま
# たどると「Python を許可する」という誤った案内になる。
_IGNORED = ("/Python.framework/", "/Contents/Frameworks/", "/Contents/Helpers/")

SETTINGS_COMMAND = (
    'open "x-apple.systempreferences:com.apple.preference.security'
    '?Privacy_Accessibility"'
)


@dataclass
class AppInfo:
    """権限を与える対象の アプリ。"""

    name: str
    bundle: str


def check_accessibility() -> bool | None:
    """マウスを操作する権限があるか。判定できない環境では None。"""
    if sys.platform != "darwin":
        return None
    try:
        from ApplicationServices import AXIsProcessTrusted

        return bool(AXIsProcessTrusted())
    except Exception:
        return None


def _process_info(pid: int) -> tuple[int | None, str]:
    """親プロセスの番号と、実行ファイルの場所を返す。"""
    try:
        output = subprocess.run(
            ["ps", "-o", "ppid=,comm=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip()
    except Exception:
        return None, ""
    if not output:
        return None, ""
    parts = output.split(None, 1)
    try:
        parent = int(parts[0])
    except ValueError:
        return None, ""
    return parent, parts[1] if len(parts) > 1 else ""


def owning_application(process_info=_process_info, pid: int | None = None) -> AppInfo | None:
    """このプロセスを起動した アプリを返す。

    親を順にたどり、最も外側にある アプリを採用する。macOS は許可の対象を
    起動元の アプリで判断するため、途中にある補助的な アプリではなく
    いちばん外側のものが正しい。
    """
    current = os.getpid() if pid is None else pid
    found: AppInfo | None = None
    for _ in range(24):
        parent, path = process_info(current)
        match = _APP_PATTERN.match(path or "")
        if match and not any(token in path for token in _IGNORED):
            found = AppInfo(name=match.group("name"), bundle=match.group("bundle"))
        if not parent or parent <= 1 or parent == current:
            break
        current = parent
    return found


def accessibility_hint() -> str:
    """許可の出し方を、対象の アプリ名を含めて説明する。"""
    app = owning_application()
    target = f"「{app.name}」（{app.bundle}）" if app else "このプログラムを起動したアプリ"
    lines = [
        "マウスを操作する権限が無い。このままでは視線を追えてもカーソルは動かない。",
        "",
        "  システム設定 > プライバシーとセキュリティ > アクセシビリティ を開き、",
        f"  {target} を追加して有効にする。",
        f"  そのあと{('「' + app.name + '」') if app else 'そのアプリ'}を終了して起動し直す。",
        "",
        "  設定画面はこれで直接開ける:",
        f"    {SETTINGS_COMMAND}",
    ]
    if app and app.name.lower() not in ("terminal", "iterm2", "iterm", "ghostty", "alacritty", "wezterm", "kitty"):
        lines += [
            "",
            f"  {target} に入力操作の権限を与えたくない場合は、",
            "  ターミナル.app から起動して、ターミナルを許可する方法もある。",
        ]
    lines += ["", "権限なしで判定だけ確かめるなら --dry-run を付ける。"]
    return "\n".join(lines)


SCREEN_SETTINGS_COMMAND = (
    'open "x-apple.systempreferences:com.apple.preference.security'
    '?Privacy_ScreenCapture"'
)


def check_screen_recording() -> bool | None:
    """画面の画像を取る権限（画面収録）があるか。判定できない環境では None。

    許可が無くても画像は返ってくる。中身は自分のウィンドウだけになり、ほかのアプリは
    写らない。拡大鏡に手の形のカーソルだけが写っていたのはこれが原因だった。
    """
    if sys.platform != "darwin":
        return None
    try:
        from Quartz import CGPreflightScreenCaptureAccess

        return bool(CGPreflightScreenCaptureAccess())
    except Exception:
        return None


def request_screen_recording() -> None:
    """画面収録の許可を求める画面を出す（macOS が 1 度だけ出す）。"""
    try:
        from Quartz import CGRequestScreenCaptureAccess

        CGRequestScreenCaptureAccess()
    except Exception:
        pass


def screen_recording_hint() -> str:
    app = owning_application()
    target = f"「{app.name}」（{app.bundle}）" if app else "このプログラムを起動したアプリ"
    return "\n".join([
        "画面収録の権限が無い。このままでは拡大鏡にほかのアプリの画面が写らない（手の形のカーソルだけになる）。",
        "",
        "  システム設定 > プライバシーとセキュリティ > 画面収録とシステムオーディオ録音 を開き、",
        f"  {target} を有効にする。",
        f"  そのあと{('「' + app.name + '」') if app else 'そのアプリ'}を終了して起動し直す。",
        "",
        "  設定画面はこれで直接開ける:",
        f"    {SCREEN_SETTINGS_COMMAND}",
        "",
        "拡大鏡で手の動きをゆっくりにする効果は、許可が無くても効く。",
    ])
