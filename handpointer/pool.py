"""繰り返しのたびに、macOS の一時的なオブジェクトを解放する。

PyObjC 経由で macOS の機能（アクセシビリティ・画面の取得・イベント）を呼ぶと、一時的な
オブジェクトが「あとで解放する」箱（autorelease pool）に入る。メインスレッドの実行ループは
この箱を毎回空にするが、自分で作ったスレッドでは空にならず、使い続けるほどたまって重くなる
（試験で、押せる部品を探す処理を 400 回で 2 MB、1 時間でおよそ 150 MB）。
裏で回す繰り返しは、1 回ごとに `with autorelease_pool():` で囲む。macOS 以外では何もしない。
"""

from __future__ import annotations

import contextlib


def autorelease_pool():
    try:
        import objc

        return objc.autorelease_pool()
    except Exception:
        return contextlib.nullcontext()
