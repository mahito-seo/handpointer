"""不要なログを取り除く。

MediaPipe は内部の計測データを送ろうとして失敗し、60 秒ごとに同じ
エラーを出す。動作には関係がないが、端末の表示が埋もれて読めなくなる。

Python の sys.stderr を差し替えても消せない。これらは C++ 側から
ファイル記述子 2 へ直接書かれるため、記述子の段で濾す必要がある。
"""

from __future__ import annotations

import os
import sys
import threading

# 取り除く行に含まれる文字列。動作に関係のないものだけを並べる。
NOISE = (
    "portable_clearcut_uploader",
    "Failed to send to clearcut",
    "=== Source Location Trace: ===",
    "wireless/android/play/playlog",
    "inference_feedback_manager",
    "landmark_projection_calculator",
    "Fiber init:",
    "XNNPACK delegate",
    "gl_context.cc",
)


def is_noise(line: str) -> bool:
    """取り除く行か。"""
    return any(token in line for token in NOISE)


def install() -> bool:
    """記述子 2 に濾し器を挟む。成功したら True。

    パイプを作って記述子 2 をそこへ向け、別スレッドで読みながら
    不要な行を落として元の出力先へ流す。
    """
    if not hasattr(os, "pipe"):
        return False
    try:
        sys.stderr.flush()
        read_fd, write_fd = os.pipe()
        original = os.dup(2)
        os.dup2(write_fd, 2)
        os.close(write_fd)
    except OSError:
        return False

    def pump() -> None:
        with os.fdopen(read_fd, "r", errors="replace") as source, os.fdopen(
            original, "w", errors="replace"
        ) as sink:
            for line in source:
                if is_noise(line):
                    continue
                sink.write(line)
                sink.flush()

    threading.Thread(target=pump, name="handpointer-log", daemon=True).start()
    return True
