"""カメラ入力。元の handpointer の sources.py から合成入力を除いて流用している。"""

from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np


class LatestFrame:
    """最新の 1 枚だけを保持する受け渡し場所。

    処理が取り込みに追いつかないとき、古いフレームを溜めずに捨てる。
    溜めると、処理するフレームがどんどん古くなって遅れが積み上がり、
    長く使うほど目の動きに対して重く感じるようになる。
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._closed = False
        self.dropped = 0
        # 最後に渡したフレームが、取り込まれてから渡すまでに待っていた時間（秒）。遅れの切り分けに使う。
        self.age = 0.0

    def put(self, frame: np.ndarray) -> None:
        with self._condition:
            if self._frame is not None:
                self.dropped += 1  # 使われないまま置き換わった
            self._frame = frame
            self._stamp = time.monotonic()
            self._condition.notify()

    def take(self, timeout: float = 1.0) -> np.ndarray | None:
        with self._condition:
            if self._frame is None and not self._closed:
                self._condition.wait(timeout)
            frame, self._frame = self._frame, None
            if frame is not None:
                self.age = time.monotonic() - self._stamp
            return frame

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed


class CameraSource:
    """OpenCV 経由のカメラ入力。

    取り込みは別スレッドで回し、処理側は最新の 1 枚だけを受け取る。
    同じスレッドで読むと、処理が 1 フレームぶんの時間を超えたときに
    古いフレームが溜まり、遅れが積み上がっていく。
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        threaded: bool = True,
    ) -> None:
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(index, backend)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(camera_error_message(index))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)
        # 溜めずに最新だけを返させる。対応していない backend では無視される。
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # 1 枚読んで実際に取得できることを確かめる。権限が無いと開けても読めない。
        ok, frame = self.capture.read()
        if not ok or frame is None:
            self.capture.release()
            raise RuntimeError(camera_error_message(index))
        self.size = (frame.shape[1], frame.shape[0])

        self.latest: LatestFrame | None = None
        self._thread: threading.Thread | None = None
        if threaded:
            self.latest = LatestFrame()
            self.latest.put(frame)
            self._thread = threading.Thread(target=self._pump, name="handpointer-camera", daemon=True)
            self._thread.start()

    @property
    def dropped(self) -> int:
        """使われないまま捨てたフレーム数。処理が追いつかないと増える。"""
        return self.latest.dropped if self.latest else 0

    def _pump(self) -> None:
        assert self.latest is not None
        while not self.latest.closed:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                break
            self.latest.put(frame)
        self.latest.close()

    @property
    def age(self) -> float:
        return self.latest.age if self.latest else 0.0

    def read(self) -> np.ndarray | None:
        if self.latest is None:
            ok, frame = self.capture.read()
            return frame if ok and frame is not None else None
        return self.latest.take()

    def close(self) -> None:
        if self.latest is not None:
            self.latest.close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.capture.release()


def camera_error_message(index: int) -> str:
    """カメラを開けなかったときの案内。macOS では権限が原因のことが多い。"""
    lines = [f"カメラ {index} を開けなかった。"]
    if sys.platform == "darwin":
        lines += [
            "",
            "macOS ではカメラの使用許可が必要になる。",
            "  1. このプログラムを起動した端末アプリ（ターミナル / iTerm など）に対して",
            "     システム設定 > プライバシーとセキュリティ > カメラ を許可する",
            "  2. 端末アプリを一度終了して起動し直す",
            "",
            "他のアプリがカメラを使用中だと開けないことがある。",
            "--list-cameras で使えるカメラ番号を確認できる。",
        ]
    else:
        lines += ["他のアプリが使用中でないか、--camera の番号が正しいかを確認する。"]
    return "\n".join(lines)


def list_cameras(maximum: int = 5) -> list[tuple[int, tuple[int, int]]]:
    """使用できるカメラを列挙する。"""
    found = []
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    for index in range(maximum):
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            ok, frame = capture.read()
            if ok and frame is not None:
                found.append((index, (frame.shape[1], frame.shape[0])))
        capture.release()
    return found
