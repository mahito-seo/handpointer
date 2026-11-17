"""MediaPipe Hand Landmarker のラッパー。元の handpointer の tracker.py を流用している。

mediapipe 1.x では旧 solutions API が削除されているため Tasks API を使う。
Tasks API はモデルファイル (.task) を外部に持つので、無ければ取得する。

入力フレームは左右反転済み（鏡像＝セルフィー向き）を前提とする。
MediaPipe の handedness は鏡像入力を前提に左右を判定するため、
反転した映像を渡すとそのまま実際の左右と一致する。
反転していない映像を渡す場合は左右のラベルを入れ替える必要がある。
"""

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass

import numpy as np

from .hand import NUM_LANDMARKS, Hand

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = pathlib.Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def ensure_model(path: os.PathLike | str | None = None, allow_download: bool = True) -> pathlib.Path:
    """モデルファイルの場所を返す。無ければ取得する（取得の仕方は face.py と共通）。"""
    from .face import ensure_model as fetch

    return fetch(path or DEFAULT_MODEL_PATH, allow_download, url=MODEL_URL)


@dataclass
class TrackerConfig:
    """検出器の設定。"""

    model_path: str | None = None
    num_hands: int = 2
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    use_depth: bool = False
    # つまみ判定を立体座標（world landmark）で測るか。奥行きの推定が外れると
    # 触れていても離れていると出るため、既定では映像に写った形で測る。
    use_world: bool = False
    swap_handedness: bool = False
    # macOS では GPU デリゲートの初期化に失敗して異常終了するため CPU を既定にする。
    delegate: str = "cpu"


class HandTracker:
    """1 フレームずつ landmark を取り出す。"""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        from mediapipe import ImageFormat, Image
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self.config = config or TrackerConfig()
        self._Image = Image
        self._ImageFormat = ImageFormat
        model = ensure_model(self.config.model_path)
        delegate = (
            BaseOptions.Delegate.GPU
            if self.config.delegate.lower() == "gpu"
            else BaseOptions.Delegate.CPU
        )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.config.num_hands,
            min_hand_detection_confidence=self.config.min_detection_confidence,
            min_hand_presence_confidence=self.config.min_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> list[Hand]:
        """RGB フレームから検出した手を返す。

        VIDEO モードは単調増加するタイムスタンプを要求するので、
        同じ値や逆行が来た場合は 1 ms 進めて渡す。
        """
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        height, width = rgb.shape[:2]
        aspect = width / max(height, 1)
        image = self._Image(image_format=self._ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        worlds = result.hand_world_landmarks or []
        hands: list[Hand] = []
        for idx, landmarks in enumerate(result.hand_landmarks or []):
            if len(landmarks) != NUM_LANDMARKS:
                continue
            xy = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float64)
            z = np.array([lm.z for lm in landmarks], dtype=np.float64)
            world = None
            if idx < len(worlds) and len(worlds[idx]) == NUM_LANDMARKS:
                world = np.array([[lm.x, lm.y, lm.z] for lm in worlds[idx]], dtype=np.float64)
            label, score = "Unknown", 0.0
            categories = (result.handedness or [])[idx] if idx < len(result.handedness or []) else []
            if categories:
                label = categories[0].category_name or "Unknown"
                score = float(categories[0].score)
                if self.config.swap_handedness:
                    label = {"Left": "Right", "Right": "Left"}.get(label, label)
            hands.append(
                Hand(
                    xy_raw=xy,
                    aspect=aspect,
                    z_raw=z,
                    world_raw=world,
                    handedness=label,
                    score=score,
                    use_depth=self.config.use_depth,
                    use_world=self.config.use_world,
                )
            )
        return hands

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
