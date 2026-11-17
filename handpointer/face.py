"""MediaPipe Face Landmarker のラッパー。

1 フレームから次の 3 つを取り出す。

  目の特徴   瞳（iris）が目頭と目尻を結ぶ線のどこにあるか
  頭の向き   顔の回転（左右 yaw・上下 pitch、度）
  まぶた     eyeBlinkLeft / eyeBlinkRight の blendshape（0 で開き、1 で閉じ）

入力は左右反転しない映像を前提にする。どちらの blendshape が利用者の
右目に当たるかはキャリブレーションで実際にウィンクして決めるため、
ここでは名前の左右を解釈しない。
"""

from __future__ import annotations

import math
import os
import pathlib
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = pathlib.Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"

BLINK_KEYS = ("eyeBlinkLeft", "eyeBlinkRight")

# 目の landmark。画像の左に写る目を A、右に写る目を B とする。
# corner0 → corner1 が画像の左から右へ向くように並べ、両目で x の向きを揃える。
EYE_A = {"corner0": 33, "corner1": 133, "top": 159, "bottom": 145, "iris": 468}
EYE_B = {"corner0": 362, "corner1": 263, "top": 386, "bottom": 374, "iris": 473}
NOSE_TIP = 1


def ensure_model(
    path: os.PathLike | str | None = None, allow_download: bool = True, url: str = MODEL_URL
) -> pathlib.Path:
    """モデルファイルの場所を返す。無ければ url から取得する。"""
    target = pathlib.Path(path) if path else DEFAULT_MODEL_PATH
    if target.exists() and target.stat().st_size > 0:
        return target
    if not allow_download:
        raise FileNotFoundError(f"モデルが見つからない: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"モデルを取得する: {url}\n  -> {target}", file=sys.stderr, flush=True)
    tmp = target.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
    except urllib.error.URLError:
        # 社内の中継装置などで Python の証明書検証が通らない環境がある。
        # curl は OS の証明書ストアを使うので、そちらで取り直す。
        subprocess.run(["curl", "-fsSL", "-o", str(tmp), url], check=True)
    tmp.replace(target)
    print(f"取得完了 ({target.stat().st_size / 1e6:.1f} MB)", file=sys.stderr, flush=True)
    return target


@dataclass
class FaceObservation:
    """1 フレーム分の観測。"""

    eye: np.ndarray  # (2,) 両目の特徴の平均
    eyes: np.ndarray  # (2, 2) 目 A・目 B それぞれの特徴
    head: np.ndarray  # (2,) yaw, pitch（度）
    blink: dict[str, float]
    points: np.ndarray  # (N, 2) 画素座標。プレビューの描画に使う


def eye_feature(points: np.ndarray, spec: dict[str, int]) -> np.ndarray:
    """瞳の位置を、目の幅を 1 とした目の中心からのずれで表す。

    x は目頭と目尻を結ぶ線に沿った向き、y はそれに直交する下向き。
    顔が傾いても目の線を基準に測るので、首をかしげた分は入らない。
    """
    p0, p1 = points[spec["corner0"]], points[spec["corner1"]]
    axis = p1 - p0
    width = float(np.linalg.norm(axis))
    if width < 1e-6:
        return np.zeros(2)
    ux = axis / width
    uy = np.array([-ux[1], ux[0]])
    offset = points[spec["iris"]] - (p0 + p1) / 2.0
    return np.array([offset @ ux / width, offset @ uy / width])


def head_angles(matrix: np.ndarray) -> np.ndarray:
    """顔の変換行列から yaw と pitch を度で返す。

    符号の向きはここでは決めない。どちらへ向けたらどちらへ動くかは
    キャリブレーションで実際に顔を向けて学習する。
    """
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    yaw = math.degrees(math.atan2(rotation[0, 2], rotation[2, 2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -rotation[1, 2]))))
    return np.array([yaw, pitch])


@dataclass
class TrackerConfig:
    model_path: str | None = None
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


class FaceTracker:
    """1 フレームずつ顔を検出する。"""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks.python import BaseOptions, vision

        self.config = config or TrackerConfig()
        self._Image = Image
        self._ImageFormat = ImageFormat
        model = ensure_model(self.config.model_path)
        options = vision.FaceLandmarkerOptions(
            # 元の handpointer と同じく、macOS で GPU の初期化に失敗するため CPU に固定する。
            base_options=BaseOptions(model_asset_path=str(model), delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=self.config.min_detection_confidence,
            min_face_presence_confidence=self.config.min_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> FaceObservation | None:
        """RGB フレームから顔を 1 つ取り出す。見つからなければ None。"""
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        height, width = rgb.shape[:2]
        image = self._Image(image_format=self._ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        landmarks = result.face_landmarks[0]
        if len(landmarks) <= max(EYE_A["iris"], EYE_B["iris"]):
            return None  # 瞳の landmark を含まないモデル
        points = np.array([[lm.x * width, lm.y * height] for lm in landmarks], dtype=np.float64)

        blink = {key: 0.0 for key in BLINK_KEYS}
        if result.face_blendshapes:
            for category in result.face_blendshapes[0]:
                if category.category_name in blink:
                    blink[category.category_name] = float(category.score)

        head = np.zeros(2)
        if result.facial_transformation_matrixes:
            head = head_angles(result.facial_transformation_matrixes[0])

        eyes = np.stack([eye_feature(points, EYE_A), eye_feature(points, EYE_B)])
        return FaceObservation(eye=eyes.mean(axis=0), eyes=eyes, head=head, blink=blink, points=points)

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
