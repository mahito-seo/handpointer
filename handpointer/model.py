"""利用者ごとの学習結果（プロファイル）と、その学習処理。

学習するものは 6 つある。

  視線モデル     目の特徴 → 画面上の位置。2 次の多項式をリッジ回帰で当てる
  視線の揺れ     同じ点を見続けたときの推定位置の揺れと、点からのずれの大きさ
  頭の補正       同じ点を見たまま顔を動かしたとき、目の特徴がどれだけずれるか
  頭の微調整     「少し右へ」「少し上へ」向けたときの顔の回転量と向き
  ウィンクの閾値 目を開けているとき・片目を閉じたときの blendshape の分布
  手の範囲       画面の各所を指すつもりで手を止めた位置。カメラ映像のどの範囲を画面全体に
                 対応させるか（元の handpointer の有効領域）をここから決める

どれもキャリブレーションで集めた標本から決める。標本も保存しておき、
使用中に頭で位置を補ったクリックを標本に足して視線モデルを当て直す。
"""

from __future__ import annotations

import json
import pathlib
import time
from dataclasses import asdict, dataclass, field

import numpy as np

DEFAULT_PROFILE_PATH = pathlib.Path.home() / ".handpointer" / "profile.json"
PROFILE_VERSION = 1

# 使用中に足す標本の上限。古いものから捨てる。
MAX_ADAPT_SAMPLES = 100
# 使用中の標本 1 件の重み。キャリブレーションは 1 点あたり数十フレーム集めるため、
# 1 フレームしかないクリックの標本は重みを付けないと効かない。
# 8 では座り直したあと 12 回クリックしても誤差が 3 割も減らなかった（tests/test_simulation.py）。
ADAPT_WEIGHT = 30.0


def poly2(z: np.ndarray) -> np.ndarray:
    """(N, 2) を 2 次の多項式の項 (N, 6) にする。"""
    z = np.atleast_2d(z)
    x, y = z[:, 0], z[:, 1]
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=1)


@dataclass
class GazeModel:
    """目の特徴と頭の向きから、画面上の位置（0〜1 の正規化座標）を推定する。"""

    head_ref: list[float] = field(default_factory=lambda: [0.0, 0.0])
    # 頭の向きが 1 度変わったときの目の特徴の変化 (2 特徴 x 2 角度)。
    head_jacobian: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0], [0.0, 0.0]])
    mean: list[float] = field(default_factory=lambda: [0.0, 0.0])
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0])
    coef: list[list[float]] = field(default_factory=lambda: [[0.5, 0.5]] + [[0.0, 0.0]] * 5)

    def compensate(self, eye: np.ndarray, head: np.ndarray) -> np.ndarray:
        """頭を動かしたことによる目の特徴のずれを取り除く。

        同じ点を見たまま顔を右へ向けると、瞳は目の中で左へ寄る。
        そのぶんを戻しておけば、顔の向きが多少変わっても推定位置が動かない。
        """
        eye = np.atleast_2d(eye)
        delta = np.atleast_2d(head) - np.asarray(self.head_ref)
        return eye - delta @ np.asarray(self.head_jacobian).T

    def _design(self, eye: np.ndarray, head: np.ndarray) -> np.ndarray:
        z = (self.compensate(eye, head) - np.asarray(self.mean)) / np.asarray(self.scale)
        return poly2(z)

    def fit(
        self,
        eye: np.ndarray,
        head: np.ndarray,
        target: np.ndarray,
        weight: np.ndarray | None = None,
        ridge: float = 1e-3,
    ) -> None:
        compensated = self.compensate(eye, head)
        self.mean = compensated.mean(axis=0).tolist()
        self.scale = np.maximum(compensated.std(axis=0), 1e-6).tolist()
        X = self._design(eye, head)
        w = np.ones(len(X)) if weight is None else np.asarray(weight, dtype=np.float64)
        Xw = X * w[:, None]
        A = X.T @ Xw + ridge * np.eye(X.shape[1])
        b = Xw.T @ np.asarray(target, dtype=np.float64)
        self.coef = np.linalg.solve(A, b).tolist()

    def predict(self, eye: np.ndarray, head: np.ndarray) -> np.ndarray:
        """1 点なら (2,)、複数なら (N, 2) を返す。"""
        out = self._design(eye, head) @ np.asarray(self.coef)
        return out[0] if np.ndim(eye) == 1 else out


@dataclass
class HeadFine:
    """顔の回転量を、カーソルの微調整量に変える。

    right・up は「少し右へ」「少し上へ」向けたときの (yaw, pitch) の変化。
    この 2 本を基底にして回転量を分解するので、符号の向きや軸の混ざり
    （右を向くと少し上も向いてしまう等）を利用者ごとに吸収できる。
    """

    right: list[float] = field(default_factory=lambda: [8.0, 0.0])
    up: list[float] = field(default_factory=lambda: [0.0, 6.0])

    def basis(self) -> np.ndarray:
        """(yaw, pitch) の変化 → 画面上の (右, 下) 方向の量（「少し」を 1 とする）。"""
        M = np.array([self.right, self.up], dtype=np.float64).T  # 列が right, up
        if abs(np.linalg.det(M)) < 1e-3:
            M = np.array([[8.0, 0.0], [0.0, 6.0]])
        inverse = np.linalg.inv(M)
        # 2 行目は「上」の量なので、画面の y（下向き）に合わせて符号を反転する。
        return inverse * np.array([[1.0], [-1.0]])


@dataclass
class WinkThresholds:
    """ウィンク判定の閾値。eye は利用者から見た "right" / "left"。"""

    key: dict[str, str] = field(default_factory=lambda: {"right": "eyeBlinkRight", "left": "eyeBlinkLeft"})
    close: dict[str, float] = field(default_factory=lambda: {"right": 0.5, "left": 0.5})
    # 閉じた目ともう一方の目の差。両目の瞬きをウィンクと取り違えないために使う。
    diff: dict[str, float] = field(default_factory=lambda: {"right": 0.25, "left": 0.25})
    # ここを超えたら閉じ始めとみなし、カーソルを止める。
    freeze: dict[str, float] = field(default_factory=lambda: {"right": 0.35, "left": 0.35})


@dataclass
class Profile:
    gaze: GazeModel = field(default_factory=GazeModel)
    head: HeadFine = field(default_factory=HeadFine)
    wink: WinkThresholds = field(default_factory=WinkThresholds)
    screen: list[int] = field(default_factory=lambda: [0, 0, 1920, 1080])
    # 標本は [eye_x, eye_y, yaw, pitch, target_x, target_y, weight] の並び。
    samples: list[list[float]] = field(default_factory=list)
    adapt: list[list[float]] = field(default_factory=list)
    validation_error_px: float | None = None
    # 同じ点を見続けたときの推定位置の揺れ（共分散、px²）。視線を均す強さに使う。
    gaze_noise: list[list[float]] = field(default_factory=lambda: [[400.0, 0.0], [0.0, 400.0]])
    # 見ている点と推定位置のずれの典型的な大きさ（px）。狙いの部品を探す範囲に使う。
    gaze_bias_px: float = 60.0
    # 画面全体に対応させるカメラ映像の範囲 (x0, y0, x1, y1)。鏡像の正規化座標。無ければ元の handpointer の既定。
    hand_region: list[float] | None = None
    # カーソルの基準の点から、手のいちばん下（たいてい手首）までの高さ（正規化カメラ座標）。
    # 基準の点がこれより映像の下端に近づくと、手首が見切れて手を見失う。
    hand_below: float | None = None
    # 目線を学習したか。手で操作するときは目線を学習せず、ウィンクだけを学習する（gaze は既定のまま）。
    gaze_ready: bool = True
    created: str = ""
    version: int = PROFILE_VERSION

    def refit(self) -> None:
        """キャリブレーションの標本と使用中の標本で視線モデルを当て直す。"""
        rows = np.array(self.samples + self.adapt, dtype=np.float64)
        if len(rows) < 6:
            return
        self.gaze.fit(rows[:, 0:2], rows[:, 2:4], rows[:, 4:6], weight=rows[:, 6])

    def add_adapt_sample(self, eye: np.ndarray, head: np.ndarray, target: np.ndarray) -> None:
        self.adapt.append([*map(float, eye), *map(float, head), *map(float, target), ADAPT_WEIGHT])
        del self.adapt[:-MAX_ADAPT_SAMPLES]
        self.refit()

    def to_screen(self, normalized: np.ndarray) -> np.ndarray:
        x, y, w, h = self.screen
        return np.array([x + normalized[0] * w, y + normalized[1] * h])

    def to_normalized(self, point: np.ndarray) -> np.ndarray:
        x, y, w, h = self.screen
        return np.array([(point[0] - x) / w, (point[1] - y) / h])

    def save(self, path: pathlib.Path = DEFAULT_PROFILE_PATH) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False))
        tmp.replace(path)

    @classmethod
    def load(cls, path: pathlib.Path = DEFAULT_PROFILE_PATH) -> "Profile | None":
        path = pathlib.Path(path)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if data.get("version") != PROFILE_VERSION:
            return None
        return cls(
            gaze=GazeModel(**data["gaze"]),
            head=HeadFine(**data["head"]),
            wink=WinkThresholds(**data["wink"]),
            screen=data["screen"],
            samples=data.get("samples", []),
            adapt=data.get("adapt", []),
            validation_error_px=data.get("validation_error_px"),
            gaze_noise=data.get("gaze_noise", [[400.0, 0.0], [0.0, 400.0]]),
            gaze_bias_px=data.get("gaze_bias_px", 60.0),
            hand_region=data.get("hand_region"),
            hand_below=data.get("hand_below"),
            gaze_ready=data.get("gaze_ready", True),
            created=data.get("created", ""),
        )


# ---- キャリブレーションの標本からの学習 ---------------------------------


def robust_mask(values: np.ndarray, k: float = 2.5) -> np.ndarray:
    """中央値から大きく外れた行を除く。視線が点から外れた瞬間を捨てるのに使う。"""
    values = np.atleast_2d(values)
    median = np.median(values, axis=0)
    mad = np.median(np.abs(values - median), axis=0) + 1e-9
    return np.all(np.abs(values - median) <= k * 1.4826 * mad, axis=1)


def learn_gaze_noise(model: GazeModel, rows: np.ndarray, screen_size: tuple[float, float]) -> tuple[np.ndarray, float]:
    """点ごとの推定位置から、揺れ（共分散）とずれの大きさを測る。

    rows は [eye_x, eye_y, yaw, pitch, target_x, target_y, 点の番号, ...]。
    同じ点の推定の中央値と点との差を「ずれ」、中央値まわりのばらつきを「揺れ」とする。
    """
    size = np.asarray(screen_size, dtype=np.float64)
    jitter, bias = [], []
    for index in np.unique(rows[:, 6]):
        part = rows[rows[:, 6] == index]
        if len(part) < 5:
            continue
        predicted = model.predict(part[:, 0:2], part[:, 2:4]) * size
        center = np.median(predicted, axis=0)
        jitter.append(predicted - center)
        bias.append(float(np.linalg.norm(center - part[0, 4:6] * size)))
    if not jitter:
        return np.diag([400.0, 400.0]), 60.0
    noise = np.cov(np.vstack(jitter).T)
    # 揺れが極端に小さいと見積もると、均さずに揺れをそのまま通してしまう。
    noise = noise + np.eye(2) * 25.0
    return noise, float(np.median(bias))


def fit_hand_region(pointers: np.ndarray, targets: np.ndarray, min_span: float = 0.05):
    """手を止めた位置と、そのとき指していた画面上の点（正規化）から、有効領域を求める。

    軸ごとに 目標 = a・手の位置 + b を当て、目標が 0 と 1 になる手の位置を領域の端にする。
    手の動く範囲が狭すぎる・向きが逆のときは None を返す（学習し直す）。
    """
    pointers = np.asarray(pointers, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(pointers) < 4:
        return None
    region = []
    for axis in range(2):
        if np.ptp(pointers[:, axis]) < min_span * 0.5:
            return None  # ほとんど手を動かしていない
        X = np.column_stack([pointers[:, axis], np.ones(len(pointers))])
        (a, b), *_ = np.linalg.lstsq(X, targets[:, axis], rcond=None)
        if a <= 0:
            return None
        low, high = -b / a, (1.0 - b) / a
        if high - low < min_span:
            return None
        region.append((low, high))
    (x0, x1), (y0, y1) = region
    return [float(x0), float(y0), float(x1), float(y1)]


def widen_region(region, min_height: float, cam_aspect: float, screen_aspect: float):
    """有効領域が狭すぎるときは、中心のまわりに広げる。広げた分だけ感度が下がる。

    学習した範囲が狭いと、同じ手の動きでカーソルが大きく動き、狙わない動きが増える
    （試験で、高さ 0.24 の範囲は元の handpointer の既定 0.55 の約 1.9 倍の感度になった）。
    幅の下限は、高さの下限と同じ感度になる値（画面とカメラの縦横比から決める）。
    """
    x0, y0, x1, y1 = region
    min_width = min_height * screen_aspect / max(cam_aspect, 1e-6)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = max((x1 - x0) / 2, min_width / 2), max((y1 - y0) / 2, min_height / 2)
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def lift_region(region, bottom_limit: float):
    """有効領域の下端が bottom_limit より下なら、大きさを変えずに上へずらす。

    画面の下端に当たる手の高さで手首が映像から見切れると、手を見失って画面の下のほうへ
    カーソルを運べない（Mac の内蔵カメラは下が写りにくい）。上へずらすと、腕は少し上寄りに
    なるが、手がまだ写っている高さで画面のいちばん下まで届く。
    """
    x0, y0, x1, y1 = region
    if y1 <= bottom_limit:
        return tuple(region)
    shift = y1 - bottom_limit
    return (x0, y0 - shift, x1, y1 - shift)


def reshape_region(region, from_aspect: float, to_aspect: float):
    """学習した画面と縦横比が違うディスプレイ向けに、有効領域の幅を縦横比の比だけ変える（高さは保つ）。

    学習した範囲は学習した画面の縦横比に合っている。そのまま横長のディスプレイに対応させると、
    同じ手の動きで横だけ速く動く。
    """
    x0, y0, x1, y1 = region
    cx = (x0 + x1) / 2
    hw = (x1 - x0) / 2 * to_aspect / max(from_aspect, 1e-6)
    return (cx - hw, y0, cx + hw, y1)


def fit_region(region, bounds):
    """有効領域を bounds（カメラ映像のうち、手が見切れずに写る範囲）の中へ収める。

    入らなければ縦横比を保ったまま中心のまわりに縮め、はみ出す側から内へずらす。
    有効領域の端まで手を運ばないと画面の端に届かないので、端が映像の外にあると、手を見失って
    画面の端まで届かない。縮めた分だけ、同じ手の動きでカーソルが速く動く。
    """
    x0, y0, x1, y1 = region
    bx0, by0, bx1, by1 = bounds
    w, h = x1 - x0, y1 - y0
    shrink = min(1.0, (bx1 - bx0) / max(w, 1e-6), (by1 - by0) / max(h, 1e-6))
    w, h = w * shrink, h * shrink
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - w / 2, bx0), bx1 - w)
    top = min(max(cy - h / 2, by0), by1 - h)
    return (left, top, left + w, top + h)


def scale_region(region, speed: float):
    """有効領域を中心のまわりに 1/speed 倍にする。speed が大きいほど、同じ手の動きで大きく動く。"""
    x0, y0, x1, y1 = region
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) / 2 / speed, (y1 - y0) / 2 / speed
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def fit_head_jacobian(eye: np.ndarray, head: np.ndarray) -> np.ndarray:
    """同じ点を見たまま顔を動かした標本から、目の特徴 ≈ c + J・head の J を求める。"""
    X = np.column_stack([np.ones(len(head)), head])
    coef, *_ = np.linalg.lstsq(X, eye, rcond=None)
    return coef[1:].T  # (2 特徴, 2 角度)


def learn_head_fine(neutral: np.ndarray, moves: dict[str, np.ndarray]) -> HeadFine:
    """「少し右へ・左へ・上へ・下へ」の標本から微調整の基底を決める。"""
    base = np.median(neutral, axis=0)
    delta = {name: np.median(values, axis=0) - base for name, values in moves.items()}
    right = (delta["right"] - delta["left"]) / 2.0
    up = (delta["up"] - delta["down"]) / 2.0
    return HeadFine(right=right.tolist(), up=up.tolist())


@dataclass
class WinkReport:
    thresholds: WinkThresholds
    # 開けているときと閉じたときの差。小さいと誤判定しやすい。
    margin: dict[str, float]
    swapped_guess: bool


def learn_winks(
    open_scores: dict[str, np.ndarray],
    wink_scores: dict[str, dict[str, np.ndarray]],
) -> WinkReport:
    """blendshape の分布からウィンクの閾値を決める。

    open_scores[key]            目を開けて画面を見ているときの値
    wink_scores[eye][key]       eye（"right" / "left"）だけを閉じたときの値
    """
    keys = list(open_scores)
    # 閉じた目に対応する blendshape は、閉じたときに最も上がるもの。
    key_for: dict[str, str] = {}
    for eye in ("right", "left"):
        rise = {k: np.median(wink_scores[eye][k]) - np.median(open_scores[k]) for k in keys}
        key_for[eye] = max(rise, key=rise.get)
    swapped_guess = False
    if key_for["right"] == key_for["left"]:
        # 片方のウィンクがうまくできていない。名前どおりの対応に戻す。
        key_for = {"right": "eyeBlinkRight", "left": "eyeBlinkLeft"}
        swapped_guess = True

    close, diff, freeze, margin = {}, {}, {}, {}
    for eye, other in (("right", "left"), ("left", "right")):
        k, ko = key_for[eye], key_for[other]
        opened = float(np.percentile(open_scores[k], 95))
        closed = float(np.median(wink_scores[eye][k]))
        gap = closed - opened
        margin[eye] = gap
        close[eye] = opened + 0.5 * max(gap, 0.1)
        freeze[eye] = opened + 0.25 * max(gap, 0.1)
        # ウィンク中の「閉じた目 - 開けている目」の差。半分を超えればウィンクとみなす。
        wink_diff = float(np.median(wink_scores[eye][k] - wink_scores[eye][ko]))
        diff[eye] = max(0.5 * wink_diff, 0.1)
    return WinkReport(
        thresholds=WinkThresholds(key=key_for, close=close, diff=diff, freeze=freeze),
        margin=margin,
        swapped_guess=swapped_guess,
    )


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
