"""MediaPipe の 21 点 landmark に意味を与え、姿勢判定に使う特徴量を計算する。

landmark の並びは MediaPipe Hands の定義に従う。

        8   12  16  20        <- TIP
        7   11  15  19
        6   10  14  18
    4   5    9  13  17        <- MCP
    3
    2
    1
        0                     <- WRIST
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import geometry as geo

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

NUM_LANDMARKS = 21

# 指ごとの landmark 連鎖（根元 → 先端）。
FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
LONG_FINGERS = ("index", "middle", "ring", "pinky")

# 手のひらの中心と大きさを求めるのに使う landmark。
_PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

# 手のひらの中で最も離れた 2 点の組み合わせ。
_PALM_PAIRS = tuple(
    (a, b)
    for index, a in enumerate(_PALM_POINTS)
    for b in _PALM_POINTS[index + 1 :]
)

# 最大距離を、従来の平均方式と同じ目盛りに合わせるための係数。
# 閾値をそのまま使えるようにするためのもので、手の形の比率から決まる定数。
_PALM_SIZE_SCALE = 0.909

# プレビュー描画用の骨格接続。
CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class Hand:
    """1 フレーム分の手の姿勢。

    座標系が 3 つあるので区別する。

    xy_raw : 表示とポインタ変換に使う正規化座標（左右反転を適用済み、概ね 0..1）
    xy     : xy_raw の x にアスペクト比を掛けた、距離が等方的になる 2 次元座標
    pts    : 特徴量計算に使う座標。use_depth が False なら xy と同じ、
             True なら z を加えた 3 次元座標

    指の伸び具合は本来 3 次元の量で、手をカメラの正面に向けると 2 次元投影では
    指が短く写って「曲げている」と誤判定しうる。use_depth を有効にすると
    MediaPipe の相対 z を加えてこれを緩和できる。ただし z は x, y より精度が低く
    値が揺れやすいため、既定は 2 次元にしている。
    TODO: use_depth の効果は未検証。テストで使う合成モデルが平面のため、
          2 次元と同じ結果しか出ない。実際の手を正面に向けた状態で
          誤判定がどれだけ減るかを測ったうえで、既定値を決め直す。
    幾何の補助関数はいずれも次元に依存しないため、判定ロジックは共通で動く。
    """

    xy_raw: np.ndarray
    aspect: float
    z_raw: np.ndarray | None = None
    world_raw: np.ndarray | None = None
    handedness: str = "Unknown"
    score: float = 0.0
    use_depth: bool = False
    use_world: bool = False
    xy: np.ndarray = field(init=False)
    pts: np.ndarray = field(init=False)
    world: np.ndarray | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.xy_raw = np.asarray(self.xy_raw, dtype=np.float64).reshape(NUM_LANDMARKS, 2)
        self.xy = geo.aspect_correct(self.xy_raw, self.aspect)
        if self.use_depth and self.z_raw is not None:
            z = np.asarray(self.z_raw, dtype=np.float64).reshape(NUM_LANDMARKS, 1)
            self.pts = np.hstack([self.xy, z])
        else:
            self.pts = self.xy
        if self.world_raw is not None:
            self.world = np.asarray(self.world_raw, dtype=np.float64).reshape(NUM_LANDMARKS, 3)

    # ---- 大きさ・位置 -------------------------------------------------

    @property
    def palm_size(self) -> float:
        """手のひらの代表長。すべての比率をこの値で割ってスケール不変にする。

        手のひらの 5 点のうち最も離れた 2 点の距離を使う。平均を取ると、
        手をカメラ正面から倒したときに縮んだ向きの成分まで混ざり、
        代表長が実際より小さく出る。そうなるとすべての比率が大きく出て、
        つまんでもクリックにならないといったことが起きる。
        最も離れた 2 点なら、倒した向きと直交する成分が残りやすい。

        横向きに 70 度倒しても値は変わらず、前後に 70 度倒した場合でも
        平均方式の 0.51 に対して 0.68 を保つ（正面を 1.00 としたとき）。
        """
        spans = [geo.dist(self.pts[a], self.pts[b]) for a, b in _PALM_PAIRS]
        return max(max(spans) * _PALM_SIZE_SCALE, 1e-6)

    @property
    def palm_center(self) -> np.ndarray:
        """手のひらの中心（特徴量空間）。"""
        return self.pts[list(_PALM_POINTS)].mean(axis=0)

    @property
    def palm_center_raw(self) -> np.ndarray:
        """手のひらの中心（正規化座標）。ポインタ位置の基準に使う。"""
        return self.xy_raw[list(_PALM_POINTS)].mean(axis=0)

    def point_raw(self, source: str) -> np.ndarray:
        """ポインタの基準点を正規化座標で返す。

        既定の pinch は親指と人差し指の先の中点。つまむ位置そのものなので、
        狙った場所を正確にクリックしやすい。2 本の指は互いに近づきながら
        触れるため、中点は動きが小さく、つまむ瞬間にカーソルがぶれない。

        palm は手のひらの中心。指の動きの影響をまったく受けないが、
        クリックしたい場所と手の絵の対応が分かりにくい。
        index_tip は直感的だが、つまむ過程で位置が動く。
        """
        if source == "index_tip":
            return self.xy_raw[INDEX_TIP]
        if source == "wrist":
            return self.xy_raw[WRIST]
        if source == "palm":
            return self.palm_center_raw
        return self.pinch_point_raw()

    def pinch_point_raw(self, bias: float = 0.4) -> np.ndarray:
        """親指と人差し指の先を結ぶ線上の点。正規化座標。

        bias が 0 で親指の先、1 で人差し指の先、0.5 でちょうど中点。
        """
        return self.xy_raw[THUMB_TIP] * (1.0 - bias) + self.xy_raw[INDEX_TIP] * bias

    def pinch_point(self, bias: float = 0.4) -> np.ndarray:
        """pinch_point_raw と同じ点を、距離が等方的な座標で返す。"""
        return self.xy[THUMB_TIP] * (1.0 - bias) + self.xy[INDEX_TIP] * bias

    # ---- 指の状態 -----------------------------------------------------

    def straightness(self, finger: str) -> float:
        """指の伸び具合。まっすぐで 1.0 に近づき、握ると小さくなる。

        根元から先端までの直線距離を、関節をたどった折れ線の全長で割った値。
        長さで正規化されるため、手の大きさにも画面内の回転にも依存しない。
        """
        chain = FINGER_CHAINS[finger]
        pts = self.pts[list(chain)]
        path = geo.polyline_length(pts)
        if path < 1e-9:
            return 0.0
        return geo.dist(pts[0], pts[-1]) / path

    def finger_direction(self, finger: str) -> np.ndarray:
        """指の根元から先端へ向かう単位ベクトル。"""
        chain = FINGER_CHAINS[finger]
        return geo.unit(self.pts[chain[-1]] - self.pts[chain[0]])

    def tip(self, finger: str) -> np.ndarray:
        """指先の座標（特徴量空間）。"""
        return self.pts[FINGER_CHAINS[finger][-1]]

    def spread_deg(self, finger_a: str, finger_b: str) -> float:
        """2 本の指が開いている角度（度）。"""
        return geo.angle_deg(self.finger_direction(finger_a), self.finger_direction(finger_b))

    def pinch_ratio(self, finger: str) -> float:
        """親指の先とその指の先の距離を、手のひらの大きさで割った値。

        つまむと 0 に近づく。手の大きさやカメラからの距離に依存しない。
        姿勢の分類（親指が離れているか）に使う。
        """
        return geo.dist(self.pts[THUMB_TIP], self.tip(finger)) / self.palm_size

    def _contact(self, pts: np.ndarray, size: float, finger: str) -> float:
        """親指の先と、その指の末節（DIP→TIP）との最短距離を size で割った値。

        指先どうしの距離では測れない。親指の腹を指の先ではなく側面に当てる
        当て方だと、触れていても指先どうしは離れたままになる。合成モデルでの
        実測で、同じ 0.10 の隙間でも指先どうしは 0.10〜0.27 まで動くのに対し、
        この測り方なら 0.10〜0.11 に収まる。

        親指の先が指の先より外にあるときは、指先どうしの距離と一致する。
        つまり、この測り方に変えても値が大きくなることはない。
        """
        chain = FINGER_CHAINS[finger]
        return geo.point_to_segment(pts[THUMB_TIP], pts[chain[-2]], pts[chain[-1]]) / size

    def pinch_contact(self, finger: str) -> float:
        """つまみ判定に使う、映像の形での指先の隔たり。"""
        return self._contact(self.pts, self.palm_size, finger)

    # ---- 立体座標での指先間距離 ---------------------------------------
    #
    # world landmark は手を中心に置いたメートル単位の立体座標で、写り方に
    # 依らない。ただし奥行きは推定値で、指先どうしが触れている姿勢では
    # 実測で 7.6 cm 離れていると出ることがあった（映像では触れている）。
    # 既定では使わず、--pinch-3d で切り替える。--check には両方を出す。

    @property
    def palm_size_world(self) -> float | None:
        """手のひらの代表長（メートル）。world landmark が無ければ None。"""
        if self.world is None:
            return None
        spans = [geo.dist(self.world[a], self.world[b]) for a, b in _PALM_PAIRS]
        return max(max(spans) * _PALM_SIZE_SCALE, 1e-6)

    @property
    def palm_center_world(self) -> np.ndarray | None:
        """手のひらの中心（立体座標）。"""
        if self.world is None:
            return None
        return self.world[list(_PALM_POINTS)].mean(axis=0)

    def pinch_distance(self, finger: str) -> float | None:
        """親指の先とその指の末節との最短距離（メートル）。無ければ None。"""
        if self.world is None:
            return None
        chain = FINGER_CHAINS[finger]
        return geo.point_to_segment(
            self.world[THUMB_TIP], self.world[chain[-2]], self.world[chain[-1]]
        )

    def pinch_solid(self, finger: str) -> float | None:
        """立体座標で測った指先の隔たり（手のひら比）。無ければ None。"""
        if self.world is None:
            return None
        return self._contact(self.world, self.palm_size_world, finger)

    def pinch_gap(self, finger: str) -> float:
        """つまみ判定に使う指先の隔たり。"""
        solid = self.pinch_solid(finger) if self.use_world else None
        return self.pinch_contact(finger) if solid is None else solid

    def tip_to_palm_ratio(self, finger: str) -> float:
        """指先が手のひらの中心にどれだけ近いか。握ると小さくなる。"""
        return geo.dist(self.tip(finger), self.palm_center) / self.palm_size

    def straightness_all(self) -> dict[str, float]:
        """全指の伸び具合。デバッグ表示に使う。"""
        return {f: self.straightness(f) for f in FINGERS}
