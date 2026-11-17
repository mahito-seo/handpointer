"""合成ランドマークの生成。

カメラ無しでの動作確認（--source synthetic）とテストに使う。簡易的な手のモデルから
21 点の landmark を組み立てる。手のひらの比率と指の関節長は実際の手の
概略値を使い、指の曲げ具合 curl (0=まっすぐ, 1=完全に握る) で姿勢を作る。

座標はまず等方的な空間（アスペクト補正後の空間）で構築し、最後に x を
aspect で割って正規化座標へ戻す。こうすると Hand 側でアスペクト補正を
掛け直したときに、意図した幾何がそのまま復元される。
"""

from __future__ import annotations

import math

import numpy as np

from . import hand as H
from .geometry import rotate, unit

# 手のひら長（手首→中指 MCP）を 1.0 とした相対座標。
# 画像座標に合わせて y は下向きなので、指先側が負になる。
_PALM = {
    H.WRIST: (0.00, 0.00),
    H.THUMB_CMC: (-0.22, -0.20),
    H.INDEX_MCP: (-0.30, -0.92),
    H.MIDDLE_MCP: (-0.05, -1.00),
    H.RING_MCP: (0.18, -0.96),
    H.PINKY_MCP: (0.38, -0.84),
}

# 指の関節長（手のひら長を 1.0 とした相対値）。
_SEGMENTS = {
    "index": (0.42, 0.25, 0.20),
    "middle": (0.46, 0.28, 0.20),
    "ring": (0.42, 0.26, 0.19),
    "pinky": (0.32, 0.20, 0.17),
    "thumb": (0.35, 0.25, 0.22),
}

# 手のひら長（手首→中指 MCP）の実寸。world landmark をメートルで作るのに使う。
_PALM_LENGTH_M = 0.095

# curl=1.0 のときに各関節が曲がる角度（度）。
_CURL_ANGLES = (80.0, 95.0, 75.0)

_THUMB_LENGTH = sum(_SEGMENTS["thumb"])
# 親指の各関節が根元から先端までの何割の位置にあるか。
_THUMB_T = (
    0.0,
    _SEGMENTS["thumb"][0] / _THUMB_LENGTH,
    (_SEGMENTS["thumb"][0] + _SEGMENTS["thumb"][1]) / _THUMB_LENGTH,
    1.0,
)


def _finger_points(mcp: np.ndarray, base_dir: np.ndarray, segments, curl: float) -> np.ndarray:
    """MCP から順に関節を並べる。curl の分だけ各関節を手のひら側へ折る。"""
    pts = [np.asarray(mcp, dtype=np.float64)]
    direction = unit(base_dir)
    for length, angle in zip(segments, _CURL_ANGLES):
        rad = math.radians(angle * curl)
        direction = rotate(direction[None, :], rad)[0]
        pts.append(pts[-1] + direction * length)
    return np.array(pts)


def _bezier(p0, p1, p2, t):
    """2 次ベジエ曲線上の点。"""
    t = np.asarray(t, dtype=np.float64).reshape(-1, 1)
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def _thumb_points(cmc: np.ndarray, tip: np.ndarray, palm_center: np.ndarray) -> np.ndarray:
    """CMC から tip までを、親指の長さに見合う膨らみを持つ曲線でつなぐ。

    直線距離が親指の全長より短いぶんを、垂直方向の膨らみ h で吸収する。
    h は曲線長が全長に一致するよう二分探索で決める。
    膨らむ向きは手のひらから遠ざかる側を選ぶ（親指は手の外側へ張り出す）。
    """
    cmc = np.asarray(cmc, dtype=np.float64)
    tip = np.asarray(tip, dtype=np.float64)
    chord = tip - cmc
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-9:
        chord, chord_len = np.array([0.0, 1.0]), 1.0
    perp = np.array([-chord[1], chord[0]]) / chord_len
    midpoint = cmc + chord / 2
    if float(np.dot(perp, midpoint - np.asarray(palm_center, dtype=np.float64))) < 0:
        perp = -perp
    target = max(_THUMB_LENGTH, chord_len * 1.001)

    lo, hi = 0.0, 2.0
    for _ in range(40):
        h = (lo + hi) / 2
        ctrl = cmc + chord / 2 + perp * h
        dense = _bezier(cmc, ctrl, tip, np.linspace(0, 1, 128))
        length = float(np.linalg.norm(np.diff(dense, axis=0), axis=1).sum())
        if length < target:
            lo = h
        else:
            hi = h
    ctrl = cmc + chord / 2 + perp * (lo + hi) / 2
    return _bezier(cmc, ctrl, tip, np.array(_THUMB_T))


def make_hand(
    curls: dict[str, float] | None = None,
    spreads: dict[str, float] | None = None,
    thumb_curl: float = 0.35,
    pinch: tuple[str, float] | None = None,
    rotation_deg: float = 0.0,
    tilt_deg: float = 0.0,
    tilt_axis_deg: float = 0.0,
    mirror: bool = False,
    scale: float = 0.30,
    center: tuple[float, float] = (0.5, 0.5),
    aspect: float = 4 / 3,
    handedness: str = "Right",
    noise: float = 0.0,
    seed: int = 0,
    with_world: bool = False,
    use_world: bool | None = None,
) -> H.Hand:
    """合成した Hand を返す。

    curls    : 指ごとの曲げ具合 0..1（既定は 0 = まっすぐ）
    spreads  : 指ごとの開き角（度）。指の基準方向に加算する
    pinch    : (指名, 比率) を渡すと、親指の先をその指の先から
               palm_size * 比率 の距離に置く。3 つめに 0..1 を足すと、
               当てる位置を末節（DIP→TIP）上で選べる（1 が先端）
    scale    : 手のひら長を正規化座標でいくらにするか
    rotation : 画面内の回転（度）
    tilt     : カメラ正面から手をどれだけ倒すか（度）。倒した向きに縮んで写る
    tilt_axis: 倒す軸の向き（度）。0 で縦軸まわり（横向きに倒す）
    mirror   : 左右を反転した手（もう一方の手）を作る
    noise    : landmark に加える正規乱数の標準偏差（palm_size 比）
    with_world: 立体座標（world landmark）も付ける
    use_world : つまみ判定に立体座標を使う（既定は with_world と同じ）
    """
    curls = {**{f: 0.0 for f in H.LONG_FINGERS}, **(curls or {})}
    spreads = {**{f: 0.0 for f in H.LONG_FINGERS}, **(spreads or {})}

    pts = np.zeros((H.NUM_LANDMARKS, 2), dtype=np.float64)
    for idx, xy in _PALM.items():
        pts[idx] = xy

    wrist = pts[H.WRIST]
    for finger in H.LONG_FINGERS:
        mcp_idx = H.FINGER_CHAINS[finger][0]
        mcp = pts[mcp_idx]
        base = unit(mcp - wrist)
        base = rotate(base[None, :], math.radians(spreads[finger]))[0]
        chain = _finger_points(mcp, base, _SEGMENTS[finger], curls[finger])
        for slot, idx in enumerate(H.FINGER_CHAINS[finger]):
            pts[idx] = chain[slot]

    # 親指の先端位置を決める。pinch 指定があれば対象指の先端の近くへ置く。
    palm_pts = pts[list(H._PALM_POINTS)]
    palm_center = palm_pts.mean(axis=0)
    # Hand.palm_size と同じ求め方にする。ずれると pinch で指定した比率が合わない。
    palm_size = (
        max(float(np.linalg.norm(pts[a] - pts[b])) for a, b in H._PALM_PAIRS)
        * H._PALM_SIZE_SCALE
    )
    if pinch is not None:
        finger, ratio, *rest = pinch
        along = rest[0] if rest else 1.0
        chain = H.FINGER_CHAINS[finger]
        target_tip = pts[chain[-2]] + (pts[chain[-1]] - pts[chain[-2]]) * along
        away = unit(target_tip - palm_center)
        if not away.any():
            away = np.array([0.0, 1.0])
        thumb_tip = target_tip + away * (ratio * palm_size)
    else:
        base = unit(pts[H.THUMB_CMC] - wrist)
        base = rotate(base[None, :], math.radians(-25.0))[0]
        chain = _finger_points(pts[H.THUMB_CMC], base, _SEGMENTS["thumb"], thumb_curl)
        thumb_tip = chain[-1]
    thumb = _thumb_points(pts[H.THUMB_CMC], thumb_tip, palm_center)
    for slot, idx in enumerate(H.FINGER_CHAINS["thumb"]):
        pts[idx] = thumb[slot]

    # 手のひらの中心を原点に置いてから、傾け・回転・拡大・平行移動する。
    pts = pts - palm_center
    if mirror:
        pts[:, 0] *= -1.0
    # world landmark は倒す前の平面モデルを立体で回した点。映像上の座標は
    # これを正射影したものになるので、両者の関係が実際と同じになる。
    world = np.hstack([pts, np.zeros((H.NUM_LANDMARKS, 1))])
    if tilt_deg:
        axis = math.radians(tilt_axis_deg)
        theta = math.radians(tilt_deg)
        world[:, :2] = rotate(world[:, :2], -axis)
        x = world[:, 0].copy()
        world[:, 0] = x * math.cos(theta)
        world[:, 2] = -x * math.sin(theta)
        world[:, :2] = rotate(world[:, :2], axis)
    world[:, :2] = rotate(world[:, :2], math.radians(rotation_deg))
    world *= _PALM_LENGTH_M
    if tilt_deg:
        # カメラから見て手を倒すと、倒した向きに cos だけ縮んで写る。
        # 平面を正射影したときの見え方をそのまま作っている。
        axis = math.radians(tilt_axis_deg)
        pts = rotate(pts, -axis)
        pts[:, 0] *= math.cos(math.radians(tilt_deg))
        pts = rotate(pts, axis)
    pts = rotate(pts, math.radians(rotation_deg))
    pts = pts * scale
    if noise > 0:
        rng = np.random.RandomState(seed)
        pts = pts + rng.normal(0.0, noise * scale * palm_size, pts.shape)
    cx, cy = center
    pts = pts + np.array([cx * aspect, cy])

    pts[:, 0] /= aspect  # 正規化座標へ戻す
    return H.Hand(
        pts,
        aspect=aspect,
        world_raw=world if with_world else None,
        use_world=with_world if use_world is None else use_world,
        handedness=handedness,
        score=1.0,
    )


# ---- 代表的な姿勢 -------------------------------------------------------


def peace(**kw) -> H.Hand:
    """ピース。人差し指と中指を伸ばして開き、薬指と小指を握る。"""
    kw.setdefault("curls", {"index": 0.0, "middle": 0.0, "ring": 1.0, "pinky": 1.0})
    kw.setdefault("spreads", {"index": -14.0, "middle": 10.0})
    kw.setdefault("thumb_curl", 0.75)
    return make_hand(**kw)


def peace_tight(**kw) -> H.Hand:
    """2 本指を伸ばすが開かない形。ピースとして誤検出してはいけない。"""
    kw.setdefault("curls", {"index": 0.0, "middle": 0.0, "ring": 1.0, "pinky": 1.0})
    kw.setdefault("spreads", {"index": 12.0, "middle": -4.0})
    kw.setdefault("thumb_curl", 0.75)
    return make_hand(**kw)


def fist(**kw) -> H.Hand:
    """グー。"""
    kw.setdefault("curls", {f: 1.0 for f in H.LONG_FINGERS})
    kw.setdefault("thumb_curl", 0.9)
    return make_hand(**kw)


def open_palm(**kw) -> H.Hand:
    """パー。"""
    kw.setdefault("curls", {f: 0.0 for f in H.LONG_FINGERS})
    kw.setdefault("spreads", {"index": -12.0, "middle": -2.0, "ring": 10.0, "pinky": 18.0})
    kw.setdefault("thumb_curl", 0.1)
    return make_hand(**kw)


def pointing(**kw) -> H.Hand:
    """人差し指だけ伸ばす。"""
    kw.setdefault("curls", {"index": 0.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0})
    kw.setdefault("thumb_curl", 0.8)
    return make_hand(**kw)


def relaxed(**kw) -> H.Hand:
    """軽く指を曲げた自然な状態。ポインタ操作中の待機姿勢。"""
    kw.setdefault("curls", {"index": 0.25, "middle": 0.25, "ring": 0.3, "pinky": 0.35})
    kw.setdefault("thumb_curl", 0.3)
    return make_hand(**kw)


def call(**kw) -> H.Hand:
    """電話の手つき。親指と小指を立て、他の 3 本を畳む。音声入力に使う。"""
    kw.setdefault("curls", {"index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 0.0})
    kw.setdefault("spreads", {"pinky": 18.0})
    kw.setdefault("thumb_curl", 0.0)
    return make_hand(**kw)


def pinch(finger: str = "index", ratio: float = 0.15, along: float = 1.0, **kw) -> H.Hand:
    """親指と指定した指をつまむ。ratio は palm_size 比の隙間。

    along で当てる位置を選ぶ。1 が指の先、0 で末節の根元（指の側面に
    親指の腹を当てる当て方）。
    """
    curls = {"index": 0.55, "middle": 0.3, "ring": 0.35, "pinky": 0.4}
    curls[finger] = 0.55
    kw.setdefault("curls", curls)
    kw.setdefault("pinch", (finger, ratio, along))
    return make_hand(**kw)
