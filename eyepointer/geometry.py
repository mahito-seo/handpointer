"""2 次元ベクトルの補助関数。

MediaPipe の landmark は x を画像幅、y を画像高さでそれぞれ正規化するため、
そのまま距離を測ると横長の画像では x 方向が縮んで見える。
このモジュールが扱う座標は「アスペクト補正済み」（x に width/height を掛けた値）
であることを前提とし、距離・角度が等方的になるようにしている。
"""

from __future__ import annotations

import math

import numpy as np


def aspect_correct(xy: np.ndarray, aspect: float) -> np.ndarray:
    """正規化座標の x にアスペクト比を掛け、距離が等方的になる空間へ移す。"""
    out = np.array(xy, dtype=np.float64, copy=True)
    out[..., 0] *= aspect
    return out


def dist(a: np.ndarray, b: np.ndarray) -> float:
    """2 点間のユークリッド距離。"""
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def polyline_length(points: np.ndarray) -> float:
    """折れ線の全長。"""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def point_to_segment(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """点と線分 ab の最短距離。次元には依存しない。"""
    p = np.asarray(point, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    length = float(ab @ ab)
    if length < 1e-18:
        return float(np.linalg.norm(p - a))
    t = clamp(float((p - a) @ ab) / length, 0.0, 1.0)
    return float(np.linalg.norm(p - (a + ab * t)))


def unit(vec: np.ndarray) -> np.ndarray:
    """単位ベクトル。長さ 0 のときは零ベクトルを返す。"""
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros_like(v)
    return v / n


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """2 ベクトルのなす角（度）。どちらかが零ベクトルなら 0 を返す。"""
    ua, ub = unit(a), unit(b)
    if not ua.any() or not ub.any():
        return 0.0
    cos = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def rotate(points: np.ndarray, radians: float, origin=(0.0, 0.0)) -> np.ndarray:
    """点群を origin 中心に回転させる。"""
    pts = np.asarray(points, dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)
    c, s = math.cos(radians), math.sin(radians)
    rot = np.array([[c, -s], [s, c]])
    return (pts - o) @ rot.T + o


def clamp(value: float, low: float, high: float) -> float:
    """value を [low, high] に収める。"""
    return low if value < low else high if value > high else value
