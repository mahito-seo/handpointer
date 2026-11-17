"""OpenCV の画像に日本語を描く。

cv2.putText は ASCII しか描けないため、Pillow で文字だけの小さな画像を作って
重ねる。同じ文字列は使い回す。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = (
    "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/ヒラギノ丸ゴ ProN W4.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/meiryo.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)


@lru_cache(maxsize=16)
def _font(size: int):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


@lru_cache(maxsize=256)
def _render(text: str, size: int, color: tuple[int, int, int]) -> np.ndarray:
    """文字を RGBA の画像にする。color は BGR。"""
    font = _font(size)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("RGBA", (max(1, right - left), max(1, bottom - top + size // 4)), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=(color[2], color[1], color[0], 255))
    return np.asarray(image)


def text_width(text: str, size: int = 32) -> int:
    """描いたときの文字の幅（px）。"""
    return int(_render(text, int(size), (255, 255, 255)).shape[1]) if text else 0


def put_text(img: np.ndarray, text: str, center: tuple[float, float], size: int = 32, color=(240, 240, 240)) -> None:
    """center を中心に文字を描く。"""
    if not text:
        return
    glyph = _render(text, int(size), tuple(int(c) for c in color))
    h, w = glyph.shape[:2]
    x0, y0 = int(center[0] - w / 2), int(center[1] - h / 2)
    x1, y1 = x0 + w, y0 + h
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    if cx1 <= cx0 or cy1 <= cy0:
        return
    part = glyph[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
    alpha = part[..., 3:4].astype(np.float32) / 255.0
    roi = img[cy0:cy1, cx0:cx1]
    roi[:] = (part[..., 2::-1] * alpha + roi * (1.0 - alpha)).astype(np.uint8)


def put_lines(img: np.ndarray, lines: list[str], center: tuple[float, float], size: int = 30, gap: float = 1.6, color=(240, 240, 240)) -> None:
    """複数行を縦に並べて描く。"""
    top = center[1] - (len(lines) - 1) * size * gap / 2
    for index, line in enumerate(lines):
        put_text(img, line, (center[0], top + index * size * gap), size, color)
