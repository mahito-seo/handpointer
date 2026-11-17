"""カメラ内の手の位置を画面座標へ変換する。

Meta Quest と同じく絶対座標での対応にしている。手を向けた先にポインタが
あるほうが予測しやすく、相対移動のように「机の端まで来たら持ち上げて戻す」
操作が要らない。

フレーム全体を画面全体に対応させると、画面の四隅を指すのに腕を大きく振る
必要がある。そこでフレーム中央の一部（有効領域）だけを画面全体に対応させる。
有効領域の縦横比は画面の縦横比に合わせて決めるため、手を斜めに動かしたときの
ポインタの動きが横と縦で歪まない。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import clamp


@dataclass
class Mapper:
    """有効領域（正規化カメラ座標）を画面矩形へ線形に対応させる。"""

    region: tuple[float, float, float, float]
    screen_w: int
    screen_h: int
    screen_x: int = 0
    screen_y: int = 0
    # 有効領域のずらし量（正規化カメラ座標）。スクロールなどでポインタを
    # 止めている間に手が動いた分をここで吸収し、再開時に飛ばないようにする。
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    # 有効領域が画角の外へはみ出してよい割合（領域の大きさに対する比）。
    # 画角の中に収める制約にすると、スクロールのように大きく動かしたときに
    # ずらしきれず、そこでカーソルが飛ぶ。はみ出した側は一時的に指しにくく
    # なるが、手を速く動かしている間に少しずつ元へ戻る。
    outside_allow: float = 0.8

    @classmethod
    def auto(
        cls,
        cam_aspect: float,
        screen_w: int,
        screen_h: int,
        coverage: float = 0.55,
        center: tuple[float, float] = (0.5, 0.5),
        screen_x: int = 0,
        screen_y: int = 0,
    ) -> "Mapper":
        """画面の縦横比に合わせた有効領域を自動で決める。

        coverage はフレームの高さに対する有効領域の高さの比。
        """
        screen_aspect = screen_w / max(screen_h, 1)
        height = clamp(coverage, 0.05, 1.0)
        # 有効領域の幅は、アスペクト補正後の空間で height * screen_aspect になるようにする。
        width = clamp(height * screen_aspect / max(cam_aspect, 1e-6), 0.05, 1.0)
        cx, cy = center
        x0 = clamp(cx - width / 2, 0.0, 1.0)
        y0 = clamp(cy - height / 2, 0.0, 1.0)
        return cls(
            region=(x0, y0, min(x0 + width, 1.0), min(y0 + height, 1.0)),
            screen_w=screen_w,
            screen_h=screen_h,
            screen_x=screen_x,
            screen_y=screen_y,
        )

    def to_screen(self, point, clamp_to_screen: bool = True) -> np.ndarray:
        """正規化カメラ座標を画面ピクセルへ変換する。

        既定では領域の外に出た手を画面の端に張り付ける。ポインタを画面内に
        留めるにはこれでよいが、スクロールのように移動量そのものを使う用途では
        端に張り付いた瞬間に差分が 0 になり、動かしているのに止まってしまう。
        その場合は clamp_to_screen を落とし、画面の外へはみ出す値を受け取る。
        """
        x0, y0, x1, y1 = self.region
        px = (float(point[0]) - x0 - float(self.offset[0])) / max(x1 - x0, 1e-6)
        py = (float(point[1]) - y0 - float(self.offset[1])) / max(y1 - y0, 1e-6)
        if clamp_to_screen:
            px, py = clamp(px, 0.0, 1.0), clamp(py, 0.0, 1.0)
        return np.array(
            [
                self.screen_x + px * (self.screen_w - 1),
                self.screen_y + py * (self.screen_h - 1),
            ],
            dtype=np.float64,
        )

    def rebase(self, point, target_screen) -> None:
        """いまの手の位置が target_screen を指すように、有効領域をずらす。

        グーでスクロールしている間はポインタを止めている。そのまま解除すると、
        止めている間に動かした分だけポインタが飛ぶ。ここで領域をずらしておくと、
        握った位置と離した位置でポインタが同じ場所に留まる。

        ずらし量は、有効領域の一部が画角の外へ出るところまで許す。画角の中に
        収める制約にすると、スクロールのように大きく動かしたときにずらしきれず、
        そこでカーソルが飛ぶ。はみ出した側は一時的に指しにくくなるが、
        手を速く動かしている間に少しずつ元へ戻る。
        """
        x0, y0, x1, y1 = self.region
        rel_x = (float(target_screen[0]) - self.screen_x) / max(self.screen_w - 1, 1)
        rel_y = (float(target_screen[1]) - self.screen_y) / max(self.screen_h - 1, 1)
        shift_x = float(point[0]) - x0 - rel_x * (x1 - x0)
        shift_y = float(point[1]) - y0 - rel_y * (y1 - y0)
        slack_x = (x1 - x0) * self.outside_allow
        slack_y = (y1 - y0) * self.outside_allow
        self.offset[0] = clamp(shift_x, -x0 - slack_x, 1.0 - x1 + slack_x)
        self.offset[1] = clamp(shift_y, -y0 - slack_y, 1.0 - y1 + slack_y)

    def safe_offset(self) -> np.ndarray:
        """有効領域が画角の中に収まる範囲に丸めたずらし量。

        ここに収まっている限り、手を画角いっぱいに動かせば画面の隅まで届く。
        これを超えた分は、届かない側ができるので一時的なものとして扱う。
        """
        x0, y0, x1, y1 = self.region
        return np.array(
            [
                clamp(float(self.offset[0]), -x0, 1.0 - x1),
                clamp(float(self.offset[1]), -y0, 1.0 - y1),
            ],
            dtype=np.float64,
        )

    def relax_offset(self, keep: float) -> None:
        """はみ出している分だけを少しずつ戻す。

        画角の中に収まっている分はそのまま残す。全部を 0 へ戻すと、
        止めた位置に合わせたばかりのずらしまで削れてカーソルがずれる。
        """
        safe = self.safe_offset()
        self.offset[:] = safe + (self.offset - safe) * keep

    def absorb_axis(self, axis: int, amount: float) -> float:
        """ずらし量を 0 へ向けて amount だけ減らす。減らせた量を返す。

        スクロールで手を上げると、有効領域を同じだけ上へずらしてカーソルを
        止めた位置に留める。この状態で腕を元の高さへ戻すと、戻した分だけ
        カーソルが下へ動く。戻す動きの分をここで吸収して打ち消す。
        0 を通り越さない。
        """
        debt = float(self.offset[axis])
        if debt == 0.0 or amount <= 0.0:
            return 0.0
        taken = min(amount, abs(debt))
        self.offset[axis] += taken if debt < 0.0 else -taken
        return taken

    def reset_offset(self) -> None:
        """ずらし量を捨てて、本来の対応に戻す。"""
        self.offset[:] = 0.0

    def screen_scale(self) -> float:
        """有効領域 1 に対する画面ピクセル数。速度換算に使う。"""
        x0, y0, x1, y1 = self.region
        return float(
            np.hypot(self.screen_w / max(x1 - x0, 1e-6), self.screen_h / max(y1 - y0, 1e-6))
        )
