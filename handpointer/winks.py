"""ウィンクの判定。

  右目だけを閉じる   右クリック
  左目だけを閉じる   左クリック
  両目を 5 秒閉じる  停止 / 開始

普通の瞬きは両目がほぼ同時に閉じるので、「片方だけ閉じている」状態が
min_hold 続いたときに限ってウィンクとみなす。瞬きの途中で片目が 1 フレーム
先に閉じても、その時間では足りない。

両目を閉じている途中や開ける途中は、左右の閉じ方がそろわず片目だけ閉じて
見える瞬間がある。両目を閉じていた直後 both_guard 秒は、ウィンクを受け付けない。
両目を閉じ続けている間に一瞬だけ開きかけても、both_gap 秒以内なら続けて数える。

「両目を閉じている」とみなすのは、閉じる閾値と閉じきった値の中ほど（both_depth）より深く
閉じたときだけにする。細めただけで両目を閉じた扱いにすると、拡大鏡の小さな文字を目を細めて
見ている間、2 回目のウィンクが上の決まりで捨てられ、拡大鏡が閉じられなかった（試験で確かめた）。

ウィンクのあとは、閉じた側の目を開ければ次を受け付ける。両目とも開くまで待つと、
もう一方の目を細めたままの間ずっと受け付けない。

目を閉じ始めると瞳の位置が崩れて視線の推定が飛ぶ。そのため閉じ始めた
時点で frozen を立て、呼び出し側にカーソルを止めさせる。
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import WinkThresholds


@dataclass
class WinkConfig:
    min_hold: float = 0.15
    pause_hold: float = 5.0
    both_gap: float = 0.4
    both_guard: float = 0.35
    both_depth: float = 0.5


@dataclass
class WinkResult:
    frozen: bool = False
    click: str | None = None  # "left" / "right"
    pause_toggle: bool = False
    candidate: str | None = None
    progress: float = 0.0  # ウィンクの保持の進み具合
    both_progress: float = 0.0  # 両目を閉じている時間の、停止・開始までの進み具合


class WinkDetector:
    def __init__(self, thresholds: WinkThresholds, config: WinkConfig | None = None) -> None:
        self.th = thresholds
        self.cfg = config or WinkConfig()
        self._candidate: str | None = None
        self._since = 0.0
        self._both_since: float | None = None
        self._both_last = -1e9
        # 判定を出したあと、閉じた目を開けるまで次を受け付けない。"right" / "left" / "both"。
        self._latched: str | None = None

    def scores(self, blink: dict[str, float]) -> tuple[float, float]:
        return blink.get(self.th.key["right"], 0.0), blink.get(self.th.key["left"], 0.0)

    def update(self, now: float, blink: dict[str, float]) -> WinkResult:
        right, left = self.scores(blink)
        th, cfg = self.th, self.cfg
        closed_r = right > th.close["right"]
        closed_l = left > th.close["left"]
        deep = lambda eye, score: score > th.close[eye] + cfg.both_depth * (1.0 - th.close[eye])
        frozen = right > th.freeze["right"] or left > th.freeze["left"]
        result = WinkResult(frozen=frozen)

        if closed_r and right - left > th.diff["right"]:
            current = "right"
        elif closed_l and left - right > th.diff["left"]:
            current = "left"
        elif deep("right", right) and deep("left", left):
            current = "both"
        else:
            current = None

        # 両目を閉じている時間。一瞬開きかけても途切れさせない。
        if current == "both":
            if self._both_since is None or now - self._both_last > cfg.both_gap:
                self._both_since = now
            self._both_last = now
        elif self._both_since is not None and now - self._both_last > cfg.both_gap:
            self._both_since = None
        both_held = 0.0 if self._both_since is None else now - self._both_since

        if self._latched:
            released = {
                "right": not closed_r,
                "left": not closed_l,
                "both": not closed_r and not closed_l,
            }[self._latched]
            if released:
                self._latched = None
            self._candidate = None
            return result

        if self._both_since is not None:
            result.both_progress = min(both_held / cfg.pause_hold, 1.0)
            if both_held >= cfg.pause_hold:
                result.pause_toggle = True
                self._latched = "both"
                self._both_since = None
                return result

        # 両目を閉じていた直後の片目だけの状態は、閉じ方・開け方のずれとみなす。
        if current in ("right", "left") and now - self._both_last < cfg.both_guard:
            current = None
        if current == "both":
            current = None

        if current != self._candidate:
            self._candidate = current
            self._since = now
        result.candidate = current
        if current is not None:
            held = now - self._since
            result.progress = min(held / cfg.min_hold, 1.0)
            if held >= cfg.min_hold:
                result.click = current
                self._latched = current
        return result
