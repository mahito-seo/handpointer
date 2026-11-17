"""初回起動時の学習（キャリブレーション）。

全画面に点や指示を出し、利用者の目と顔の動きを記録して Profile を作る。

  1. 視線   画面の 13 か所に出る点を順に見る
  2. 頭     中央の点を見たまま、顔を少し右・左・上・下へ向ける
  3. 目     右目だけ・左目だけを閉じる
  4. 確認   別の 4 か所を見て、推定の誤差を測る
  5. 手     手を楽な位置に置き、画面の 9 か所を指すつもりで手を動かして止める。
            止めた位置から、カメラ映像のどの範囲を画面全体に対応させるかを決める。
            決めた範囲で手に付いてくる点を出し、端まで届くかを確かめてもらう

手で操作するとき（gaze=False）は目線を使わないので、1・2・4 を飛ばす。3 の前に両目を開けて
画面を見てもらい、開いているときの値を取る（目線の段階で取っていた値の代わり）。

点が出た直後は視線が移動中なので、最初の APPEAR_SEC は記録しない。

画面がいま利用者に何を求めているかを cue に入れておく。自動試験では、
仮想の利用者がこれを見て視線・顔・まぶたを動かす。
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from .face import BLINK_KEYS, FaceObservation, FaceTracker
from .model import (
    GazeModel,
    Profile,
    fit_hand_region,
    fit_head_jacobian,
    learn_gaze_noise,
    learn_head_fine,
    learn_winks,
    now_text,
    robust_mask,
)
from .textdraw import put_lines, put_text, text_width

WINDOW = "handpointer calibration"

BG = (28, 26, 24)
FG = (240, 240, 240)
DIM = (150, 150, 150)
ACCENT = (255, 200, 80)  # BGR。水色
GOOD = (120, 220, 130)
BAD = (90, 90, 255)

GAZE_POINTS = (
    (0.5, 0.5), (0.06, 0.07), (0.5, 0.07), (0.94, 0.07), (0.94, 0.5), (0.94, 0.93),
    (0.5, 0.93), (0.06, 0.93), (0.06, 0.5), (0.28, 0.28), (0.72, 0.28), (0.72, 0.72), (0.28, 0.72),
)
CHECK_POINTS = ((0.35, 0.2), (0.82, 0.4), (0.62, 0.82), (0.16, 0.62))
HEAD_STEPS = (("right", "右"), ("left", "左"), ("up", "上"), ("down", "下"))
WINK_STEPS = (("right", "右目"), ("left", "左目"))
# 手の範囲を覚える点。中央から始めて、四隅と各辺の中ほど。
HAND_POINTS = (
    (0.5, 0.5), (0.1, 0.1), (0.5, 0.1), (0.9, 0.1), (0.9, 0.5),
    (0.9, 0.9), (0.5, 0.9), (0.1, 0.9), (0.1, 0.5),
)
HAND_APPEAR_SEC = 0.8  # 点が出てから、止めた位置を取り始めるまで
HAND_HOLD_SEC = 0.6  # この間ほぼ動かなければ、止めたとみなす
HAND_STILL = 0.012  # 止めたとみなす揺れの大きさ（正規化カメラ座標）
HAND_TIMEOUT_SEC = 8.0
# 手が写らないままこの時間たったら、その点は飛ばす。下の段の点で手首が見切れたときに長く待たせない。
HAND_LOST_SEC = 2.5
HAND_BIAS = 0.4  # 元の handpointer がカーソルの基準にする、親指と人差し指の先を結ぶ線上の位置

APPEAR_SEC = 0.8
COLLECT_SEC = 1.1


class Aborted(Exception):
    """ESC で中断された。"""


class Restart(Exception):
    """最初からやり直す。"""


class Calibrator:
    def __init__(
        self,
        source,
        tracker: FaceTracker,
        screen: tuple[int, int, int, int],
        clock=time.monotonic,
        hand_tracker=None,
        gaze: bool = True,
    ) -> None:
        self.source = source
        # 目線も学習するか。手で操作するときは要らない（目はウィンクにしか使わない）。
        self.gaze = gaze
        self.hand_tracker = hand_tracker
        self._hands: list = []
        self.clock = clock
        # ("text",) / ("point", (x, y)) / ("head", 向き) / ("wink", 目) / ("open",)
        self.cue: tuple = ("text",)
        self.tracker = tracker
        self.screen = screen
        self.width, self.height = int(screen[2]), int(screen[3])
        self._clicked = False
        self._frame: np.ndarray | None = None
        self._obs: FaceObservation | None = None

    # ---- 画面と入力 -----------------------------------------------------

    def _open_window(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        def on_mouse(event, *_):
            if event == cv2.EVENT_LBUTTONDOWN:
                self._clicked = True

        cv2.setMouseCallback(WINDOW, on_mouse)

    def _close_window(self) -> None:
        try:
            cv2.destroyWindow(WINDOW)
            cv2.waitKey(1)
        except Exception:
            pass

    def _observe(self) -> tuple[float, FaceObservation | None]:
        frame = self.source.read()
        now = self.clock()
        if frame is None:
            raise RuntimeError("カメラからフレームを取得できなかった。")
        self._frame = frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._obs = self.tracker.detect(rgb, int(now * 1000))
        if self.hand_tracker is not None:
            # 手は鏡像で検出する（元の handpointer と同じ）。
            self._hands = self.hand_tracker.detect(cv2.flip(rgb, 1), int(now * 1000))
        return now, self._obs

    def _pointer(self):
        """いちばん大きく写っている手の、元の handpointer がカーソルの基準にする点。無ければ None。"""
        if not self._hands:
            return None
        hand = max(self._hands, key=lambda h: h.palm_size)
        return hand.pinch_point_raw(HAND_BIAS)

    def _canvas(self) -> np.ndarray:
        return np.full((self.height, self.width, 3), BG, dtype=np.uint8)

    def _status_corner(self) -> tuple[bool, bool]:
        """カメラの小さな映像を置く隅（右か, 下か）。いま出している点から最も遠い隅にする。

        右下に固定していたときは、右下の点（視線の段階と手の段階）が映像に隠れて見えなかった。
        """
        if self.cue and self.cue[0] in ("point", "hand"):
            tx, ty = self.cue[1]
            return tx < 0.5, ty < 0.5
        return True, True

    def _draw_status(self, img: np.ndarray) -> None:
        """カメラの小さな映像と、顔（手の段階では手）の検出状況を、点に重ならない隅に出す。"""
        right, bottom = self._status_corner()
        thumb_w, margin = 220, 20
        thumb_h = 165
        if self._frame is not None:
            thumb_h = int(self._frame.shape[0] * thumb_w / self._frame.shape[1])
            thumb = cv2.resize(cv2.flip(self._frame, 1), (thumb_w, thumb_h))
            x0 = self.width - margin - thumb_w if right else margin
            y0 = self.height - 50 - thumb_h if bottom else 70
            img[y0 : y0 + thumb_h, x0 : x0 + thumb_w] = thumb
        x_center = self.width - margin - thumb_w / 2 if right else margin + thumb_w / 2
        y_text = self.height - 28 if bottom else 70 + thumb_h + 22
        if self.cue and self.cue[0] in ("hand", "hand_check"):
            ok = bool(self._hands)
            text = "手を検出している" if ok else "手が見つからない（カメラに手を写す）"
        else:
            ok = self._obs is not None
            text = "顔を検出している" if ok else "顔が見つからない（カメラに顔を向ける）"
        # 文字が映像より長いと画面の端からはみ出すので、幅に合わせて内側へ寄せる。
        half = text_width(text, 18) / 2 + margin
        x_center = min(max(x_center, half), self.width - half)
        put_text(img, text, (x_center, y_text), 18, GOOD if ok else BAD)

    def _show(self, img: np.ndarray) -> int:
        self._draw_status(img)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            raise Aborted()
        return key

    def _wait(self, lines: list[str], extra=None, cue: tuple = ("text",)) -> int:
        """説明を出し、スペースかクリックで先へ進む。押されたキーを返す。"""
        self._clicked = False
        self.cue = cue
        while True:
            self._observe()
            img = self._canvas()
            put_lines(img, lines, (self.width / 2, self.height / 2 - 40), 30)
            put_text(img, "スペースキーまたはクリックで進む ／ ESC で中断", (self.width / 2, self.height - 90), 22, DIM)
            if extra:
                extra(img)
            key = self._show(img)
            if key == ord(" ") or self._clicked:
                return key
            if key == ord("r"):
                raise Restart()

    def _px(self, target: tuple[float, float]) -> tuple[int, int]:
        return int(target[0] * self.width), int(target[1] * self.height)

    def _gaze_point(self, target, index: int, total: int, title: str) -> list[tuple[FaceObservation, float]]:
        """点を 1 つ出して、見ている間の観測を集める。"""
        start = self.clock()
        self.cue = ("point", tuple(target))
        collected = []
        while True:
            now, obs = self._observe()
            elapsed = now - start
            if elapsed >= APPEAR_SEC + COLLECT_SEC:
                return collected
            img = self._canvas()
            put_text(img, f"{title}  {index + 1} / {total}　点を見続ける", (self.width / 2, 40), 22, DIM)
            center = self._px(target)
            if elapsed < APPEAR_SEC:
                # 大きい輪から縮めて、視線を点へ誘導する。
                radius = int(36 - 24 * elapsed / APPEAR_SEC)
                cv2.circle(img, center, radius, ACCENT, 3, cv2.LINE_AA)
            else:
                progress = (elapsed - APPEAR_SEC) / COLLECT_SEC
                cv2.ellipse(img, center, (16, 16), -90, 0, 360 * progress, GOOD, 3, cv2.LINE_AA)
                if obs is not None:
                    collected.append((obs, now))
            cv2.circle(img, center, 5, FG, -1, cv2.LINE_AA)
            self._show(img)

    def _timed(self, seconds: float, draw, collect_after: float | None = None, cue: tuple = ("text",)) -> list[FaceObservation]:
        """seconds の間 draw(img, 残り時間) で描き続け、collect_after 秒以降の観測を返す。"""
        start = self.clock()
        self.cue = cue
        collected = []
        while True:
            now, obs = self._observe()
            elapsed = now - start
            if elapsed >= seconds:
                return collected
            img = self._canvas()
            draw(img, seconds - elapsed)
            if collect_after is not None and elapsed >= collect_after and obs is not None:
                collected.append(obs)
            self._show(img)

    # ---- 各段階 -------------------------------------------------------

    def _collect_gaze(self, points, title: str) -> list[list[float]]:
        """[eye_x, eye_y, yaw, pitch, target_x, target_y, 点の番号, 瞬き最大値, *BLINK_KEYS の値] を返す。"""
        rows = []
        for index, target in enumerate(points):
            for obs, _ in self._gaze_point(target, index, len(points), title):
                blinks = [obs.blink[key] for key in BLINK_KEYS]
                rows.append([*obs.eye, *obs.head, *target, index, max(blinks), *blinks])
        return rows

    def _collect_head(self):
        center = (0.5, 0.5)
        neutral, moves, samples = [], {}, []

        def scene(text):
            def draw(img, remaining):
                cv2.circle(img, self._px(center), 6, FG, -1, cv2.LINE_AA)
                put_text(img, text, (self.width / 2, self.height / 2 - 90), 32, FG)
                put_text(img, "点からは目を離さない", (self.width / 2, self.height / 2 + 80), 22, DIM)
            return draw

        neutral += self._timed(1.5, scene("正面を向いて点を見る"), collect_after=0.7, cue=("head", None))
        for name, label in HEAD_STEPS:
            moved = self._timed(2.2, scene(f"顔を少しだけ{label}へ向ける"), collect_after=1.1, cue=("head", name))
            back = self._timed(1.4, scene("正面に戻す"), collect_after=0.8, cue=("head", None))
            moves[name] = np.array([o.head for o in moved])
            neutral += back
            samples += moved + back
        samples += neutral
        return neutral, moves, samples

    def _collect_winks(self):
        result = {}
        for name, label in WINK_STEPS:
            def ready(img, remaining, label=label):
                put_text(img, f"次は{label}だけを閉じる", (self.width / 2, self.height / 2 - 30), 34, FG)
                put_text(img, f"{remaining:.0f}", (self.width / 2, self.height / 2 + 40), 30, DIM)

            def hold(img, remaining, label=label):
                put_text(img, f"{label}だけを閉じたまま保つ", (self.width / 2, self.height / 2 - 30), 34, ACCENT)
                put_text(img, "もう一方の目は普通に開けておく", (self.width / 2, self.height / 2 + 40), 22, DIM)

            def release(img, remaining):
                put_text(img, "両目を開ける", (self.width / 2, self.height / 2), 34, GOOD)

            self._timed(1.5, ready)
            closed = self._timed(2.2, hold, collect_after=0.8, cue=("wink", name))
            self._timed(1.0, release, cue=("open",))
            result[name] = {key: np.array([o.blink[key] for o in closed]) for key in BLINK_KEYS}
        return result

    # ---- 学習 ---------------------------------------------------------

    @staticmethod
    def _clean_gaze(rows: list[list[float]]) -> np.ndarray:
        """瞬きの瞬間と、点から視線が外れた瞬間を除く。"""
        data = np.array(rows, dtype=np.float64)
        if len(data) == 0:
            return data
        blink_limit = np.median(data[:, 7]) + 0.25
        data = data[data[:, 7] <= blink_limit]
        keep = []
        for index in np.unique(data[:, 6]):
            part = data[data[:, 6] == index]
            if len(part) >= 3:
                keep.append(part[robust_mask(part[:, 0:2])])
        return np.vstack(keep) if keep else data[:0]

    def run(self) -> Profile | None:
        """目と（手を検出するなら）手の学習を通して行う。"""
        self._open_window()
        try:
            while True:
                try:
                    profile = self._run_once() if self.gaze else self._run_winks_once()
                    break
                except Restart:
                    continue
            if self.hand_tracker is not None:
                profile.hand_region = self._run_hand_loop()
                profile.hand_below = getattr(self, "hand_below", None)
            return profile
        except Aborted:
            return None
        finally:
            self._close_window()

    def run_hand(self) -> list[float] | None:
        """手の範囲だけを学習し直す。中断したら None。"""
        self._open_window()
        try:
            return self._run_hand_loop()
        except Aborted:
            return None
        finally:
            self._close_window()

    # ---- 手の範囲 -----------------------------------------------------

    def _run_hand_loop(self) -> list[float] | None:
        while True:
            try:
                return self._run_hand_once()
            except Restart:
                continue

    def _run_hand_once(self) -> list[float] | None:
        self._wait([
            "次は手の動かす範囲を覚える",
            "",
            "手を楽な位置（膝や机の上など）に置く。腕は上げなくてよい",
            "画面に出る点を指すつもりで手を動かし、そこで少し止める（自動で次へ進む）",
            "カーソルは動かない。届きにくい所は、楽に動かせる範囲で止めてよい",
            "下の段で手がカメラに写らなくなるときは、写る高さで止めればよい（写らないままなら次へ進む）",
        ])
        pointers, targets = [], []
        self._hand_below: list[float] = []
        for index, target in enumerate(HAND_POINTS):
            point = self._hand_point(target, index, len(HAND_POINTS))
            if point is not None:
                pointers.append(point)
                targets.append(target)
        region = fit_hand_region(np.array(pointers), np.array(targets)) if len(pointers) >= 5 else None
        self.hand_below = float(np.median(self._hand_below)) if self._hand_below else None
        if region is None:
            key = self._wait([
                "手の範囲を決められなかった",
                "",
                "手がカメラに写っているか、点ごとに手を動かして止めたかを確かめる",
                "R でやり直す ／ スペースで元の handpointer の既定の範囲を使う",
            ])
            if key == ord("r"):
                raise Restart()
            return None
        self._check_hand(region)
        return region

    def _hand_point(self, target, index: int, total: int):
        """点を 1 つ出し、手を止めた位置を返す。時間内に止まらなければ None。"""
        start = self.clock()
        self.cue = ("hand", tuple(target))
        history: list[tuple[float, np.ndarray]] = []
        lost_since = start
        while True:
            now, _ = self._observe()
            elapsed = now - start
            if elapsed >= HAND_TIMEOUT_SEC:
                return None
            pointer = self._pointer()
            if pointer is None:
                history.clear()
                if now - lost_since >= HAND_LOST_SEC:
                    return None  # 手が写らない（見切れている）。この点は飛ばす
            else:
                lost_since = now
                history.append((now, pointer))
                while history and now - history[0][0] > HAND_HOLD_SEC:
                    history.pop(0)
            held = 0.0
            if elapsed >= HAND_APPEAR_SEC and len(history) >= 3:
                points = np.array([p for _, p in history])
                if np.all(np.linalg.norm(points - np.median(points, axis=0), axis=1) <= HAND_STILL):
                    held = (history[-1][0] - history[0][0]) / HAND_HOLD_SEC
            img = self._canvas()
            put_text(img, f"手  {index + 1} / {total}　この点を指すつもりで手を動かして止める", (self.width / 2, 40), 22, DIM)
            if pointer is None:
                put_text(img, "手が見つからない（カメラに手を写す）", (self.width / 2, self.height / 2 + 80), 26, BAD)
            center = self._px(target)
            cv2.circle(img, center, 14, ACCENT, 3, cv2.LINE_AA)
            cv2.circle(img, center, 5, FG, -1, cv2.LINE_AA)
            if held > 0:
                cv2.ellipse(img, center, (24, 24), -90, 0, 360 * min(held, 1.0), GOOD, 4, cv2.LINE_AA)
            self._show(img)
            if held >= 0.92:
                point = np.median(np.array([p for _, p in history]), axis=0)
                hand = max(self._hands, key=lambda h: h.palm_size)
                self._hand_below.append(float(hand.xy_raw[:, 1].max() - point[1]))
                return point

    def _check_hand(self, region) -> None:
        """決めた範囲で手に付いてくる点を出し、端まで届くかを確かめてもらう。"""
        x0, y0, x1, y1 = region
        smoothed = [None]

        def draw(img):
            pointer = self._pointer()
            if pointer is None:
                put_text(img, "手が見つからない", (self.width / 2, self.height - 140), 22, BAD)
                return
            pos = np.array([(pointer[0] - x0) / (x1 - x0) * self.width, (pointer[1] - y0) / (y1 - y0) * self.height])
            smoothed[0] = pos if smoothed[0] is None else smoothed[0] * 0.6 + pos * 0.4
            px, py = np.clip(smoothed[0], [0, 0], [self.width - 1, self.height - 1]).astype(int)
            cv2.circle(img, (int(px), int(py)), 16, GOOD, 3, cv2.LINE_AA)
            cv2.circle(img, (int(px), int(py)), 4, GOOD, -1, cv2.LINE_AA)

        key = self._wait(
            ["手の範囲を決めた", "", "手を動かすと緑の輪が付いてくる。画面の四隅まで楽に届くかを確かめる",
             "スペースで保存 ／ R でやり直す"],
            extra=draw,
            cue=("hand_check",),
        )
        if key == ord("r"):
            raise Restart()

    def _run_once(self) -> Profile:
        self._wait([
            "目線でカーソルを動かすための学習をする（約 1 分）",
            "",
            "画面に出る点を、顔はなるべく動かさずに目で追う",
            "カメラに顔が正面から写る位置に座り、右下の表示で顔の検出を確かめる",
        ])
        gaze_rows = self._collect_gaze(GAZE_POINTS, "視線")

        self._wait([
            "次は顔の向きを覚える",
            "",
            "中央の点を見たまま、指示に合わせて顔を少しだけ動かす",
            "ここで動かした量が、カーソルを細かく動かすときの「少し」になる",
        ])
        neutral, moves, head_samples = self._collect_head()

        self._wait([
            "次はウィンクを覚える",
            "",
            "右目だけ、左目だけを順に閉じる",
            "右目のウィンクが右クリック、左目のウィンクが左クリックになる",
        ])
        winks = self._collect_winks()

        profile = self._fit(gaze_rows, neutral, moves, head_samples, winks)

        self._wait(["最後に精度を確かめる", "", "出てくる点を見続ける"])
        check_rows = self._collect_gaze(CHECK_POINTS, "確認")
        error, estimates = self._validate(profile, check_rows)
        profile.validation_error_px = error
        if np.isfinite(error):
            # 学習に使っていない点でのずれのほうが、実際の使用に近い。
            profile.gaze_bias_px = max(profile.gaze_bias_px, error)
        cleaned = self._clean_gaze(check_rows)
        profile.samples += [[*r[0:6], 1.0] for r in cleaned]
        profile.refit()

        warnings = self._warnings(profile, error)
        key = self._wait(
            [f"学習が終わった。確認点での誤差はおよそ {error:.0f} px", "", *warnings, "",
             "スペースで保存して開始 ／ R でやり直す"],
            extra=lambda img: self._draw_estimates(img, estimates),
        )
        if key == ord("r"):
            raise Restart()
        return profile

    def _run_winks_once(self) -> Profile:
        """ウィンクだけを学習する（手で操作するとき）。目を開けている値と、片目ずつ閉じた値を取る。"""
        self._wait([
            "ウィンクを覚える（約 15 秒）",
            "",
            "右目だけ、左目だけを順に閉じる。どちらのウィンクでも拡大鏡が開け閉めできる",
            "カメラに顔が正面から写る位置に座り、右下の表示で顔の検出を確かめる",
        ])

        def look(img, remaining):
            put_text(img, "両目を普通に開けて画面を見る", (self.width / 2, self.height / 2), 34, FG)

        opened = self._timed(3.0, look, collect_after=0.5, cue=("open",))
        if len(opened) < 10:
            raise RuntimeError("顔が写っていない。カメラに顔が写っているか確かめて、やり直す。")
        scores = np.array([[o.blink[key] for key in BLINK_KEYS] for o in opened])
        # 自然な瞬きの瞬間を除く（目線の段階の _clean_gaze と同じ決め方）。残すと閉じた値まで「開いている」になる。
        keep = np.all(scores <= np.median(scores, axis=0) + 0.25, axis=1)
        open_scores = {key: scores[keep, i] for i, key in enumerate(BLINK_KEYS)}
        report = learn_winks(open_scores, self._collect_winks())
        self._wink_report = report
        return Profile(wink=report.thresholds, screen=[int(v) for v in self.screen], gaze_ready=False, created=now_text())

    def _fit(self, gaze_rows, neutral, moves, head_samples, winks) -> Profile:
        data = self._clean_gaze(gaze_rows)
        if len(data) < 30:
            raise RuntimeError("視線の標本が足りない。顔がカメラに写っているか確かめて、やり直す。")

        model = GazeModel()
        neutral_heads = np.array([o.head for o in neutral]) if neutral else data[:, 2:4]
        model.head_ref = np.median(neutral_heads, axis=0).tolist()
        head_eye = np.array([o.eye for o in head_samples])
        head_ang = np.array([o.head for o in head_samples])
        # 顔をほとんど動かしていなければ、補正の傾きは求まらない。補正なしにする。
        if len(head_ang) >= 10 and np.all(np.std(head_ang, axis=0) > 0.8):
            model.head_jacobian = fit_head_jacobian(head_eye, head_ang).tolist()
        model.fit(data[:, 0:2], data[:, 2:4], data[:, 4:6])

        # 視線の段階では目を開けている。その間の値を「開いている」分布にする。
        blink_rows = np.array(gaze_rows, dtype=np.float64)
        open_scores = {key: blink_rows[:, 8 + i] for i, key in enumerate(BLINK_KEYS)}
        report = learn_winks(open_scores, winks)
        self._wink_report = report

        fine = learn_head_fine(neutral_heads, moves) if all(len(m) for m in moves.values()) else None
        profile = Profile(
            gaze=model,
            wink=report.thresholds,
            screen=[int(v) for v in self.screen],
            samples=[[*r[0:6], 1.0] for r in data],
            created=now_text(),
        )
        if fine is not None:
            profile.head = fine
        noise, bias = learn_gaze_noise(model, data, (self.width, self.height))
        profile.gaze_noise = noise.tolist()
        profile.gaze_bias_px = bias
        return profile

    def _validate(self, profile: Profile, rows):
        data = self._clean_gaze(rows)
        errors, estimates = [], []
        for index, target in enumerate(CHECK_POINTS):
            part = data[data[:, 6] == index] if len(data) else data
            if not len(part):
                continue
            predicted = profile.gaze.predict(part[:, 0:2], part[:, 2:4])
            estimate = np.median(predicted, axis=0)
            offset = (estimate - np.array(target)) * np.array([self.width, self.height])
            errors.append(float(np.linalg.norm(offset)))
            estimates.append((target, estimate))
        return (float(np.mean(errors)) if errors else float("nan")), estimates

    def _draw_estimates(self, img, estimates) -> None:
        for target, estimate in estimates:
            t, e = self._px(target), self._px(tuple(estimate))
            cv2.line(img, t, e, DIM, 1, cv2.LINE_AA)
            cv2.circle(img, t, 6, FG, -1, cv2.LINE_AA)
            cv2.circle(img, e, 8, ACCENT, 2, cv2.LINE_AA)

    def _warnings(self, profile: Profile, error: float) -> list[str]:
        lines = []
        if not np.isfinite(error) or error > 0.12 * self.width:
            lines.append("誤差が大きい。明るい場所で、顔をカメラの正面に置いてやり直すとよい")
        report = self._wink_report
        if report.swapped_guess:
            lines.append("左右のウィンクの区別が付かなかった。片目ずつしっかり閉じてやり直すとよい")
        for eye, label in (("right", "右目"), ("left", "左目")):
            if report.margin[eye] < 0.15:
                lines.append(f"{label}を閉じたときの変化が小さい。ウィンクを取りこぼすかもしれない")
        if not lines:
            lines.append("白い点が実際の位置、水色の輪が推定した位置")
        return lines
