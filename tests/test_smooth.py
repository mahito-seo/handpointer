"""手の操作のカーソルを 120 Hz で補間して出すこと（motion.py の SmoothBackend）を確かめる。

元の handpointer はカメラの 1 フレームごとにカーソルを置き直す。同じ手の動きを、置き直す出し方と
補間する出し方で比べ、滑らかさ・遅れ・行き過ぎ・押す位置・ドラッグを見る。
"""

import unittest

import numpy as np

from handpointer.controller import PointerController
from handpointer.mapping import Mapper
from handpointer.motion import CursorMotion, MotionConfig, SmoothBackend
from handpointer.mouse_backend import BUTTON_LEFT, RecordingBackend
from handpointer.session import Session, SessionConfig
from handpointer.simulate import VirtualClock, VirtualHand

class OrderedBackend(RecordingBackend):
    """移動とボタンを、送った順に 1 本の列で記録する。"""

    def __init__(self) -> None:
        super().__init__()
        self.log = []

    def move(self, x, y, dragging=None):
        super().move(x, y, dragging)
        self.log.append(("move", (float(x), float(y))))

    def press(self, button, click_state=1):
        super().press(button, click_state)
        self.log.append(("press", button))


FPS = 30
TICKS = 4
SCREEN = (0, 0, 1512, 982)


class HandRun:
    def __init__(self, smooth: bool, seed: int = 0) -> None:
        self.clock = VirtualClock(FPS)
        self.backend = OrderedBackend()
        self.motion = None
        backend = self.backend
        if smooth:
            self.motion = CursorMotion(self.backend, SCREEN, MotionConfig(smooth_time=0.025))
            backend = SmoothBackend(self.motion, self.clock)
        mapper = Mapper.auto(cam_aspect=4 / 3, screen_w=SCREEN[2], screen_h=SCREEN[3], coverage=0.55)
        self.session = Session(mapper, PointerController(backend), SessionConfig())
        self.hand = VirtualHand(center=(0.5, 0.75), seed=seed)
        self.output = []  # 120 Hz の各時点で、画面に出ているカーソル位置
        self.goals = []
        self.hand.peace = True
        self.run(3.3)
        self.hand.peace = False
        self.run(0.5)

    def run(self, seconds: float, each=None) -> None:
        for _ in range(int(round(seconds * FPS))):
            self.clock.tick()
            if each:
                each()
            now = self.clock()
            self.session.update(self.hand.observe(), now)
            goal = self.session.controller.position
            for k in range(TICKS):
                if self.motion is not None:
                    shown = self.motion.tick(now + k / (FPS * TICKS))
                else:
                    shown = goal  # 次のフレームまで同じ位置のまま
                if shown is not None:
                    self.output.append(np.array(shown, dtype=np.float64))
                    self.goals.append(None if goal is None else goal.copy())

    def move_hand(self, delta, seconds: float) -> None:
        frames = max(int(round(seconds * FPS)), 1)
        step = np.asarray(delta, dtype=np.float64) / frames

        def each():
            self.hand.center = self.hand.center + step

        self.run(frames / FPS, each)

    def pinch(self, down: bool) -> None:
        for gap in (np.linspace(1.0, 0.15, 6) if down else np.linspace(0.15, 1.0, 6)):
            self.hand.gap = float(gap)
            self.run(1 / FPS)


class SmoothTest(unittest.TestCase):
    def sweep(self, smooth: bool):
        r = HandRun(smooth)
        start = len(r.output)
        r.move_hand((0.12, 0.05), 1.0)  # 一定の速さで斜めに動かす
        moving = np.array(r.output[start:])
        r.run(0.6)
        return r, moving

    def test_no_staircase(self):
        """補間すると、動かしている間に止まって見える出力が無くなる（前は 4 回に 3 回止まっていた）。"""
        _, raw = self.sweep(False)
        _, smooth = self.sweep(True)
        still = lambda path: float((np.linalg.norm(np.diff(path, axis=0), axis=1) < 0.05).mean())
        self.assertGreater(still(raw[10:]), 0.6)
        self.assertLess(still(smooth[10:]), 0.05)

    def test_steps_are_even(self):
        """1 回ごとの移動量のむらが小さい（同じ速さの手なら同じ量ずつ動く）。"""
        _, raw = self.sweep(False)
        _, smooth = self.sweep(True)
        jerk = lambda path: float(np.linalg.norm(np.diff(path[15:], n=2, axis=0), axis=1).mean())
        self.assertLess(jerk(smooth), jerk(raw) * 0.35)

    def test_small_lag_and_no_overshoot(self):
        """補間による遅れは小さく、止めても行き過ぎない。

        見越し（predict）を掛けると遅れは中央値 4.8px まで減るが、元の handpointer の先読みと重なって
        止めたときに 16px 行き過ぎ、狙わない動きになった。見越しは使わず、遅れは 10px 前後に留まる。
        """
        r, _ = self.sweep(True)
        out = np.array(r.output)
        goals = np.array([g for g in r.goals])
        lag = np.linalg.norm(out - goals, axis=1)
        moving = slice(len(out) - int(1.6 * FPS * TICKS), len(out) - int(0.6 * FPS * TICKS))
        self.assertLess(float(np.median(lag[moving])), 12.0)
        final = goals[-1]
        direction = (goals[-1] - goals[-int(1.6 * FPS * TICKS)])
        direction = direction / np.linalg.norm(direction)
        overshoot = float(((out - final) @ direction).max())
        self.assertLess(overshoot, 1.0)
        np.testing.assert_allclose(out[-1], final, atol=0.5)

    def test_press_lands_on_handpointer_position(self):
        """押す・離すは、元の handpointer が決めた位置で送る（補間の途中の位置ではない）。"""
        r = HandRun(True)
        r.move_hand((0.05, 0.0), 0.3)  # 動かしながらつまむ（補間の途中で押す）
        goal_at_press = None
        for gap in np.linspace(1.0, 0.15, 6):
            r.hand.gap = float(gap)
            r.run(1 / FPS)
            if r.session.controller.pressed and goal_at_press is None:
                goal_at_press = r.session.controller.position.copy()
        r.run(0.2)
        r.pinch(False)
        log = r.backend.log
        index = next(i for i, entry in enumerate(log) if entry == ("press", BUTTON_LEFT))
        kind, position = log[index - 1]
        self.assertEqual(kind, "move")
        np.testing.assert_allclose(position, goal_at_press, atol=1e-6)

    def test_drag_is_sent_as_drag(self):
        """押したまま動かした移動は、ドラッグとして送る。"""
        r = HandRun(True)
        r.pinch(True)
        r.run(0.4)
        before = len(r.backend.moves)
        r.move_hand((0.06, 0.0), 0.6)
        r.pinch(False)
        r.run(0.3)
        drags = [m for m in r.backend.moves[before:] if m[2] == BUTTON_LEFT]
        self.assertGreater(len(drags), 20)
        self.assertEqual([e[0] for e in r.backend.events if e[1][0] == BUTTON_LEFT], ["press", "release"])
        self.assertIsNone(r.backend.moves[-1][2])  # 離したあとは普通の移動に戻る


if __name__ == "__main__":
    unittest.main()


class ScrollTest(unittest.TestCase):
    """スクロールも 120 Hz で均等に分けて送る（motion.py の CursorMotion.scroll）。"""

    def scroll_run(self, smooth: bool):
        r = HandRun(smooth)
        per_tick = []
        recorded = r.backend

        original = recorded.scroll

        def counting(dx, dy, phase=None):
            original(dx, dy, phase)
            counting.total += dy

        counting.total = 0.0
        recorded.scroll = counting
        r.hand.fist = True
        r.run(0.4)
        step = np.array([0.0, 0.12]) / 36
        for _ in range(36):
            r.clock.tick()
            r.hand.center = r.hand.center + step
            now = r.clock()
            counting.total = 0.0
            r.session.update(r.hand.observe(), now)
            for k in range(TICKS):
                if k:
                    counting.total = 0.0
                if r.motion is not None:
                    r.motion.tick(now + k / (FPS * TICKS))
                per_tick.append(counting.total)
        r.hand.fist = False
        r.run(0.5)
        return np.array(per_tick[16:]), r

    def test_scroll_is_spread_evenly(self):
        """同じ速さで手を動かしている間、スクロールは毎回ほぼ同じ量ずつ送る（前は 4 回に 3 回止まっていた）。"""
        raw, _ = self.scroll_run(False)
        smooth, _ = self.scroll_run(True)
        self.assertGreater(float((raw == 0).mean()), 0.6)
        self.assertEqual(float((smooth == 0).mean()), 0.0)
        cv = lambda a: float(a.std() / abs(a.mean()))
        self.assertLess(cv(smooth), 0.15)
        self.assertGreater(cv(raw), 1.0)

    def test_scroll_amount_and_phases_are_kept(self):
        """分けて送っても合計の量は同じ。始め・途中・終わりの区切りも付けて送る。"""
        _, plain = self.scroll_run(False)
        _, smooth = self.scroll_run(True)
        total = lambda r: sum(e[1][1] for e in r.backend.events if e[0] == "scroll")
        self.assertAlmostEqual(total(smooth), total(plain), delta=abs(total(plain)) * 0.02)
        phases = [e[1][2] for e in smooth.backend.events if e[0] == "scroll"]
        self.assertEqual(phases[0], "began")
        self.assertEqual(phases[-1], "ended")
        self.assertEqual(phases.count("began"), 1)
        self.assertEqual(phases.count("ended"), 1)
        self.assertTrue(all(p == "changed" for p in phases[1:-1]))
