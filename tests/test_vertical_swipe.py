"""ピースのまま上下に振る操作（Mission Control の開け閉め、session_sync.py）を確かめる。"""

import unittest

import numpy as np

from handpointer.app import build_parser
from handpointer.controller import PointerController
from handpointer.mapping import Mapper
from handpointer.mouse_backend import RecordingBackend
from handpointer.session import SessionConfig, State
from handpointer.session_sync import SyncSession
from handpointer.simulate import VirtualClock, VirtualHand

FPS = 30
MISSION_CONTROL = ("up", ("ctrl",))
BACK = ("escape", ())


class Run:
    def __init__(self) -> None:
        self.clock = VirtualClock(FPS)
        self.backend = RecordingBackend()
        mapper = Mapper.auto(cam_aspect=4 / 3, screen_w=1512, screen_h=982, coverage=0.55)
        self.session = SyncSession(mapper, PointerController(self.backend), SessionConfig())
        self.hand = VirtualHand(center=(0.5, 0.72))
        self.statuses = []
        self.hand.peace = True
        self.run(3.3)
        self.hand.peace = False
        self.run(0.5)

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds * FPS))):
            self.clock.tick()
            self.statuses.append(self.session.update(self.hand.observe(), self.clock()))

    def swipe(self, delta) -> None:
        """ピースを作り、0.3 秒でまっすぐ振って、ピースを解く。"""
        self.hand.peace = True
        self.run(0.35)
        start = self.hand.center.copy()
        for k in range(1, 10):
            self.hand.center = start + np.asarray(delta) * k / 9
            self.run(1 / FPS)
        self.run(0.2)
        self.hand.peace = False
        self.run(1.0)

    def keys(self):
        return [e[1] for e in self.backend.events if e[0] == "key"]


class VerticalSwipeTest(unittest.TestCase):
    def test_up_opens_and_down_returns(self):
        r = Run()
        r.swipe((0.0, -0.16))
        self.assertEqual(r.keys(), [MISSION_CONTROL])
        self.assertTrue(r.session.mission_control)
        r.swipe((0.0, 0.16))
        self.assertEqual(r.keys(), [MISSION_CONTROL, BACK])
        self.assertFalse(r.session.mission_control)
        self.assertIs(r.session.state, State.ACTIVE)  # 振ったあとピースを解いても、追跡は続く

    def test_down_does_nothing_when_not_opened(self):
        """Mission Control を開いていないのに Esc を送らない（アプリのダイアログを閉じてしまうため）。"""
        r = Run()
        r.swipe((0.0, 0.16))
        self.assertEqual(r.keys(), [])

    def test_clicking_a_window_counts_as_closed(self):
        """Mission Control でウィンドウをクリックしたら閉じたとみなし、そのあと下に振っても Esc を送らない。"""
        r = Run()
        r.swipe((0.0, -0.16))
        for gap in np.linspace(1.0, 0.15, 6):
            r.hand.gap = float(gap)
            r.run(1 / FPS)
        r.run(0.2)
        r.hand.gap = 1.0
        r.run(0.5)
        self.assertFalse(r.session.mission_control)
        r.swipe((0.0, 0.16))
        self.assertEqual(r.keys(), [MISSION_CONTROL])

    def test_sideways_swipe_still_switches_desktops(self):
        """左右に振るとデスクトップの切り替え（元の handpointer のまま）。上下の操作は出ない。"""
        r = Run()
        r.swipe((0.18, 0.0))
        keys = r.keys()
        self.assertEqual(len(keys), 1)
        self.assertIn(keys[0][0], ("left", "right"))
        self.assertNotIn(MISSION_CONTROL, keys)

    def test_vertical_swipe_does_not_switch_desktops(self):
        r = Run()
        r.swipe((0.0, -0.16))
        self.assertTrue(all(k[0] not in ("left", "right") for k in r.keys()))

    def test_brief_peace_shows_no_stop_ui(self):
        """ウィンドウの切り替えのような一瞬のピースでは、終了の表示を出さない。"""
        from handpointer.hand_hud import HudState

        r = Run()
        hud = HudState()
        begin = len(r.statuses)
        r.swipe((0.18, 0.0))  # 横に振ってデスクトップを切り替える
        r.hand.peace = True
        r.run(1.2)  # 振らずに少しピースを保つ
        r.hand.peace = False
        r.run(0.5)
        for status in r.statuses[begin:]:
            self.assertEqual(status.deactivate_progress, 0.0)
            frame = hud.update(status, r.clock())
            self.assertNotEqual(frame.ring_kind, "stop")
        self.assertIs(r.session.state, State.ACTIVE)

    def test_stop_ui_appears_after_delay_and_finishes_in_one_second(self):
        """ピースを止めて 1 秒たってから終了の円が出て、そこから 0.7 秒で一周して終了する。"""
        r = Run()
        r.hand.peace = True
        r.run(0.4)  # 形を変えた直後の動きが落ち着くまで
        start = len(r.statuses)
        r.run(4.0)
        progress = [s.deactivate_progress for s in r.statuses[start:]]
        first = next(i for i, value in enumerate(progress) if value > 0) / FPS
        self.assertGreater(first, 0.8)
        self.assertLess(first, 1.4)
        stopped = next(i for i, s in enumerate(r.statuses[start:]) if s.state is not State.ACTIVE) / FPS
        self.assertAlmostEqual(stopped - first, 0.7, delta=0.15)

    def test_holding_peace_still_stops_tracking(self):
        """振らずにピースを保てば、これまでどおり終了する。"""
        r = Run()
        r.hand.peace = True
        r.run(4.0)
        # 終了したあともピースが続いているので、元の handpointer と同じく次の開始の計測に入っている。
        self.assertIsNot(r.session.state, State.ACTIVE)
        self.assertEqual(r.keys(), [])


if __name__ == "__main__":
    unittest.main()


class AppTimingTest(unittest.TestCase):
    """アプリの既定（app.py）：開始のピースは 1 秒、手を見失っても 5 分は続ける。"""

    def make(self):
        clock = VirtualClock(FPS)
        backend = RecordingBackend()
        mapper = Mapper.auto(cam_aspect=4 / 3, screen_w=1512, screen_h=982, coverage=0.55)
        args = build_parser().parse_args([])
        config = SessionConfig(activate_hold_sec=args.start_hold, lost_timeout_sec=args.lost_timeout)
        session = SyncSession(mapper, PointerController(backend), config)
        hand = VirtualHand(center=(0.5, 0.72))

        def run(seconds):
            for _ in range(int(round(seconds * FPS))):
                clock.tick()
                session.update(hand.observe(), clock())

        return session, hand, run

    def test_peace_for_one_second_starts(self):
        session, hand, run = self.make()
        hand.peace = True
        run(0.7)
        self.assertIsNot(session.state, State.ACTIVE)
        run(0.5)
        self.assertIs(session.state, State.ACTIVE)

    def test_resting_hand_for_minutes_keeps_tracking(self):
        """手を下ろして 3 分休めても、追跡は続く。戻すとそのまま操作できる。"""
        session, hand, run = self.make()
        hand.peace = True
        run(1.8)
        hand.peace = False
        run(0.5)
        hand.visible = False
        run(180.0)
        self.assertIs(session.state, State.ACTIVE)
        hand.visible = True
        run(0.5)
        start = session.controller.position.copy()
        hand.center = hand.center + np.array([0.04, 0.0])
        run(0.5)
        self.assertGreater(session.controller.position[0] - start[0], 30.0)
