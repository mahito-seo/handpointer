"""👍 で別のディスプレイへ移る操作と、縦横比の違うディスプレイでも端まで届くことを確かめる。"""

import types
import unittest

import numpy as np

from handpointer import synth
from handpointer.app import COVERAGE, App, next_display
from handpointer.controller import PointerController
from handpointer.mapping import Mapper
from handpointer.mouse_backend import Display, RecordingBackend
from handpointer.session import SessionConfig, State
from handpointer.session_sync import SyncSession, is_thumbs_up
from handpointer.simulate import VirtualClock, VirtualHand, VirtualUser, calibrate_virtual_user

FPS = 30
MAC = Display(0, 0, 0, 1512, 982, is_main=True)
ABOVE = Display(1, -300, -1440, 2560, 1440)  # Mac の上に置いた 27 インチ
FINGERS = {f: 1.0 for f in ("index", "middle", "ring", "pinky")}


class ThumbsUpShapeTest(unittest.TestCase):
    def test_thumbs_up_is_recognised(self):
        for rotation in (60.0, 75.0, 90.0, 105.0):
            for seed in range(5):
                hand = synth.make_hand(curls=FINGERS, thumb_curl=0.0, rotation_deg=rotation, noise=0.02, seed=seed)
                self.assertTrue(is_thumbs_up(hand), (rotation, seed))

    def test_other_shapes_are_not_thumbs_up(self):
        shapes = {
            "グー": synth.fist(),
            "親指を添えたグー": synth.make_hand(curls=FINGERS, thumb_curl=0.2),
            "横に倒したグー": synth.fist(rotation_deg=75.0),
            "親指を横へ出したグー": synth.make_hand(curls=FINGERS, thumb_curl=0.0),
            "親指を下へ向けた手": synth.make_hand(curls=FINGERS, thumb_curl=0.0, rotation_deg=-105.0),
            "電話の手つき": synth.call(),
            "パー": synth.open_palm(),
            "ピース": synth.peace(),
            "つまみ": synth.pinch(),
        }
        for name, hand in shapes.items():
            self.assertFalse(is_thumbs_up(hand), name)


class Displays:
    """switch_display の代わり。app.py と同じく、対応する画面を書き換える。"""

    def __init__(self, session_ref) -> None:
        self.session_ref = session_ref
        self.order = [MAC, ABOVE]
        self.index = 0
        self.calls = 0

    def __call__(self):
        self.calls += 1
        old = self.order[self.index]
        self.index = (self.index + 1) % 2
        new = self.order[self.index]
        mapper = self.session_ref().mapper
        mapper.screen_x, mapper.screen_y, mapper.screen_w, mapper.screen_h = new.x, new.y, new.width, new.height
        return "up" if new.y < old.y else "down"


class Run:
    def __init__(self) -> None:
        self.clock = VirtualClock(FPS)
        self.backend = RecordingBackend()
        mapper = Mapper.auto(cam_aspect=4 / 3, screen_w=MAC.width, screen_h=MAC.height, coverage=COVERAGE)
        self.displays = Displays(lambda: self.session)
        self.session = SyncSession(
            mapper, PointerController(self.backend), SessionConfig(), switch_display=self.displays, display_hold=1.0
        )
        self.hand = VirtualHand(center=(0.5, 0.72))
        self.statuses = []
        self.hand.peace = True
        self.run(3.3)
        self.hand.peace = False
        self.run(0.6)

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds * FPS))):
            self.clock.tick()
            self.statuses.append(self.session.update(self.hand.observe(), self.clock()))

    def scrolls(self) -> int:
        return sum(1 for e in self.backend.events if e[0] == "scroll" and (e[1] or e[2]))


class SwitchTest(unittest.TestCase):
    def test_hold_thumbs_up_moves_to_display_above(self):
        r = Run()
        self.assertIs(r.session.state, State.ACTIVE)
        self.assertLess(r.session.controller.position[1], MAC.height)
        r.hand.thumbs_up = True
        r.run(0.8)
        self.assertEqual(r.displays.calls, 0)  # 1 秒たつまでは移らない
        self.assertGreater(max(s.display_progress for s in r.statuses[-10:]), 0.5)
        r.run(0.4)
        self.assertEqual(r.displays.calls, 1)
        self.assertIn("up", [s.display_switch for s in r.statuses])
        y = r.session.controller.position[1]
        self.assertTrue(ABOVE.y <= y < ABOVE.y + ABOVE.height)  # カーソルは上のディスプレイにある
        r.run(2.0)
        self.assertEqual(r.displays.calls, 1)  # 保ち続けても、続けては移らない
        self.assertEqual(r.scrolls(), 0)  # 👍 は握った手だが、スクロールにはならない
        self.assertIs(r.session.state, State.ACTIVE)

    def test_thumbs_up_again_comes_back(self):
        r = Run()
        r.hand.thumbs_up = True
        r.run(1.3)
        r.hand.thumbs_up = False
        r.run(0.6)
        # 上のディスプレイでも、手を動かせばカーソルが付いてくる。
        start = r.session.controller.position.copy()
        r.hand.center = r.hand.center + np.array([0.05, 0.0])
        r.run(0.6)
        self.assertGreater(r.session.controller.position[0] - start[0], 40.0)
        r.hand.thumbs_up = True
        r.run(1.3)
        self.assertEqual(r.displays.calls, 2)
        self.assertIn("down", [s.display_switch for s in r.statuses])
        self.assertTrue(0 <= r.session.controller.position[1] < MAC.height)

    def test_fist_still_scrolls(self):
        r = Run()
        r.hand.fist = True
        r.run(0.3)
        for _ in range(20):
            r.hand.center = r.hand.center + np.array([0.0, -0.004])
            r.run(1 / FPS)
        self.assertGreater(r.scrolls(), 0)
        self.assertEqual(r.displays.calls, 0)


class NextDisplayTest(unittest.TestCase):
    def test_goes_up_then_back_down(self):
        """Mac の上と左にディスプレイがあっても、👍 は Mac と上のディスプレイを往復する。"""
        mac = Display(0, 0, 0, 1800, 1169, is_main=True)
        above = Display(1, -391, -1440, 2560, 1440)
        left = Display(2, -2311, -702, 1920, 1080)
        displays = [mac, above, left]
        self.assertEqual(next_display(displays, mac), above)
        self.assertEqual(next_display(displays, above), mac)

    def test_side_by_side_cycles(self):
        mac = Display(0, 0, 0, 1512, 982, is_main=True)
        right = Display(1, 1512, -200, 2560, 1440)
        self.assertEqual(next_display([mac, right], mac), right)
        self.assertEqual(next_display([mac, right], right), mac)

    def test_single_display(self):
        self.assertIsNone(next_display([MAC], MAC))


LOW_BOX = ((0.30, 0.62), (0.72, 0.92))


class ReachTest(unittest.TestCase):
    """横長のディスプレイでも、手が映像に写ったまま四隅まで届く。"""

    @classmethod
    def setUpClass(cls):
        cls.profile, _ = calibrate_virtual_user(
            VirtualUser(seed=5), hand=VirtualHand(center=(0.5, 0.75), frame_edge=True), box=LOW_BOX
        )

    def region_for(self, display, **args):
        fake = types.SimpleNamespace(
            args=types.SimpleNamespace(hand_speed=1.0, coverage=COVERAGE, hand_lift=0.0, **args),
            source=types.SimpleNamespace(size=(640, 480)),
            profile=self.profile,
        )
        return App._hand_region(fake, display)

    def reach(self, display, region) -> dict:
        """手をまっすぐ四方へゆっくり動かし、手が写っている間にカーソルがどこまで届いたか。"""
        out = {}
        for name, step in {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}.items():
            mapper = Mapper(region=region, screen_w=display.width, screen_h=display.height, screen_x=display.x, screen_y=display.y)
            r = Run.__new__(Run)
            r.clock, r.backend = VirtualClock(FPS), RecordingBackend()
            r.session = SyncSession(mapper, PointerController(r.backend), SessionConfig())
            r.hand = VirtualHand(center=((region[0] + region[2]) / 2, (region[1] + region[3]) / 2 + 0.1), frame_edge=True)
            r.statuses = []
            r.hand.peace = True
            r.run(3.3)
            r.hand.peace = False
            r.run(0.5)
            best = None
            for _ in range(150):
                r.hand.center = r.hand.center + np.array(step) * 0.004
                r.run(1 / FPS)
                status = r.statuses[-1]
                if status.hand is None:
                    break
                value = status.cursor[0 if step[0] else 1]
                best = value if best is None else (min(best, value) if sum(step) < 0 else max(best, value))
            out[name] = best
        return out

    def assert_reaches(self, display, region):
        reach = self.reach(display, region)
        self.assertLess(reach["left"] - display.x, 5, reach)
        self.assertGreater(reach["right"] - display.x, display.width - 6, reach)
        self.assertLess(reach["top"] - display.y, 5, reach)
        self.assertGreater(reach["bottom"] - display.y, display.height - 6, reach)

    def test_region_stays_inside_camera_frame(self):
        for display in (MAC, ABOVE, Display(2, 0, -1440, 3440, 1440), Display(3, 0, -1440, 5120, 1440)):
            x0, y0, x1, y1 = self.region_for(display)
            self.assertGreaterEqual(x0, 0.0, display)
            self.assertLessEqual(x1, 1.0, display)
            self.assertGreaterEqual(y0, 0.0, display)

    def test_wider_display_keeps_same_feel_horizontally(self):
        """縦横比の違うディスプレイでも、手を横に動かしたときと縦に動かしたときの速さの比が学習した画面と同じ。"""
        mac = self.region_for(MAC)
        wide = self.region_for(ABOVE)
        ratio_mac = (MAC.width / (mac[2] - mac[0])) / (MAC.height / (mac[3] - mac[1]))
        ratio_wide = (ABOVE.width / (wide[2] - wide[0])) / (ABOVE.height / (wide[3] - wide[1]))
        self.assertAlmostEqual(ratio_mac, ratio_wide, delta=0.02)

    def test_corners_reachable_on_every_display(self):
        for display in (MAC, ABOVE, Display(3, 0, -1440, 5120, 1440)):
            with self.subTest(display=display.describe()):
                self.assert_reaches(display, self.region_for(display))


if __name__ == "__main__":
    unittest.main()
