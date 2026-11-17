"""手の動かす範囲の学習と、それを使った手と画面の対応を確かめる。

仮想の手は、膝の上で動かすような低く狭い範囲（元の handpointer の既定の有効領域とずれた範囲）で、
画面の点を指すつもりで手を動かす。
"""

import unittest

import numpy as np

from handpointer.controller import PointerController
from handpointer.mapping import Mapper
from handpointer.controller import ControllerConfig
from handpointer.model import fit_hand_region, lift_region, scale_region, widen_region
from handpointer.mouse_backend import RecordingBackend
from handpointer.session import Session, SessionConfig, State
from handpointer.simulate import CuedHandTracker, VirtualClock, VirtualHand, VirtualUser, calibrate_virtual_user

FPS = 30
BOX = ((0.35, 0.62), (0.68, 0.86))  # 楽に動かせる手首の範囲（低く狭い）
SCREEN = (0, 0, 1512, 982)


class HandSession:
    def __init__(self, mapper: Mapper, scroll_gain: float = 1.0) -> None:
        self.clock = VirtualClock(FPS)
        self.backend = RecordingBackend()
        controller = PointerController(self.backend, ControllerConfig(scroll_gain=scroll_gain))
        self.session = Session(mapper, controller, SessionConfig())
        self.hand = VirtualHand(center=np.mean(BOX, axis=0))
        self.statuses = []
        self.hand.peace = True
        self.run(3.3)
        self.hand.peace = False
        self.run(0.5)

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds * FPS))):
            self.clock.tick()
            self.statuses.append(self.session.update(self.hand.observe(), self.clock()))

    def point_at(self, target, seconds: float = 0.8) -> np.ndarray:
        """利用者が画面の点 target を指すつもりで、手首を楽な範囲の中の対応する位置へ動かす。"""
        wrist = CuedHandTracker(self.hand, self.clock, BOX).wrist_for(target)
        start = self.hand.center.copy()
        frames = int(0.3 * FPS)
        for k in range(1, frames + 1):
            self.hand.center = start + (wrist - start) * k / frames
            self.run(1 / FPS)
        self.run(seconds)
        return self.session.controller.position.copy()


def screen_mapper(region) -> Mapper:
    return Mapper(region=tuple(region), screen_w=SCREEN[2], screen_h=SCREEN[3])


def default_mapper() -> Mapper:
    return Mapper.auto(cam_aspect=4 / 3, screen_w=SCREEN[2], screen_h=SCREEN[3], coverage=0.55)


class HandRangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile, cls.calibrator = calibrate_virtual_user(
            VirtualUser(seed=11), hand=VirtualHand(center=(0.5, 0.75)), box=BOX
        )

    def test_learns_a_region(self):
        region = self.profile.hand_region
        self.assertIsNotNone(region)
        x0, y0, x1, y1 = region
        self.assertLess(x0, x1)
        self.assertLess(y0, y1)

    def test_learned_range_reaches_every_corner(self):
        """楽な範囲で手を動かすだけで、画面の四隅と中央を狙ったとおりに指せる。"""
        h = HandSession(screen_mapper(self.profile.hand_region))
        for target in ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9), (0.5, 0.5), (0.3, 0.7)):
            cursor = h.point_at(target)
            expected = np.array(target) * (SCREEN[2], SCREEN[3])
            self.assertLess(np.linalg.norm(cursor - expected), 40.0, target)

    def test_default_range_does_not_match_this_hand(self):
        """元の handpointer の既定の範囲のままだと、同じ手の動きで狙った所を指せない（上の端に届かない）。"""
        h = HandSession(default_mapper())
        errors = []
        for target in ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)):
            cursor = h.point_at(target)
            errors.append(float(np.linalg.norm(cursor - np.array(target) * (SCREEN[2], SCREEN[3]))))
        self.assertGreater(max(errors), 250.0)

    def test_speed_scales_movement(self):
        """--hand-speed 2 で、同じ手の動きのカーソルの移動量が 2 倍になる。"""
        moved = []
        for speed in (1.0, 2.0):
            h = HandSession(screen_mapper(scale_region(self.profile.hand_region, speed)))
            a = h.point_at((0.45, 0.5))
            b = h.point_at((0.55, 0.5))
            moved.append(float(b[0] - a[0]))
        self.assertAlmostEqual(moved[1] / moved[0], 2.0, delta=0.25)

    def test_learned_range_follows_hand_without_jumps(self):
        """楽な範囲の中で手を動かしても、画面の端に張り付いてから急に動き出すことがない。"""
        h = HandSession(screen_mapper(self.profile.hand_region))
        h.point_at((0.5, 0.5))
        start = len(h.statuses)
        h.point_at((0.5, 0.95), 0.3)
        h.point_at((0.5, 0.5), 0.3)
        path = np.array([s.cursor for s in h.statuses[start:]])
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        self.assertLess(steps.max(), 120.0)
        self.assertIs(h.statuses[-1].state, State.ACTIVE)

    def test_narrow_range_is_widened_to_limit_sensitivity(self):
        """狭すぎる範囲は広げて、感度が元の handpointer の約 1.4 倍を超えないようにする（app.py の MIN_HAND_HEIGHT）。"""
        narrow = self.profile.hand_region
        self.assertLess(narrow[3] - narrow[1], 0.4)
        x0, y0, x1, y1 = widen_region(narrow, 0.40, 4 / 3, SCREEN[2] / SCREEN[3])
        self.assertAlmostEqual(y1 - y0, 0.40)
        self.assertAlmostEqual((x0 + x1) / 2, (narrow[0] + narrow[2]) / 2)
        default = default_mapper().region
        self.assertAlmostEqual((default[2] - default[0]) / (x1 - x0), (default[3] - default[1]) / (y1 - y0), places=6)

    def test_scroll_amount_matches_handpointer(self):
        """手の範囲が狭くても、同じ手の動きでスクロールする量は元の handpointer と同じ。"""
        totals = {}
        region = widen_region(self.profile.hand_region, 0.40, 4 / 3, SCREEN[2] / SCREEN[3])
        for name, mapper, gain in (
            ("元の handpointer", default_mapper(), 1.0),
            ("learned", screen_mapper(region), (region[3] - region[1]) / 0.55),
        ):
            h = HandSession(mapper, scroll_gain=gain)
            h.hand.fist = True
            h.run(0.4)
            start = h.hand.center.copy()
            for k in range(1, 19):
                h.hand.center = start + np.array([0.0, 0.08]) * k / 18
                h.run(1 / FPS)
            h.run(0.3)
            totals[name] = sum(e[1][1] for e in h.backend.events if e[0] == "scroll")
        self.assertGreater(abs(totals["元の handpointer"]), 50.0)
        self.assertAlmostEqual(totals["learned"] / totals["元の handpointer"], 1.0, delta=0.1)

    def test_fit_rejects_bad_input(self):
        self.assertIsNone(fit_hand_region(np.zeros((2, 2)), np.zeros((2, 2))))  # 点が足りない
        targets = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9], [0.5, 0.5]])
        self.assertIsNone(fit_hand_region(np.full((5, 2), 0.5), targets))  # 手が動いていない
        mirrored = np.column_stack([1.0 - targets[:, 0], targets[:, 1]]) * 0.3 + 0.3
        self.assertIsNone(fit_hand_region(mirrored, targets))  # 左右が逆

    def test_hand_missing_falls_back_to_default(self):
        """手が写らないまま学習を終えると、範囲は決めず元の handpointer の既定を使う。"""
        hand = VirtualHand(center=(0.5, 0.75))
        hand.visible = False
        profile, _ = calibrate_virtual_user(VirtualUser(seed=3), hand=hand, box=BOX)
        self.assertIsNone(profile.hand_region)


if __name__ == "__main__":
    unittest.main()


LOW_BOX = ((0.35, 0.66), (0.68, 0.97))  # 画面の下を指すと手首が映像の下端を越える人


class BottomEdgeTest(unittest.TestCase):
    """Mac の内蔵カメラは下が写りにくい。画面の下のほうを指すと手首が見切れて手を見失う。"""

    @classmethod
    def setUpClass(cls):
        cls.profile, _ = calibrate_virtual_user(
            VirtualUser(seed=11), hand=VirtualHand(center=(0.5, 0.75), frame_edge=True), box=LOW_BOX
        )

    def lowest_visible_cursor(self, region) -> float:
        """手が写っている間に、カーソルをどこまで下へ運べたか。"""
        h = HandSession(screen_mapper(region))
        h.hand.frame_edge = True
        tracker = CuedHandTracker(h.hand, h.clock, LOW_BOX)
        lowest = 0.0
        for k in range(0, 31):
            h.hand.center = tracker.wrist_for((0.5, 0.5 + 0.55 * k / 30))  # ゆっくり下へ
            h.run(2 / FPS)
            status = h.statuses[-1]
            if status.hand is not None:
                lowest = max(lowest, float(status.cursor[1]))
        return lowest

    def test_learns_hand_height_below_pointer(self):
        """基準の点から手のいちばん下までの高さを学習する（合成の手では約 0.23）。"""
        self.assertAlmostEqual(self.profile.hand_below, 0.226, delta=0.02)

    def test_skips_points_where_hand_is_cut_off(self):
        """下の段で手が写らなくなっても、学習は止まらず範囲を決められる。"""
        self.assertIsNotNone(self.profile.hand_region)

    def test_lift_makes_bottom_reachable(self):
        """対応を上へずらすと、手が写ったまま画面のいちばん下まで届く（ずらさないと手前で見失う）。"""
        region = widen_region(self.profile.hand_region, 0.40, 4 / 3, SCREEN[2] / SCREEN[3])
        lifted = lift_region(region, 1.0 - self.profile.hand_below - 0.03)
        self.assertLess(lifted[3], region[3])
        self.assertAlmostEqual(lifted[3] - lifted[1], region[3] - region[1])  # 大きさ（感度）は変えない
        self.assertLess(self.lowest_visible_cursor(region), SCREEN[3] * 0.85)
        self.assertGreater(self.lowest_visible_cursor(lifted), SCREEN[3] - 5)

    def test_lift_does_nothing_when_already_reachable(self):
        region = (0.3, 0.2, 0.7, 0.6)
        self.assertEqual(lift_region(region, 0.74), region)
