"""目線と手の融合操作を、仮想の利用者と仮想の手で確かめる。

  見て、つまむ             視線で狙い、手元でつまんで離すとクリック
  つまんで、指で詰める     つまんだまま手を動かすと、カーソルが細かく動く

手は膝や机の上に置いた想定で、画面の下のほうに小さく写る（VirtualHand の既定）。
"""

import unittest

import numpy as np

from handpointer.mouse_backend import BUTTON_LEFT, BUTTON_RIGHT
from handpointer.simulate import VirtualHand, VirtualUser, calibrate_virtual_user
from handpointer.targets import Target
from tests.test_simulation import FPS, FakeFinder, Scenario


class HandScenario(Scenario):
    def __init__(self, profile, user, targets=None, hand=None) -> None:
        super().__init__(profile, user, targets)
        self.hand = hand or VirtualHand()

    def close_fingers(self, finger: str = "index", seconds: float = 0.2) -> None:
        """指を開いた状態から seconds かけてつまむ。"""
        self.hand.finger = finger
        frames = max(int(seconds * FPS), 2)
        for gap in np.linspace(1.0, 0.15, frames):
            self.hand.gap = float(gap)
            self.run(1 / FPS)

    def open_fingers(self, seconds: float = 0.2) -> None:
        frames = max(int(seconds * FPS), 2)
        for gap in np.linspace(0.15, 1.0, frames):
            self.hand.gap = float(gap)
            self.run(1 / FPS)

    def tap(self, finger: str = "index") -> None:
        self.close_fingers(finger)
        self.run(0.1)
        self.open_fingers()
        self.run(0.3)

    def slide_to(self, target, seconds: float, gain: float = 0.25) -> None:
        """つまんだまま、カーソルを見ながら手をずれの向きへ少しずつ動かす（人の操作のまね）。"""
        target = np.asarray(target, dtype=np.float64)
        fine_gain = self.runtime.pinch.cfg.fine_gain

        def each():
            if self.shown is None:
                return
            error = target - self.shown
            self.hand.move_iso(gain * error / fine_gain * self.hand.palm_size())

        self.run(seconds, each)


class FusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile, _ = calibrate_virtual_user(VirtualUser(seed=11))

    def scenario(self, targets=None, hand=None, **overrides) -> HandScenario:
        user = VirtualUser(**{"seed": 99, **overrides})
        return HandScenario(self.profile, user, targets, hand)

    # ---- 1. 見て、つまむ ---------------------------------------------

    def test_look_and_pinch_clicks_on_release(self):
        s = self.scenario()
        s.look((640, 380), 1.0)
        s.close_fingers()
        s.run(0.3)
        self.assertEqual(s.clicks, [])  # つまんだだけではまだ押さない
        s.open_fingers()
        s.run(0.2)
        self.assertEqual([c[0] for c in s.clicks], [BUTTON_LEFT])
        self.assertLess(np.linalg.norm(s.clicks[0][1] - (640, 380)), 45.0)

    def test_closing_fingers_does_not_shift_cursor(self):
        """指を閉じる動きで手の landmark が動いても、カーソルは閉じ始めた位置のまま。"""
        s = self.scenario()
        s.look((900, 500), 1.2)
        before = s.shown.copy()
        s.tap()
        self.assertLess(np.linalg.norm(s.clicks[0][1] - before), 3.0)

    def test_gaze_is_ignored_while_pinching(self):
        """つまんでいる間に別の場所を見ても、カーソルは動かない。"""
        s = self.scenario()
        s.look((500, 300), 1.0)
        s.close_fingers()
        held = s.shown.copy()
        s.look((1300, 850), 0.8)
        self.assertLess(np.linalg.norm(s.shown - held), 3.0)
        s.open_fingers()
        self.assertLess(np.linalg.norm(s.clicks[0][1] - held), 3.0)

    def test_pinch_with_assist_clicks_button_center(self):
        button = Target(898.0, 403.0, 14.0, 14.0, "AXButton")
        s = self.scenario(targets=FakeFinder([button]))
        s.look(button.center + (34, -28), 1.0)
        s.tap()
        np.testing.assert_allclose(s.clicks[0][1], button.center, atol=1.0)

    def test_middle_pinch_right_clicks(self):
        s = self.scenario()
        s.look((700, 600), 1.0)
        s.tap("middle")
        self.assertEqual([c[0] for c in s.clicks], [BUTTON_RIGHT])

    def test_two_quick_pinches_double_click(self):
        s = self.scenario()
        s.look((700, 400), 1.0)
        for _ in range(2):
            s.close_fingers(seconds=0.1)
            s.run(0.05)
            s.open_fingers(seconds=0.1)
        s.run(0.3)
        self.assertEqual([(c[0], c[2]) for c in s.clicks], [(BUTTON_LEFT, 1), (BUTTON_LEFT, 2)])

    # ---- 2. つまんで、指で詰める -------------------------------------

    def test_pinch_and_slide_reaches_small_button(self):
        """視線だけでは届かないボタンへ、つまんだまま手を動かして寄せ、離して押す。"""
        s = self.scenario()
        button = np.array([905.0, 410.0])
        s.look(button + (60, -45), 1.0)  # 狙った点からずれた所を見てしまう
        s.close_fingers()
        self.assertGreater(np.linalg.norm(s.shown - button), 30.0)
        s.slide_to(button, 1.5)
        self.assertLess(np.linalg.norm(s.shown - button), 2.0)
        s.open_fingers()
        self.assertEqual([c[0] for c in s.clicks], [BUTTON_LEFT])
        self.assertLess(np.linalg.norm(s.clicks[0][1] - button), 2.0)

    def test_fine_movement_is_scaled_down(self):
        """手のひら 1 つぶん動かすと fine_gain px だけ動く。手の動きよりずっと小さい。"""
        s = self.scenario()
        s.look((700, 450), 1.0)
        s.close_fingers()
        start = s.shown.copy()
        size = s.hand.palm_size()
        for _ in range(10):  # 手のひらの 1/2 だけ右へ、ゆっくり
            s.hand.move_iso((0.05 * size, 0.0))
            s.run(1 / FPS)
        s.run(0.4)
        moved = s.shown - start
        gain = s.runtime.pinch.cfg.fine_gain
        np.testing.assert_allclose(moved, [0.5 * gain, 0.0], atol=6.0)

    def test_hand_low_and_small_in_frame_still_works(self):
        """手が画面の下端近くに小さく写っていても（膝の上）、つまみを判定できる。"""
        s = self.scenario(hand=VirtualHand(center=(0.75, 0.93), scale=0.08))
        s.look((600, 500), 1.0)
        s.tap()
        self.assertEqual([c[0] for c in s.clicks], [BUTTON_LEFT])

    # ---- 誤操作しないこと ---------------------------------------------

    def test_making_a_fist_does_not_click(self):
        s = self.scenario()
        s.look((600, 450), 1.0)
        for _ in range(3):
            s.hand.fist = True
            s.run(0.4)
            s.hand.fist = False
            s.run(0.4)
        self.assertEqual(s.clicks, [])

    def test_hand_leaving_frame_while_pinched_cancels(self):
        """つまんだまま手が画面から外れたら、どこで離したか分からないので押さない。"""
        s = self.scenario()
        s.look((600, 450), 1.0)
        s.close_fingers()
        s.hand.visible = False
        s.run(0.6)
        s.hand.visible = True
        s.hand.gap = 1.0
        s.run(0.5)
        self.assertEqual(s.clicks, [])

    def test_no_hand_falls_back_to_gaze_and_wink(self):
        """手が写っていなくても、目線とウィンクで操作できる。"""
        s = self.scenario()
        s.hand.visible = False
        s.look((800, 300), 1.0)
        self.assertLess(np.linalg.norm(s.shown - (800, 300)), 45.0)
        s.wink("left")
        self.assertEqual([c[0] for c in s.clicks], [BUTTON_LEFT])

    # ---- 使いながらの学習 ---------------------------------------------

    def test_finger_corrected_clicks_teach_gaze_model(self):
        """指で位置を直してから押すと、その位置を正解として視線モデルを当て直す。"""
        s = self.scenario()
        s.user.eye_offset = (s.user.eye_offset[0] + 0.025, s.user.eye_offset[1])  # 座り直してずれた
        probe = np.array([760.0, 300.0])

        def gaze_error():
            samples = []
            s.user.look_at_px(probe)
            for _ in range(30):
                obs = s.user.observe()
                profile = s.runtime.profile
                samples.append(profile.to_screen(profile.gaze.predict(obs.eye, obs.head)))
            return float(np.linalg.norm(np.median(samples, axis=0) - probe))

        before = gaze_error()
        rng = np.random.default_rng(5)
        for _ in range(10):
            target = rng.uniform([150, 120], [1360, 860])
            s.look(target, 1.0)
            s.close_fingers()
            s.slide_to(target, 1.2)
            s.open_fingers()
            s.run(0.3)
        self.assertEqual(len(s.clicks), 10)
        self.assertGreaterEqual(s.runtime.adapted, 9)
        self.assertLess(gaze_error(), before * 0.6)


if __name__ == "__main__":
    unittest.main()
