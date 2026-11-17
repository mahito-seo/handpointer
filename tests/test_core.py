import tempfile
import unittest
from pathlib import Path

import numpy as np

from handpointer.model import GazeModel, HeadFine, Profile, fit_head_jacobian, learn_head_fine, learn_winks
from handpointer.pointer import FOLLOW, LOCK, GazePointer, PointerConfig
from handpointer.winks import WinkConfig, WinkDetector


class GazeModelTest(unittest.TestCase):
    def test_fit_recovers_mapping_with_head_compensation(self):
        rng = np.random.default_rng(0)
        targets = rng.uniform(0, 1, (400, 2))
        head = rng.normal(0, 3, (400, 2))
        J = np.array([[-0.01, 0.0], [0.0, -0.012]])
        eye = (targets - 0.5) * [0.4, 0.2] + head @ J.T + rng.normal(0, 0.002, (400, 2))
        model = GazeModel(head_jacobian=J.tolist())
        model.fit(eye, head, targets)
        error = np.abs(model.predict(eye, head) - targets).mean()
        self.assertLess(error, 0.03)

    def test_jacobian_from_head_moves(self):
        rng = np.random.default_rng(1)
        head = rng.normal(0, 5, (200, 2))
        J = np.array([[-0.01, 0.002], [0.001, -0.015]])
        eye = 0.1 + head @ J.T
        np.testing.assert_allclose(fit_head_jacobian(eye, head), J, atol=1e-9)


class HeadFineTest(unittest.TestCase):
    def test_basis_follows_learned_directions(self):
        # この人は右を向くと yaw が下がり、上を向くと pitch が上がる。
        neutral = np.zeros((10, 2))
        moves = {
            "right": np.full((10, 2), [-10.0, 0.0]),
            "left": np.full((10, 2), [10.0, 0.0]),
            "up": np.full((10, 2), [0.0, 6.0]),
            "down": np.full((10, 2), [0.0, -6.0]),
        }
        basis = learn_head_fine(neutral, moves).basis()
        np.testing.assert_allclose(basis @ [-10.0, 0.0], [1.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(basis @ [0.0, 6.0], [0.0, -1.0], atol=1e-9)  # 上 = 画面の y が減る


class WinkTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        open_scores = {"eyeBlinkLeft": rng.uniform(0.02, 0.15, 300), "eyeBlinkRight": rng.uniform(0.02, 0.15, 300)}
        # 鏡像の取り違えを想定し、利用者の右目が eyeBlinkLeft に出る場合を学習させる。
        winks = {
            "right": {"eyeBlinkLeft": rng.uniform(0.7, 0.9, 40), "eyeBlinkRight": rng.uniform(0.2, 0.35, 40)},
            "left": {"eyeBlinkLeft": rng.uniform(0.2, 0.35, 40), "eyeBlinkRight": rng.uniform(0.7, 0.9, 40)},
        }
        self.report = learn_winks(open_scores, winks)
        self.detector = WinkDetector(self.report.thresholds, WinkConfig(min_hold=0.15, pause_hold=1.0))

    def feed(self, frames):
        out = []
        for t, right, left in frames:
            out.append(self.detector.update(t, {"eyeBlinkLeft": right, "eyeBlinkRight": left}))
        return out

    def test_learns_key_mapping(self):
        self.assertEqual(self.report.thresholds.key, {"right": "eyeBlinkLeft", "left": "eyeBlinkRight"})
        self.assertFalse(self.report.swapped_guess)

    def test_right_wink_clicks_once(self):
        frames = [(i / 30, 0.8, 0.25) for i in range(20)] + [(0.7 + i / 30, 0.05, 0.05) for i in range(5)]
        clicks = [r.click for r in self.feed(frames) if r.click]
        self.assertEqual(clicks, ["right"])

    def test_blink_does_not_click(self):
        frames = [(0.0, 0.05, 0.05), (0.033, 0.8, 0.3), (0.066, 0.85, 0.85), (0.1, 0.9, 0.9), (0.133, 0.3, 0.3), (0.166, 0.05, 0.05)]
        results = self.feed(frames)
        self.assertFalse(any(r.click for r in results))
        self.assertTrue(any(r.frozen for r in results))

    def test_long_close_toggles_pause(self):
        frames = [(i / 30, 0.85, 0.85) for i in range(40)]
        self.assertEqual(sum(r.pause_toggle for r in self.feed(frames)), 1)


class PointerTest(unittest.TestCase):
    def make(self):
        basis = HeadFine(right=[10.0, 0.0], up=[0.0, 10.0]).basis()
        return GazePointer(basis, (0, 0, 1920, 1080), PointerConfig(head_range=100.0, head_deadzone=0.0))

    def test_fixation_locks_then_head_moves_finely(self):
        p = self.make()
        rng = np.random.default_rng(3)
        t = 0.0
        for _ in range(15):
            t += 1 / 30
            p.update(t, np.array([800.0, 500.0]) + rng.normal(0, 15, 2), np.zeros(2), False)
        self.assertEqual(p.mode, LOCK)
        anchor = p.anchor.copy()
        # 視線は揺れたまま、顔を「少し」の半分だけ右へ向ける。
        for _ in range(5):
            t += 1 / 30
            cursor = p.update(t, anchor + rng.normal(0, 30, 2), np.array([5.0, 0.0]), False)
        np.testing.assert_allclose(cursor - anchor, [50.0, 0.0], atol=1e-6)

    def test_saccade_unlocks(self):
        p = self.make()
        t = 0.0
        for _ in range(15):
            t += 1 / 30
            p.update(t, np.array([800.0, 500.0]), np.zeros(2), False)
        for _ in range(8):
            t += 1 / 30
            cursor = p.update(t, np.array([200.0, 200.0]), np.zeros(2), False)
        self.assertEqual(p.mode, FOLLOW)
        np.testing.assert_allclose(cursor, [200.0, 200.0])

    def test_freeze_rewinds_and_holds(self):
        p = self.make()
        t = 0.0
        for i in range(10):
            t += 1 / 30
            p.update(t, np.array([100.0 + i * 50, 300.0]), np.zeros(2), False)
        t += 1 / 30
        before = p._history_at(t - 0.12).copy()
        frozen = p.update(t, np.array([1500.0, 900.0]), np.zeros(2), True)
        np.testing.assert_allclose(frozen, before)


class ProfileTest(unittest.TestCase):
    def test_round_trip_and_adapt(self):
        profile = Profile(screen=[0, 0, 1000, 800])
        rng = np.random.default_rng(4)
        for _ in range(50):
            target = rng.uniform(0, 1, 2)
            profile.samples.append([*(target - 0.5) * 0.3, 0.0, 0.0, *target, 1.0])
        profile.refit()
        profile.add_adapt_sample(np.array([0.0, 0.0]), np.zeros(2), np.array([0.5, 0.5]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            profile.save(path)
            loaded = Profile.load(path)
        self.assertEqual(len(loaded.adapt), 1)
        np.testing.assert_allclose(loaded.gaze.predict(np.zeros(2), np.zeros(2)), [0.5, 0.5], atol=0.02)


if __name__ == "__main__":
    unittest.main()


class CalibrationLayoutTest(unittest.TestCase):
    def test_camera_preview_never_covers_a_point(self):
        """学習の画面で、カメラの小さな映像がどの点にも重ならない（以前は右下の点が隠れていた）。"""
        import numpy as np

        from handpointer import calibration as C

        cal = C.Calibrator(None, None, (0, 0, 1800, 1169))
        cal._frame = np.full((480, 640, 3), 90, np.uint8)
        cal._obs, cal._hands = None, []
        for kind, points in (("point", C.GAZE_POINTS + C.CHECK_POINTS), ("hand", C.HAND_POINTS)):
            for target in points:
                cal.cue = (kind, target)
                img = cal._canvas()
                cal._draw_status(img)
                x, y = cal._px(target)
                patch = img[max(y - 30, 0) : y + 30, max(x - 30, 0) : x + 30]
                self.assertFalse((patch == 90).all(axis=2).any(), (kind, target))
