"""仮想の利用者（目と頭のモック）で、学習から操作までを通して確かめる。

カメラ・顔検出器・マウスの代わりに simulate.VirtualUser と RecordingBackend を使い、
時刻は仮想の時計で進める。実時間は待たない。

カメラは 30 Hz、カーソルの出力は 120 Hz で回す。実際と同じく、出力側は
カメラ 1 フレームの間に 4 回動く。
"""

import copy
import unittest

import numpy as np

from handpointer.mouse_backend import BUTTON_LEFT, BUTTON_RIGHT, RecordingBackend
from handpointer.pointer import FOLLOW, LOCK
from handpointer.runtime import Runtime
from handpointer.simulate import VirtualClock, VirtualUser, calibrate_virtual_user
from handpointer.targets import Target

FPS = 30
TICKS = 4  # カメラ 1 フレームあたりの出力の回数（120 Hz）


class FakeFinder:
    """画面上に置いた部品を返す。TargetFinder の代わり。"""

    def __init__(self, targets):
        self.targets = list(targets)

    def look(self, point, radius):
        pass

    def nearby(self, point, radius):
        return self.targets


class Scenario:
    """仮想の利用者を 1 フレームずつ動かし、Runtime に観測を渡す。"""

    def __init__(self, profile, user: VirtualUser, targets=None) -> None:
        self.user = user
        self.clock = VirtualClock(FPS)
        self.backend = RecordingBackend()
        self.runtime = Runtime(copy.deepcopy(profile), self.backend, log=lambda *_: None, targets=targets)
        self.clicks = []
        self.output = []  # 120 Hz で出したカーソル位置
        self.fine = np.zeros(2)  # 微調整で向けている量（「少し」を 1 とする）
        self.hand = None  # simulate.VirtualHand。置くと手の検出結果も渡す
        self.results = []

    @property
    def cursor(self):
        """カメラ側が決めた目標位置。"""
        return self.runtime.pointer.cursor

    @property
    def shown(self):
        """実際に出したカーソルの位置。"""
        return self.runtime.motion.position

    def run(self, seconds: float, each=None) -> None:
        for _ in range(int(round(seconds * FPS))):
            self.clock.tick()
            if each:
                each()
            now = self.clock()
            hands = self.hand.observe() if self.hand is not None else None
            result = self.runtime.step(now, self.user.observe(), hands)
            self.results.append(result)
            if result.click:
                self.clicks.append(result.click)
            for k in range(TICKS):
                position = self.runtime.motion.tick(now + k / (FPS * TICKS))
                if position is not None:
                    self.output.append(position.copy())

    def look(self, point, seconds: float) -> None:
        self.user.look_at_px(point)
        self.run(seconds)

    def close_eyes(self, right: float, left: float, seconds: float) -> None:
        """まぶたを 3 フレームかけて閉じ、保ち、3 フレームかけて開ける。"""
        for level in (0.33, 0.66):
            self.user.close(right=right * level, left=left * level)
            self.run(1 / FPS)
        self.user.close(right=right, left=left)
        self.run(seconds)
        for level in (0.66, 0.33, 0.0):
            self.user.close(right=right * level, left=left * level)
            self.run(1 / FPS)

    def wink(self, eye: str, seconds: float = 0.3) -> None:
        self.close_eyes(right=1.0 if eye == "right" else 0.0, left=1.0 if eye == "left" else 0.0, seconds=seconds)
        self.run(0.4)

    def adjust_with_head(self, target, seconds: float, gain: float = 0.06) -> None:
        """カーソルを見ながら、ずれている向きへ顔を少しずつ向ける（人の操作のまね）。"""
        target = np.asarray(target, dtype=np.float64)

        def each():
            if self.shown is None:
                return
            error = target - self.shown
            # 右へずれていれば右へ、下へずれていれば下へ（= 上の逆）向ける。
            self.fine += gain * np.array([error[0], -error[1]]) / 160.0
            self.user.turn(right=self.fine[0], up=self.fine[1])

        self.run(seconds, each)


class SimulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.user_template = dict(seed=11)
        cls.profile, cls.calibrator = calibrate_virtual_user(VirtualUser(**cls.user_template))

    def scenario(self, targets=None, **overrides) -> Scenario:
        user = VirtualUser(**{**self.user_template, "seed": 99, **overrides})
        return Scenario(self.profile, user, targets)

    # ---- 学習 ---------------------------------------------------------

    def test_calibration_learns_this_user(self):
        user = VirtualUser(**self.user_template)
        profile = self.profile
        self.assertIsNotNone(profile)
        self.assertLess(profile.validation_error_px, 40.0)
        # 右目は eyeBlinkLeft に出る人。名前ではなく実際のウィンクから対応を覚えている。
        self.assertEqual(profile.wink.key, user.blink_key)
        # 「少し右」「少し上」の回転が、画面の右・上 1 単位に変換される。
        basis = profile.head.basis()
        np.testing.assert_allclose(basis @ np.array(user.right_turn), [1.0, 0.0], atol=0.1)
        np.testing.assert_allclose(basis @ np.array(user.up_turn), [0.0, -1.0], atol=0.1)
        # 顔を向けたときの瞳のずれ（頭の補正）も覚えている。
        np.testing.assert_allclose(profile.gaze.head_jacobian, user.head_coupling, atol=0.003)
        self.assertEqual(self.calibrator._warnings(profile, profile.validation_error_px)[0],
                         "白い点が実際の位置、水色の輪が推定した位置")

    def test_calibration_learns_gaze_noise(self):
        """視線の揺れの大きさを学習している。

        仮想の利用者は瞳が横に 0.36、縦に 0.15 しか動かないので、同じ瞳の揺れでも
        画面上では横に約 10.5px、縦に約 16px になる。顔の向きの揺れも少し加わる。
        """
        sigma = np.sqrt(np.diag(self.profile.gaze_noise))
        self.assertTrue(8.0 < sigma[0] < 18.0 and 12.0 < sigma[1] < 26.0, sigma)
        noisy, _ = calibrate_virtual_user(VirtualUser(seed=3, noise_eye=0.006))
        # 瞳の揺れは 2.4 倍にしたが、顔の向きの揺れは同じなので全体では 1.5 倍を超えれば足りる。
        self.assertGreater(np.sqrt(np.diag(noisy.gaze_noise)).mean(), sigma.mean() * 1.5)

    # ---- 視線での移動 -------------------------------------------------

    def test_cursor_follows_gaze_across_screen(self):
        s = self.scenario()
        for point in ((300, 200), (1200, 780), (760, 500), (150, 850)):
            s.look(point, 1.2)
            self.assertLess(np.linalg.norm(s.shown - point), 45.0, point)
        self.assertEqual(s.clicks, [])

    def test_turning_head_while_looking_keeps_cursor_near_gaze(self):
        """顔を向けても、見ている場所が同じなら追従中のカーソルは大きくずれない（頭の補正）。"""
        s = self.scenario()
        s.look((760, 490), 1.0)
        s.runtime.pointer._follow()  # 固定を外し、視線の推定そのものを見る
        s.runtime.pointer.cfg.fix_time = 1e9
        s.user.turn(right=0.7, up=-0.5)
        s.run(1.0)
        self.assertEqual(s.runtime.pointer.mode, FOLLOW)
        self.assertLess(np.linalg.norm(s.cursor - (760, 490)), 45.0)

    # ---- 滑らかさ -----------------------------------------------------

    def test_fixation_is_steady(self):
        """1 点を見続けているとき、出力のカーソルはほとんど揺れない。"""
        s = self.scenario()
        s.runtime.pointer.cfg.fix_time = 1e9  # 固定に頼らず、均し方だけで確かめる
        s.look((700, 450), 1.5)
        start = len(s.output)
        s.run(2.0)
        shown = np.array(s.output[start:])
        steps = np.linalg.norm(np.diff(shown, axis=0), axis=1)
        self.assertLess(shown.std(axis=0).max(), 3.0)
        self.assertLess(steps.max(), 1.5)  # 1/120 秒で 1.5px を超えて動かない

    def test_saccade_glides_without_teleport_or_overshoot(self):
        """遠くを見たとき、瞬間移動せず、行き過ぎもせずに 0.4 秒ほどで着く。"""
        s = self.scenario()
        start_point, end_point = np.array([300.0, 300.0]), np.array([1200.0, 700.0])
        s.look(start_point, 1.5)
        begin = len(s.output)
        s.look(end_point, 1.2)
        path = np.array(s.output[begin:])
        total = np.linalg.norm(end_point - start_point)
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        # 1 回の出力で全体の 1 割を超えて飛ばない（= 少なくとも 10 段階以上に分けて動く）。
        self.assertLess(steps.max(), 0.10 * total)
        # 落ち着いた位置を、進む向きに沿って 10px 以上超えない。
        # 落ち着いた位置そのものは学習の誤差だけ end_point からずれるので、そちらで測る。
        final = path[-24:].mean(axis=0)
        direction = (final - start_point) / np.linalg.norm(final - start_point)
        progress = (path - start_point) @ direction
        self.assertLess(progress.max(), np.linalg.norm(final - start_point) + 10.0)
        # 0.5 秒以内に 30px 以内まで寄る。
        arrived = np.nonzero(np.linalg.norm(path - final, axis=1) < 30.0)[0]
        self.assertTrue(len(arrived))
        self.assertLess(arrived[0] / (FPS * TICKS), 0.5)

    def test_single_frame_glitch_is_ignored(self):
        """瞳の landmark が 1 フレームだけ跳ねても、カーソルは跳ばない。"""
        s = self.scenario()
        s.runtime.pointer.cfg.fix_time = 1e9
        s.look((700, 450), 1.5)
        before = s.shown.copy()
        start = len(s.output)
        s.user.glitch = np.array([0.08, -0.05])  # 画面の約 300px ぶん
        s.run(0.5)
        drift = np.linalg.norm(np.array(s.output[start:]) - before, axis=1).max()
        self.assertLess(drift, 10.0)

    # ---- 狙いの部品への吸い寄せ（AI 補助） ---------------------------

    def test_assist_snaps_to_small_button(self):
        """視線がずれていても、近くの小さなボタンの中心へ寄せる。顔で直す必要がない。"""
        button = Target(898.0, 403.0, 14.0, 14.0, "AXButton")
        s = self.scenario(targets=FakeFinder([button, Target(0, 0, 1512, 982, "AXScrollArea")]))
        s.look(button.center + (34, -28), 1.0)
        self.assertEqual(s.runtime.pointer.mode, LOCK)
        self.assertTrue(s.runtime.pointer.snapped)
        np.testing.assert_allclose(s.cursor, button.center)
        self.assertLess(np.linalg.norm(s.shown - button.center), 2.0)
        s.wink("left")
        self.assertEqual([c[0] for c in s.clicks], [BUTTON_LEFT])
        np.testing.assert_allclose(s.clicks[0][1], button.center)

    def test_assist_picks_the_button_being_looked_at(self):
        """並んだボタンのうち、視線にいちばん近いものを選ぶ。"""
        row = [Target(600.0 + 40 * i, 500.0, 28.0, 22.0, "AXButton") for i in range(6)]
        s = self.scenario(targets=FakeFinder(row))
        s.look(row[3].center + (6, 4), 1.0)
        np.testing.assert_allclose(s.cursor, row[3].center)

    def test_assist_ignores_far_and_large_targets(self):
        far = Target(1300.0, 100.0, 20.0, 20.0, "AXButton")
        large = Target(400.0, 300.0, 600.0, 400.0, "AXButton")
        s = self.scenario(targets=FakeFinder([far, large]))
        s.look((700, 450), 1.0)
        self.assertEqual(s.runtime.pointer.mode, LOCK)
        self.assertFalse(s.runtime.pointer.snapped)
        self.assertLess(np.linalg.norm(s.cursor - (700, 450)), 45.0)

    # ---- 顔の向きでの微調整 -------------------------------------------

    def test_head_fine_adjust_reaches_small_button_and_left_clicks(self):
        s = self.scenario()
        button = np.array([905.0, 410.0])  # 部品の情報が取れない場所の小さなボタン
        # 人は狙った点から少しずれた所を見てしまう。視線だけでは届かない。
        s.look(button + (34, -28), 1.0)
        self.assertEqual(s.runtime.pointer.mode, LOCK)
        self.assertGreater(np.linalg.norm(s.cursor - button), 20.0)

        s.adjust_with_head(button, 2.5)
        self.assertEqual(s.runtime.pointer.mode, LOCK)
        self.assertLess(np.linalg.norm(s.shown - button), 6.0)

        s.wink("left")
        self.assertEqual([c[0] for c in s.clicks], [BUTTON_LEFT])
        self.assertLess(np.linalg.norm(s.clicks[0][1] - button), 6.0)

    def test_right_wink_right_clicks(self):
        s = self.scenario()
        s.look((400, 600), 1.0)
        s.wink("right")
        self.assertEqual([c[0] for c in s.clicks], [BUTTON_RIGHT])
        presses = [e for e in s.backend.events if e[0] == "press"]
        self.assertEqual(presses, [("press", (BUTTON_RIGHT, 1))])

    def test_wink_does_not_move_cursor(self):
        s = self.scenario()
        s.look((1000, 300), 1.0)
        before = s.shown.copy()
        s.wink("left", seconds=0.5)
        self.assertLess(np.linalg.norm(s.clicks[0][1] - before), 4.0)
        self.assertLess(np.linalg.norm(s.shown - before), 8.0)

    def test_double_wink_is_double_click(self):
        s = self.scenario()
        s.look((700, 400), 1.0)
        s.close_eyes(right=0.0, left=1.0, seconds=0.2)
        s.run(0.1)
        s.close_eyes(right=0.0, left=1.0, seconds=0.2)
        s.run(0.4)
        self.assertEqual([(c[0], c[2]) for c in s.clicks], [(BUTTON_LEFT, 1), (BUTTON_LEFT, 2)])

    # ---- 誤操作しないこと ---------------------------------------------

    def test_natural_blinks_do_not_click_or_jump(self):
        s = self.scenario()
        s.look((600, 450), 1.0)
        start = len(s.output)
        for _ in range(4):
            s.close_eyes(right=1.0, left=1.0, seconds=0.1)
            s.run(0.6)
        self.assertEqual(s.clicks, [])
        drift = np.linalg.norm(np.array(s.output[start:]) - (600, 450), axis=1).max()
        self.assertLess(drift, 50.0)

    def test_closing_both_eyes_for_five_seconds_stops_and_starts(self):
        s = self.scenario()
        s.look((600, 450), 1.0)
        s.close_eyes(right=1.0, left=1.0, seconds=4.0)
        self.assertFalse(s.runtime.paused)  # 4 秒では止まらない
        s.run(0.5)
        s.close_eyes(right=1.0, left=1.0, seconds=5.2)
        self.assertTrue(s.runtime.paused)
        self.assertEqual(s.clicks, [])  # 閉じ方・開け方のずれでクリックしない
        moves = len(s.backend.moves)
        s.look((1300, 200), 1.0)
        s.wink("left")
        self.assertEqual(len(s.backend.moves), moves)  # 停止中は一切動かさない
        self.assertEqual(s.clicks, [])
        s.close_eyes(right=1.0, left=1.0, seconds=5.2)
        self.assertFalse(s.runtime.paused)
        self.assertEqual(s.clicks, [])
        s.look((1300, 200), 1.2)
        self.assertLess(np.linalg.norm(s.shown - (1300, 200)), 45.0)

    def test_uneven_eye_closing_during_long_close_does_not_click(self):
        """5 秒閉じている途中で片目だけ少し開いても、クリックにも中断にもならない。"""
        s = self.scenario()
        s.look((600, 450), 1.0)
        s.close_eyes(right=1.0, left=1.0, seconds=2.0)
        s.user.close(right=1.0, left=0.0)  # 左目だけ一瞬開く
        s.run(2 / FPS)
        s.close_eyes(right=1.0, left=1.0, seconds=3.2)
        self.assertEqual(s.clicks, [])
        self.assertTrue(s.runtime.paused)

    # ---- 使いながらの学習 ---------------------------------------------

    def test_head_corrected_clicks_reduce_gaze_error(self):
        """学習後に座り直して視線の推定がずれても、頭で補ったクリックから学び直す。"""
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
        for _ in range(12):
            target = rng.uniform([150, 120], [1360, 860])
            s.fine[:] = 0
            s.user.turn()
            s.look(target, 1.0)
            s.adjust_with_head(target, 2.5)
            s.wink("left")
        self.assertEqual(len(s.clicks), 12)
        self.assertGreaterEqual(s.runtime.adapted, 10)
        after = gaze_error()
        self.assertGreater(before, 60.0)
        self.assertLess(after, before * 0.6)


if __name__ == "__main__":
    unittest.main()
