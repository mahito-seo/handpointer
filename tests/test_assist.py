"""既定の操作（手は元の handpointer と同じ、目線とウィンクは補助）を、仮想の利用者と仮想の手で確かめる。

手の操作は元の handpointer の session.py をそのまま使う。ここでは、目線の補助が
手の操作感を変えないこと、飛ぶ・拡大鏡・切り離しが思ったとおりに働くことを見る。
"""

import copy
import unittest

import numpy as np

from handpointer.assist import AssistConfig, EyeAssist
from handpointer.controller import PointerController
from handpointer.mapping import Mapper
from handpointer.mouse_backend import BUTTON_LEFT, RecordingBackend
from handpointer.session import Session, SessionConfig, State
from handpointer.session_sync import SyncSession
from handpointer.simulate import VirtualClock, VirtualHand, VirtualUser, calibrate_virtual_user
from handpointer.targets import Target
from tests.test_simulation import FPS, FakeFinder

BUTTON = Target(905.0, 404.0, 12.0, 12.0, "AXButton")  # 12px 四方の小さなボタン


def make_session(profile, backend, sync: bool = True):
    _, _, w, h = profile.screen
    mapper = Mapper.auto(cam_aspect=4 / 3, screen_w=w, screen_h=h, coverage=0.55)  # 元の handpointer の既定
    kind = SyncSession if sync else Session
    return kind(mapper, PointerController(backend), SessionConfig())


class Scenario:
    def __init__(
        self,
        profile,
        user,
        hand=None,
        targets=None,
        assist: bool = True,
        activate: bool = True,
        sync: bool = True,
        warp: bool = False,
    ) -> None:
        self.user = user
        self.hand = hand or VirtualHand(center=(0.5, 0.75))
        self.clock = VirtualClock(FPS)
        self.backend = RecordingBackend()
        self.session = make_session(profile, self.backend, sync)
        self.assist = None
        if assist:
            config = AssistConfig(warp=warp)
            self.assist = EyeAssist(copy.deepcopy(profile), self.session, targets=targets, config=config, log=lambda *_: None)
        self.statuses = []
        self.results = []
        if activate:
            self.peace(3.3)

    @property
    def cursor(self):
        return self.session.controller.position.copy()

    def run(self, seconds: float, each=None) -> None:
        for _ in range(int(round(seconds * FPS))):
            self.clock.tick()
            if each:
                each()
            now = self.clock()
            status = self.session.update(self.hand.observe(), now)
            self.statuses.append(status)
            if self.assist is not None:
                self.results.append(self.assist.update(now, self.user.observe(), status))

    def peace(self, seconds: float) -> None:
        self.hand.peace = True
        self.run(seconds)
        self.hand.peace = False
        self.run(0.5)

    def look(self, point, seconds: float) -> None:
        self.user.look_at_px(point)
        self.run(seconds)

    def move_hand(self, delta, seconds: float) -> None:
        """手を正規化カメラ座標で delta だけ、seconds かけてまっすぐ動かす。"""
        frames = max(int(round(seconds * FPS)), 1)
        step = np.asarray(delta, dtype=np.float64) / frames

        def each():
            self.hand.center = self.hand.center + step

        self.run(frames / FPS, each)

    def wink(self, eye: str) -> None:
        level = {"right": (1.0, 0.0), "left": (0.0, 1.0)}[eye]
        for k in (0.33, 0.66, 1.0):
            self.user.close(right=level[0] * k, left=level[1] * k)
            self.run(1 / FPS)
        self.run(0.25)
        for k in (0.66, 0.33, 0.0):
            self.user.close(right=level[0] * k, left=level[1] * k)
            self.run(1 / FPS)
        self.run(0.4)

    def tap(self) -> None:
        self.hand.finger = "index"
        for gap in np.linspace(1.0, 0.15, 6):
            self.hand.gap = float(gap)
            self.run(1 / FPS)
        self.run(0.1)
        for gap in np.linspace(0.15, 1.0, 6):
            self.hand.gap = float(gap)
            self.run(1 / FPS)
        self.run(0.3)

    def clicks(self):
        return [e for e in self.backend.events if e[0] == "press" and e[1][0] == BUTTON_LEFT]

    def press_positions(self):
        """左ボタンを押した瞬間のカーソル位置。RecordingBackend は位置を持たないので statuses から取る。"""
        positions, last = [], False
        for status in self.statuses:
            if status.left_down and not last:
                positions.append(status.cursor.copy())
            last = status.left_down
        return positions


class AssistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile, _ = calibrate_virtual_user(VirtualUser(seed=11))

    def scenario(self, seed=99, **kw) -> Scenario:
        return Scenario(self.profile, VirtualUser(seed=seed), **kw)

    # ---- 元の handpointer と同じ操作感 -------------------------------------

    def test_hand_feel_is_identical_to_handpointer(self):
        """目線の補助を重ねても、手の動かし方が同じならカーソルの動きは元の handpointer と同じ。

        比べる相手は元の handpointer の session.py そのもの。違うのはカーソルを止めたあとの再開の
        しかただけ（session_sync.py）。元の handpointer は開始のピースを解いた所で対応をずらすので、
        そのずれを捨てて同じ出発点にそろえてから比べる。そこから先は、カーソルの位置も送る操作も一致する。
        """
        plain = self.scenario(assist=False, sync=False)
        assisted = self.scenario()
        for s in (plain, assisted):
            s.session.mapper.reset_offset()
            s.session._filter.reset()
            s.run(0.3)
        begin = len(plain.statuses)
        for s in (plain, assisted):
            s.user.look_at_px(s.cursor)
            s.move_hand((0.08, 0.0), 0.6)
            s.move_hand((0.0, -0.05), 0.4)
            s.move_hand((-0.03, 0.04), 0.8)
            s.tap()
        for p, q in zip(plain.statuses[begin:], assisted.statuses[begin:]):
            np.testing.assert_allclose(p.cursor, q.cursor, atol=1e-9)
        self.assertEqual(plain.backend.events, assisted.backend.events)

    def test_assist_does_not_change_hand_feel(self):
        """目線の補助を重ねても、カーソルの位置は手だけのときと完全に同じ。"""
        plain = self.scenario(assist=False)
        assisted = self.scenario()
        for s in (plain, assisted):
            s.look((200, 200), 0.5)  # よそを見ていても関係ない
            s.move_hand((0.08, 0.0), 0.6)
            s.move_hand((0.0, -0.05), 0.4)
            s.tap()
        for p, q in zip(plain.statuses, assisted.statuses):
            if p.cursor is None:
                self.assertIsNone(q.cursor)
            else:
                np.testing.assert_allclose(p.cursor, q.cursor, atol=1e-9)

    def test_no_jump_by_default(self):
        """既定では、見た方へ手を動かしても飛ばない（腕を戻すだけで飛んでしまうため）。"""
        s = self.scenario()
        s.run(0.6)
        s.look((1300, 850), 0.7)
        s.move_hand((0.03, 0.02), 0.3)
        self.assertFalse(any(r.warped for r in s.results))

    def test_other_hand_commands_still_work(self):
        """元の handpointer の指のポーズごとの操作（中指で右クリック、グーで動かしてスクロール）がそのまま使える。"""
        s = self.scenario()
        s.look(s.cursor, 0.5)
        s.hand.finger = "middle"
        for gap in np.linspace(1.0, 0.15, 6):
            s.hand.gap = float(gap)
            s.run(1 / FPS)
        s.run(0.2)
        s.hand.gap = 1.0
        s.run(0.4)
        self.assertIn(("press", ("right", 1)), s.backend.events)
        s.hand.finger = "index"
        s.hand.fist = True
        s.run(0.4)
        s.move_hand((0.0, 0.08), 0.6)
        s.hand.fist = False
        s.run(0.3)
        self.assertTrue(any(e[0] == "scroll" for e in s.backend.events))

    def test_peace_starts_and_stops_like_handpointer(self):
        s = self.scenario(activate=False)
        s.move_hand((0.1, 0.0), 0.5)
        self.assertEqual(s.backend.moves, [])  # 開始前は触らない
        s.peace(3.3)
        self.assertIs(s.session.state, State.ACTIVE)
        # 終了は、ピースを止めて 2 秒たってから表示が出て、さらに 1.5 秒。ピースの形に変えた直後は
        # 手が動いて見えるので、少し長めに保つ。
        s.peace(4.0)
        self.assertIs(s.session.state, State.IDLE)

    def test_looking_around_does_not_move_cursor(self):
        s = self.scenario()
        s.run(0.5)
        start = s.cursor
        for point in ((100, 100), (1400, 900), (300, 800)):
            s.look(point, 0.6)
        self.assertLess(np.linalg.norm(s.cursor - start), 3.0)

    # ---- 飛ぶ -----------------------------------------------------------

    def test_look_then_move_toward_jumps_there(self):
        s = self.scenario(warp=True)
        s.run(0.6)
        start = s.cursor
        target = np.array([1250.0, 820.0]) if start[0] < 760 else np.array([200.0, 150.0])
        s.look(target, 0.7)
        direction = np.sign(target - start)
        s.move_hand(direction * np.array([0.02, 0.015]), 0.2)
        self.assertTrue(any(r.warped for r in s.results))
        self.assertLess(np.linalg.norm(s.cursor - target), 80.0)
        # 飛んだあとも手で普段どおり動かせる。
        s.run(0.5)
        here = s.cursor
        s.move_hand((-direction[0] * 0.02, 0.0), 0.5)
        self.assertGreater(abs(s.cursor[0] - here[0]), 15.0)

    def test_moving_away_from_gaze_does_not_jump(self):
        s = self.scenario(warp=True)
        s.run(0.6)
        start = s.cursor
        target = np.array([start[0] + 600.0, start[1]])
        s.look(target, 0.7)
        s.move_hand((-0.03, 0.0), 0.3)
        self.assertFalse(any(r.warped for r in s.results))

    # ---- 拡大鏡 ---------------------------------------------------------

    def moved_by(self, zoomed: bool) -> float:
        s = self.scenario()
        s.look(s.cursor, 0.5)
        if zoomed:
            s.wink("right")
            self.assertTrue(s.assist.zoom.is_open)
        s.run(0.5)
        start = s.cursor
        s.move_hand((0.04, 0.0), 0.8)
        s.run(0.5)
        return float(s.cursor[0] - start[0])

    def test_hand_moves_very_slowly_in_zoom(self):
        """拡大鏡を開いている間は、同じ手の動きでカーソルが 0.18 倍（約 1/5.5）しか動かない。"""
        normal, zoomed = self.moved_by(False), self.moved_by(True)
        self.assertGreater(normal, 60.0)
        self.assertAlmostEqual(zoomed / normal, 0.18, delta=0.04)

    def moved_fast(self, zoomed: bool, delta=(0.0, 0.08)) -> float:
        s = self.scenario()
        s.look(s.cursor, 0.5)
        if zoomed:
            s.wink("right")
        s.run(0.5)
        start = s.cursor
        s.move_hand(delta, 0.3)  # 素早く運ぶ
        s.run(0.5)
        return float(np.linalg.norm(s.cursor - start))

    def test_fast_move_in_zoom_carries_cursor_far(self):
        """拡大鏡を開いていても、手を素早く動かせばほぼ普段どおりに運べる（ゆっくりなら 0.18 倍のまま）。

        一律に 0.18 倍だと、拡大鏡の外の下のほうのボタンへ運ぶうちに手がカメラの外へ出た。
        """
        normal, zoomed = self.moved_fast(False), self.moved_fast(True)
        self.assertGreater(normal, 100.0)
        self.assertGreater(zoomed / normal, 0.7)

    def test_can_reach_bottom_in_zoom_without_losing_hand(self):
        """拡大鏡を開いたまま、手が映像に写っている間に画面の下のほうまで運べる。"""
        hand = VirtualHand(center=(0.5, 0.62), frame_edge=True)
        s = self.scenario(hand=hand)
        s.look(s.cursor, 0.5)
        s.wink("right")
        self.assertTrue(s.assist.zoom.is_open)
        start = s.cursor
        reached = start[1]
        for _ in range(5):
            s.move_hand((0.0, 0.06), 0.25)  # 素早く下げてから
            s.move_hand((0.0, 0.005), 0.4)  # ゆっくり合わせる
            if s.statuses[-1].hand is None:
                break
            reached = max(reached, s.cursor[1])
        self.assertTrue(s.assist.zoom.is_open)
        self.assertGreater(reached - start[1], 300.0)

    def test_zoom_never_closes_by_itself(self):
        """押しても、よそを見ても、範囲の端まで動かしても、拡大鏡は閉じない。"""
        s = self.scenario()
        s.look(s.cursor, 0.5)
        s.wink("right")
        self.assertTrue(s.assist.zoom.is_open)
        s.tap()
        s.look((100, 100), 1.0)
        s.move_hand((0.2, 0.0), 1.5)  # 範囲の端を越えるまで動かす
        self.assertTrue(s.assist.zoom.is_open)
        sx, sy, sw, sh = s.assist.zoom.source_rect()
        self.assertTrue(sx <= s.cursor[0] <= sx + sw and sy <= s.cursor[1] <= sy + sh)  # 範囲が付いてくる
        self.assertEqual(len(s.clicks()), 1)

    def test_right_wink_closes_zoom_without_jump(self):
        s = self.scenario()
        s.look(s.cursor, 0.5)
        s.wink("right")
        s.move_hand((0.04, 0.02), 0.6)
        s.run(0.4)
        before = s.cursor
        s.wink("right")
        self.assertFalse(s.assist.zoom.is_open)
        self.assertLess(np.linalg.norm(s.cursor - before), 3.0)
        here = s.cursor
        s.move_hand((0.04, 0.0), 0.8)
        s.run(0.5)
        self.assertGreater(s.cursor[0] - here[0], 60.0)  # 普段の速さに戻る

    def test_second_wink_closes_zoom_even_when_squinting(self):
        """拡大鏡の文字を目を細めて見ていても、2 回目のウィンクで閉じる。

        以前は細目が「両目を閉じている」扱いになり、2 回目のウィンクが捨てられて閉じなかった。
        """
        s = self.scenario()
        s.look(s.cursor, 0.5)
        s.wink("right")
        self.assertTrue(s.assist.zoom.is_open)
        s.user.close(right=0.6, left=0.6)  # 目を細める
        s.run(1.0)
        s.wink("right")
        self.assertFalse(s.assist.zoom.is_open)

    def test_staring_at_small_button_does_not_open_zoom(self):
        """小さなボタンを狙いながら見続けても、拡大鏡は開かない。開くのはウィンクだけ。"""
        s = self.scenario(targets=FakeFinder([BUTTON]))
        s.run(0.5)
        s.session.mapper.rebase(s.statuses[-1].pointer_raw, BUTTON.center + (40, 30))
        s.session._filter.reset()
        s.move_hand((0.01, 0.0), 0.4)  # ゆっくり近づける（狙っている）
        s.look(BUTTON.center, 3.0)
        self.assertFalse(s.assist.zoom.is_open)
        s.wink("right")
        self.assertTrue(s.assist.zoom.is_open)

    def test_wink_open_and_close_never_move_cursor(self):
        """ウィンクで拡大鏡を開け閉めしても、カーソルは動かない。よそを見ていても、近くに部品があっても。

        以前は開くときに見ている場所へカーソルを移していて、21〜147px 飛んでいた。
        """
        for look, targets in (((0, 0), None), ((120, -90), None), ((40, 30), FakeFinder([BUTTON]))):
            s = self.scenario(targets=targets)
            s.run(0.5)
            if targets is not None:
                s.session.mapper.rebase(s.statuses[-1].pointer_raw, BUTTON.center + (40, 30))
                s.session._filter.reset()
                s.run(0.3)
            s.look(s.cursor + np.array(look), 0.6)
            before = s.cursor
            s.wink("right")
            self.assertTrue(s.assist.zoom.is_open)
            self.assertLess(np.linalg.norm(s.cursor - before), 1.5, look)
            s.run(0.5)
            opened = s.cursor
            s.wink("right")
            self.assertFalse(s.assist.zoom.is_open)
            self.assertLess(np.linalg.norm(s.cursor - opened), 1.5, look)

    def test_trembling_hand_presses_tiny_button_in_zoom(self):
        """手が震えても（3Hz・約 9mm）、拡大鏡の中なら 12px のボタンの内側を押せる。"""
        hand = VirtualHand(center=(0.5, 0.75))
        hand.tremor_hz = 3.0
        s = self.scenario(hand=hand, targets=FakeFinder([BUTTON]))
        s.run(0.5)
        s.session.mapper.rebase(s.statuses[-1].pointer_raw, BUTTON.center)
        s.session._filter.reset()
        s.look(BUTTON.center, 0.5)
        s.wink("right")
        self.assertTrue(s.assist.zoom.is_open)
        hand.tremor = 0.10
        s.run(0.5)
        s.tap()
        pressed = s.press_positions()
        self.assertEqual(len(pressed), 1)
        self.assertLess(np.abs(pressed[0] - BUTTON.center).max(), 6.0)

    # ---- 手の切り離し -------------------------------------------------

    def test_either_eye_wink_toggles_zoom(self):
        """左目のウィンクでも拡大鏡を開け閉めできる（片目だけのウィンクが苦手な人向け）。"""
        s = self.scenario()
        s.look(s.cursor, 0.5)
        s.wink("left")
        self.assertTrue(s.assist.zoom.is_open)
        s.wink("left")
        self.assertFalse(s.assist.zoom.is_open)
        s.wink("left")
        s.wink("right")
        self.assertFalse(s.assist.zoom.is_open)
        self.assertEqual(s.clicks(), [])  # ウィンクはクリックにならない

    # ---- 手と画面の対応を一致させる -----------------------------------

    def scroll_with_fist(self, s, delta=(0.0, 0.12), seconds=0.8):
        s.hand.fist = True
        s.run(0.4)
        s.move_hand(delta, seconds)
        s.hand.fist = False
        s.run(0.5)

    def test_cursor_and_glyph_follow_arm_while_scrolling(self):
        """スクロール中も、カーソルと手の絵は一緒に腕の位置に付いていく。スクロールもそのまま送る。"""
        s = self.scenario()
        s.run(0.5)
        s.hand.fist = True
        s.run(0.4)
        start = s.cursor
        s.move_hand((0.0, 0.12), 0.8)
        status = s.statuses[-1]
        self.assertTrue(status.scrolling)
        self.assertGreater(s.cursor[1] - start[1], 150.0)  # カーソルも腕と一緒に下がる
        np.testing.assert_allclose(s.cursor, status.glyph_at, atol=1e-6)  # 手の絵とカーソルは同じ位置
        self.assertTrue(any(e[0] == "scroll" for e in s.backend.events))

    def test_no_jump_after_scrolling(self):
        """スクロールを終えても、カーソルも手の絵も勝手に動かない。

        以前はスクロール中カーソルを止めていたので、終えた瞬間に 1 フレームで 192px 動いていた。
        """
        s = self.scenario()
        s.run(0.5)
        s.hand.fist = True
        s.run(0.4)
        s.move_hand((0.0, 0.10), 0.8)
        last = s.cursor
        s.hand.fist = False
        begin = len(s.statuses)
        s.run(0.6)
        path = np.array([last] + [st.cursor for st in s.statuses[begin:]])
        self.assertLess(float(np.linalg.norm(np.diff(path, axis=0), axis=1).max()), 4.0)
        self.assertLess(float(np.linalg.norm(path[-1] - last)), 8.0)

    def test_hand_glyph_is_smooth_while_scrolling(self):
        """スクロール中の手の絵は、手の位置をそのまま置いたときよりずっと滑らかに動く。"""
        s = self.scenario(hand=VirtualHand(center=(0.5, 0.75), noise=0.003))
        s.run(0.5)
        s.hand.fist = True
        s.run(0.4)
        begin = len(s.statuses)
        raw = []

        def each():
            s.hand.center = s.hand.center + np.array([0.0, 0.10 / 24])

        for _ in range(24):
            s.run(1 / FPS, each)
            status = s.statuses[-1]
            raw.append(s.session.mapper.to_screen(s.session._pointer_raw(status.hand)))
        glyph = np.array([st.glyph_at for st in s.statuses[begin:]])
        jerk = lambda path: float(np.linalg.norm(np.diff(path[4:], n=2, axis=0), axis=1).mean())
        self.assertLess(jerk(glyph), jerk(np.array(raw)) * 0.5)

    def test_cursor_returns_to_arm_after_scroll(self):
        """スクロールを終えると、カーソルは腕の位置に戻る（元の handpointer ではずれたまま残る）。"""
        results = {}
        for sync in (False, True):
            s = self.scenario(assist=False, sync=sync)
            s.run(0.5)
            self.scroll_with_fist(s)
            hand_at = s.session.mapper.to_screen(s.statuses[-1].pointer_raw)
            results[sync] = float(np.linalg.norm(s.cursor - hand_at))
            # 腕の位置そのもの（ずらしを除いた対応）と比べる。
            base = Mapper.auto(cam_aspect=4 / 3, screen_w=1512, screen_h=982, coverage=0.55)
            results[sync] = float(np.linalg.norm(s.cursor - base.to_screen(s.statuses[-1].pointer_raw)))
        self.assertGreater(results[False], 150.0)
        self.assertLess(results[True], 5.0)

    def test_repeated_scrolls_do_not_accumulate_drift(self):
        """何度スクロールしても、手の位置と画面の対応はずれていかない。"""
        s = self.scenario()
        s.run(0.5)
        for _ in range(3):
            self.scroll_with_fist(s, (0.0, 0.08), 0.5)
            s.move_hand((0.0, -0.08), 0.6)  # 腕を元の高さへ戻す
        np.testing.assert_allclose(s.session.mapper.offset, 0.0, atol=1e-9)

    def test_jump_offset_recovers_while_moving(self):
        """目線で飛んだあとのずれは、手を動かしているうちに戻り、手と画面の対応が一致に近づく。"""
        s = self.scenario(warp=True)
        s.run(0.6)
        start = s.cursor
        target = np.array([1250.0, 820.0]) if start[0] < 760 else np.array([200.0, 150.0])
        s.look(target, 0.7)
        s.move_hand(np.sign(target - start) * np.array([0.02, 0.015]), 0.2)
        self.assertTrue(any(r.warped for r in s.results))
        s.run(0.6)
        jumped = float(np.abs(s.session.mapper.offset).max())
        self.assertGreater(jumped, 0.02)
        for _ in range(3):
            s.move_hand((0.05, 0.0), 0.5)
            s.move_hand((-0.05, 0.0), 0.5)
        self.assertLess(float(np.abs(s.session.mapper.offset).max()), jumped * 0.2)

    def test_stopping_closes_zoom(self):
        s = self.scenario()
        s.look(s.cursor, 0.5)
        s.wink("right")
        s.peace(4.0)
        self.assertIs(s.session.state, State.IDLE)
        self.assertFalse(s.assist.zoom.is_open)


class WinkOnlyTest(unittest.TestCase):
    """手で操作するときの学習は、ウィンクと手の範囲だけ（目線は学習しない）。"""

    @classmethod
    def setUpClass(cls):
        cls.full, cls.full_cal = calibrate_virtual_user(VirtualUser(seed=11))
        cls.profile, cls.cal = calibrate_virtual_user(VirtualUser(seed=11), gaze=False)

    def test_learns_winks_without_gaze(self):
        self.assertFalse(self.profile.gaze_ready)
        self.assertEqual(self.profile.wink.key, self.full.wink.key)
        for eye in ("right", "left"):
            self.assertAlmostEqual(self.profile.wink.close[eye], self.full.wink.close[eye], delta=0.05)

    def test_calibration_is_much_shorter(self):
        """目線も学習すると約 1 分、ウィンクだけなら 15 秒ほど（仮想の時計は 1000 秒から進む）。"""
        full, wink = self.full_cal.clock() - 1000.0, self.cal.clock() - 1000.0
        self.assertLess(wink, 20.0)
        self.assertLess(wink, full / 3)

    def test_wink_toggles_zoom_without_gaze(self):
        s = Scenario(self.profile, VirtualUser(seed=99))
        s.look(s.cursor, 0.5)
        self.assertIsNone(s.assist.gaze)  # 目線は推定しない
        s.wink("right")
        self.assertTrue(s.assist.zoom.is_open)
        s.wink("left")
        self.assertFalse(s.assist.zoom.is_open)
        self.assertEqual(s.clicks(), [])


if __name__ == "__main__":
    unittest.main()
