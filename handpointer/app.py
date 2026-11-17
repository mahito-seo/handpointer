"""起動から後片付けまでの制御。

プロファイルが無ければ先にキャリブレーションを行い、その結果で視線を追う。
操作の仕方は 2 通りある。

  hand（既定）  手の操作は元の handpointer と同じ（session.py）。目線とウィンクは補助（assist.py）
  gaze          カーソルが視線に付いていく（runtime.py）。手が使えないとき向け

画面表示（HUD）を使うときは、Cocoa の決まりでメインスレッドが表示を持ち、
撮影と検出は別スレッドで動かす（元の handpointer と同じ）。視線のまわりの押せる部品は
さらに別のスレッドで集める（targets.py）。
"""

from __future__ import annotations

import argparse
import signal
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import gaze_hud, hand_hud
from .assist import AssistConfig, EyeAssist
from .camera import CameraSource
from .controller import ControllerConfig, PointerController
from .face import FaceTracker
from .gestures import PoseThresholds
from .mapping import Mapper
from .model import DEFAULT_PROFILE_PATH, Profile, fit_region, lift_region, reshape_region, scale_region, widen_region
from .motion import CursorMotion, MotionConfig, SmoothBackend
from .mouse_backend import create_backend, list_displays, main_display
from .permissions import (
    accessibility_hint,
    check_accessibility,
    check_screen_recording,
    owning_application,
    request_screen_recording,
    screen_recording_hint,
)
from .pinch import PinchConfig
from .pointer import LOCK, PointerConfig
from .pool import autorelease_pool
from .runtime import Runtime
from .session import SessionConfig
from .session_sync import SyncSession
from .targets import TargetFinder
from .winks import WinkConfig

PREVIEW = "handpointer"
# 元の handpointer の既定値（cli.py の --coverage と --cursor-size）。
COVERAGE = 0.55
CURSOR_SIZE = 54.0
# 手が主の操作で、顔を何フレームに 1 回検出するか。
FACE_EVERY = 2
# 学習した手の範囲の高さの下限（正規化カメラ座標）。感度が元の handpointer の約 1.4 倍を超えないようにする。
MIN_HAND_HEIGHT = 0.40
# カーソルの基準の点から手のいちばん下までの高さ。学習で測っていないときに使う（合成の手での値）。
HAND_BELOW = 0.23
# 手のいちばん下を、映像の下端からこれだけ内側に収める（見切れかけると検出が不安定になる）。
BOTTOM_MARGIN = 0.03
# 有効領域の左右と上の端を、カメラ映像の端から内に置く量（手の高さ hand_below に対する比）。
# 端を指したときに手が見切れない。合成の手では、カーソルの基準の点から手の端まで左右に 0.37 倍・上に 0.19 倍。
SIDE_MARGIN = 0.42
TOP_MARGIN = 0.25


def next_display(displays, current):
    """👍 で移る先。真上にあるディスプレイ、無ければ真下。上下どちらにも無ければ並び順で次。

    上下の行き来にするのは、Mac の上に置いたディスプレイと Mac を 👍 で往復できるようにするため。
    順に回すと、左右にも置いているときに戻るまでの回数が増える。左右だけを数えるのは、横に並べた人向け。
    """
    others = [d for d in displays if d.rect != current.rect]
    if not others:
        return None

    def overlaps(d) -> bool:
        return min(d.x + d.width, current.x + current.width) - max(d.x, current.x) > 0

    above = [d for d in others if overlaps(d) and d.y + d.height <= current.y + 1]
    if above:
        return max(above, key=lambda d: d.y)
    below = [d for d in others if overlaps(d) and d.y >= current.y + current.height - 1]
    if below:
        return min(below, key=lambda d: d.y)
    ordered = sorted(displays, key=lambda d: (d.x, d.y))
    index = next((i for i, d in enumerate(ordered) if d.rect == current.rect), -1)
    return ordered[(index + 1) % len(ordered)]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="handpointer", description="手と目線でカーソルを動かす")
    p.add_argument("--calibrate", action="store_true", help="学習をやり直す（目と手）")
    p.add_argument("--calibrate-hand", action="store_true", help="手の動かす範囲の学習だけをやり直す")
    p.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH, help="学習結果の保存先")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--dry-run", action="store_true", help="マウスを操作せずに判定だけ行う")
    p.add_argument("--preview", action="store_true", help="カメラ映像と判定の値をウィンドウに出す（画面表示は消える）")
    p.add_argument("--no-hud", dest="hud", action="store_false", help="画面表示を出さない")
    p.add_argument(
        "--mode",
        choices=("hand", "gaze"),
        default="hand",
        help="hand: 手の操作は元の handpointer と同じで、目線は補助（既定） / gaze: カーソルが視線に付いていく",
    )
    p.add_argument("--no-hand", dest="hand", action="store_false", help="手を使わない（--mode gaze になり、ウィンクで押す）")
    p.add_argument("--no-sound", dest="sound", action="store_false", help="開始・終了の音を鳴らさない")
    p.add_argument("--no-adapt", action="store_true", help="使用中のクリックで視線モデルを当て直さない")
    p.add_argument("--debug", action="store_true", help="判定の値を端末に流す")
    p.add_argument("--no-filter-log", dest="filter_log", action="store_false", help="MediaPipe の不要なログを消さない")

    hand = p.add_argument_group("hand（既定）")
    hand.add_argument(
        "--hand-speed",
        type=float,
        default=1.0,
        help="カーソルの速さの倍率。学習した手の範囲を 1/倍率 にして画面全体に対応させる（2 で 2 倍速い）",
    )
    hand.add_argument("--start-hold", type=float, default=1.0, help="開始に必要なピースの保持時間（秒）")
    hand.add_argument(
        "--lost-timeout",
        type=float,
        default=300.0,
        help="手が写らなくなってから追跡をやめるまでの秒数（手を休めている間も続ける）",
    )
    hand.add_argument(
        "--stop-delay",
        type=float,
        default=1.0,
        help="ピースでの終了の円を出すまでに、ピースを止めておく秒数",
    )
    hand.add_argument("--stop-hold", type=float, default=0.7, help="終了の円が出てから一周して終了するまでの秒数")
    hand.add_argument("--display-hold", type=float, default=1.0, help="別のディスプレイへ移るのに 👍 を保つ秒数")
    hand.add_argument(
        "--hand-lift",
        type=float,
        default=0.0,
        help="手と画面の対応をさらに上へずらす量（カメラ映像の高さに対する割合）。画面の下に届きにくいときに増やす",
    )
    hand.add_argument("--coverage", type=float, default=COVERAGE, help="手の範囲を学習していないときに使う、元の handpointer の有効領域の大きさ")
    hand.add_argument("--warp", action="store_true", help="行き先を見て手をその方向へ動かし始めると、見ている場所へ飛ぶ")
    hand.add_argument("--no-assist", dest="assist", action="store_false", help="押せる部品へ寄せる補助を使わない（--mode gaze と --warp）")
    hand.add_argument("--precision", type=float, default=AssistConfig.precision, help="拡大鏡を開いている間の手の動きの倍率")

    gaze = p.add_argument_group("gaze")
    gaze.add_argument("--fine-gain", type=float, default=PinchConfig.fine_gain, help="つまんだまま手のひら 1 つぶん動かしたときの移動量 (px)")
    gaze.add_argument("--rate", type=float, default=MotionConfig.rate, help="カーソルを動かす周期 (Hz)")
    gaze.add_argument("--smooth", type=float, default=0.35, help="視線の細かい揺れを均す強さ（秒、大きいほど滑らかで追従が遅い）")
    gaze.add_argument("--head-range", type=float, default=PointerConfig.head_range, help="顔を「少し」向けたときに動かす量 (px)")
    gaze.add_argument("--fix-radius", type=float, default=PointerConfig.fix_radius, help="視線が止まったとみなす半径 (px)")
    gaze.add_argument("--unlock-radius", type=float, default=PointerConfig.unlock_radius, help="固定を解く視線のずれ (px)")
    gaze.add_argument("--wink-hold", type=float, default=WinkConfig.min_hold, help="ウィンクとみなす長さ (秒)")
    gaze.add_argument("--pause-hold", type=float, default=WinkConfig.pause_hold, help="停止・開始に両目を閉じる長さ (秒)")
    return p


class App:
    def __init__(self, args) -> None:
        self.args = args
        self.mode = args.mode if args.hand else "gaze"
        self.stopping = False
        self.source = None
        self.tracker = None
        self.hand_tracker = None
        self.profile: Profile | None = None
        self.runtime: Runtime | None = None
        self.session: SyncSession | None = None
        self.assist: EyeAssist | None = None
        self.finder: TargetFinder | None = None
        self.motion: CursorMotion | None = None
        self._face_pool: ThreadPoolExecutor | None = None
        self._face_count = 0
        self._last_obs = None
        self.hud = None
        self.hud_state = None

    def run(self) -> int:
        args = self.args
        self._keep_awake()
        if check_accessibility() is False and not args.dry_run:
            print(accessibility_hint(), file=sys.stderr)
            print("", file=sys.stderr)
        if args.hud and check_screen_recording() is False:
            print(screen_recording_hint(), file=sys.stderr)
            print("", file=sys.stderr)
            request_screen_recording()
        try:
            self.source = CameraSource(args.camera, args.width, args.height, args.fps)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        try:
            self.tracker = FaceTracker()
            self.display = main_display()
            screen = self.display.rect
            self.profile = None if args.calibrate else Profile.load(args.profile)
            if self.profile is not None and list(self.profile.screen) != list(screen):
                print("画面の大きさが学習時と違うため、学習をやり直す。")
                self.profile = None
            if self.profile is not None and self._needs_gaze() and not self.profile.gaze_ready:
                print("目線を学習していないため、学習をやり直す（--mode gaze と --warp は目線を使う）。")
                self.profile = None
            if args.hand:
                from .hand_tracker import HandTracker, TrackerConfig

                self.hand_tracker = HandTracker(TrackerConfig(num_hands=2))
            if self.profile is None:
                self.profile = self._calibrate(screen)
                if self.profile is None:
                    print("学習を中断した。")
                    return 1
                self.profile.save(args.profile)
                print(f"学習結果を保存した: {args.profile}")
            elif self.mode == "hand" and (args.calibrate_hand or self.profile.hand_region is None):
                region = self._calibrate_hand(screen)
                if region is not None:
                    self.profile.hand_region = region
                    self.profile.save(args.profile)
                    print(f"手の範囲を保存した: {args.profile}")
            # 押せる部品を探すのは、目線で操作するときと、飛ぶ機能（--warp）を使うときだけ。
            if args.assist and (self.mode == "gaze" or args.warp) and sys.platform == "darwin":
                self.finder = TargetFinder().start()
            signal.signal(signal.SIGINT, lambda *_: setattr(self, "stopping", True))
            if self.mode == "hand":
                return self._run_hand()
            return self._run_gaze()
        finally:
            self._shutdown()

    def _keep_awake(self) -> None:
        """App Nap（macOS の省電力）で処理を間引かれないようにする。

        handpointer は透過のウィンドウしか持たず、ずっと裏で動くので、macOS に「使われていない
        アプリ」とみなされて、しばらくするとタイマーや処理が間引かれる。そうなると、使い始めは
        滑らかでも、だんだん手が遅れてついてくるようになる。画面のスリープは妨げない。
        """
        if sys.platform != "darwin":
            return
        try:
            from Foundation import NSActivityUserInitiatedAllowingIdleSystemSleep, NSProcessInfo

            self._activity = NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
                NSActivityUserInitiatedAllowingIdleSystemSleep,
                "手と目の追跡",
            )
        except Exception as exc:
            print(f"App Nap を止められなかった: {exc}", file=sys.stderr)

    def _calibrate(self, screen) -> Profile | None:
        from .calibration import Calibrator

        print("学習を始める。全画面の指示に従う（ESC で中断）。")
        gaze = self._needs_gaze()
        return Calibrator(self.source, self.tracker, screen, hand_tracker=self.hand_tracker, gaze=gaze).run()

    def _needs_gaze(self) -> bool:
        """目線の学習が要るか。手で操作するときは、目はウィンクにしか使わない。"""
        return self.mode == "gaze" or self.args.warp

    def _calibrate_hand(self, screen):
        from .calibration import Calibrator

        print("手の動かす範囲を学習する。全画面の指示に従う（ESC で中断すると元の handpointer の既定の範囲を使う）。")
        calibrator = Calibrator(self.source, self.tracker, screen, hand_tracker=self.hand_tracker)
        region = calibrator.run_hand()
        if region is not None:
            self.profile.hand_below = getattr(calibrator, "hand_below", None)
        return region

    def _log(self, text: str) -> None:
        print(text, flush=True)
        if self.args.sound and text.startswith(("停止した", "開始した", "追跡を")):
            gaze_hud.play_sound("Bottle" if ("停止" in text or "終了" in text) else "Glass")

    def _warning(self) -> str:
        if self.args.dry_run or check_accessibility() is not False:
            return ""
        app = owning_application()
        target = f"「{app.name}」" if app else "起動元のアプリ"
        return f"マウス操作の権限が無い（アクセシビリティで{target}を許可）"

    def _detect(self, frame, now: float):
        """顔は映像のまま、手は鏡像にして検出する（元の handpointer と同じ）。

        顔と手の検出は同時に行う（MediaPipe は検出の間 Python を止めないので、別のスレッドで並べて
        動かせる）。順に行うと 1 フレームに約 27 ms かかり、そのぶん手の動きから遅れる。
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stamp = int(now * 1000)
        if self.hand_tracker is None:
            return self.tracker.detect(rgb, stamp), None
        if self._face_pool is None:
            self._face_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="handpointer-face")
        # 手が主の操作では、目は拡大鏡とウィンクにしか使わない。ウィンクは 0.15 秒以上続くので、
        # 顔は 1 フレームおき（15 回／秒）で足りる。手は毎フレーム見る。間の回は前の結果を使う。
        self._face_count += 1
        face = None
        if self.mode != "hand" or self._face_count % FACE_EVERY == 0 or self._last_obs is None:
            face = self._face_pool.submit(self.tracker.detect, rgb, stamp)
        hands = self.hand_tracker.detect(cv2.flip(rgb, 1), stamp)
        if face is not None:
            self._last_obs = face.result()
        return self._last_obs, hands

    # ---- hand（既定）---------------------------------------------------

    def _run_hand(self) -> int:
        args = self.args
        backend = create_backend(dry_run=args.dry_run)
        self.backend_name = backend.name
        display = self.display
        mapper = Mapper(region=self._hand_region(display), screen_w=display.width, screen_h=display.height, screen_x=display.x, screen_y=display.y)
        self.mapper_note = "学習した手の範囲" if self.profile.hand_region is not None else "元の handpointer の既定の範囲"
        # 元の handpointer はカメラの周期でカーソルを置き直すので、動きが階段状になる。
        # 置き直す代わりに目標として渡し、120 Hz で補間しながら送る（motion.py）。
        # 見越し（predict）は使わない。元の handpointer の平滑化にも先読みがあり、重ねると手を止めたときに
        # 行き過ぎる（試験で 16px）。補間だけにすると 2px。寄る時間は、追従の遅れが目立たない短さにする。
        self.motion = CursorMotion(backend, display.rect, MotionConfig(smooth_time=0.025))
        # スクロール量は画面上の手の移動量から決まる（元の handpointer）。範囲が狭いほど同じ手の動きで多く
        # スクロールしてしまうので、元の handpointer の既定の範囲と同じ量になるよう補正する。
        scroll_gain = (mapper.region[3] - mapper.region[1]) / COVERAGE
        controller = PointerController(SmoothBackend(self.motion, time.monotonic), ControllerConfig(scroll_gain=scroll_gain))
        self.backend_name = controller.backend.name
        # 手の位置と画面の対応をずらさない（スクロールのあとも腕の位置にカーソルが戻る）。
        # 開始のピースは 1 秒（元の handpointer は 3 秒）。手を見失っても 5 分は追跡を続ける
        # （元の handpointer は 5 秒）。手を下ろして休めても、戻せばそのまま続けられる。
        session_config = SessionConfig(activate_hold_sec=args.start_hold, lost_timeout_sec=args.lost_timeout)
        self.session = SyncSession(
            mapper,
            controller,
            session_config,
            stop_delay=args.stop_delay,
            stop_hold=args.stop_hold,
            switch_display=self._switch_display,
            display_hold=args.display_hold,
        )
        self.assist = EyeAssist(
            self.profile,
            self.session,
            targets=self.finder,
            config=AssistConfig(warp=args.warp, precision=args.precision, adapt=not args.no_adapt),
            log=self._log,
        )
        if args.hud and not args.preview and hand_hud.is_available():
            self.hud_state = hand_hud.HudState(
                cursor_size=CURSOR_SIZE,
                pointer_source=SessionConfig.pointer_source,
                activate_hold=args.start_hold,
                dry_run=args.dry_run,
                debug=args.debug,
                warning=self._warning(),
                thresholds=PoseThresholds(),
            )
            self.hud_state.cursor_source = lambda: self.motion.position
            self.hud_state.screen_rect = display.rect
            self.hud = hand_hud.create(self.hud_state, display.rect)
        self._print_banner()
        threading.Thread(target=self._output_loop, name="handpointer-output", daemon=True).start()
        if self.hud is not None:
            return self.hud.run(self._hand_loop)
        return self._hand_loop()

    def _hand_region(self, display) -> tuple[float, float, float, float]:
        """カメラ映像のうち、display 全体に対応させる範囲（正規化座標）。self.lift も決める。"""
        args = self.args
        cam_aspect = self.source.size[0] / max(self.source.size[1], 1)
        screen_aspect = display.width / max(display.height, 1)
        if self.profile.hand_region is not None:
            # 学習した手の範囲を画面全体に対応させる。動かす範囲と画面が一致し、速さもそれに合う。
            # 学習した画面と縦横比が違うディスプレイでは、幅を合わせる。狭すぎる範囲は広げて、
            # 感度が上がりすぎないようにする。
            _, _, learned_w, learned_h = self.profile.screen
            region = reshape_region(self.profile.hand_region, learned_w / max(learned_h, 1), screen_aspect)
            region = scale_region(widen_region(region, MIN_HAND_HEIGHT, cam_aspect, screen_aspect), args.hand_speed)
        else:
            region = Mapper.auto(
                cam_aspect=cam_aspect, screen_w=display.width, screen_h=display.height, coverage=args.coverage / args.hand_speed
            ).region
        # 画面の下端に当たる手の高さで手首が見切れないよう、対応を上へずらす（下が写りにくいカメラ向け）。
        below = self.profile.hand_below if self.profile.hand_below is not None else HAND_BELOW
        bottom = 1.0 - below - BOTTOM_MARGIN - args.hand_lift
        lifted = lift_region(tuple(region), bottom)
        self.lift = region[3] - lifted[3]
        # 横長のディスプレイでは範囲が映像の左右からはみ出すことがある。はみ出すと、手を見失って
        # 画面の端まで届かない。手が見切れない範囲に収まるよう縮める（そのぶん速く動く）。
        side, top = below * SIDE_MARGIN, below * TOP_MARGIN
        lifted = fit_region(lifted, (side, top, 1.0 - side, bottom))
        return tuple(lifted)

    def _switch_display(self) -> str | None:
        """👍 で呼ばれる。操作するディスプレイを次へ移し、移った向きを返す。ほかに無ければ None。

        ディスプレイは呼ぶたびに数え直す（途中でつないだ・外したものにも合わせる）。
        """
        new = next_display(list_displays(), self.display)
        if new is None:
            self._log("ほかのディスプレイが無い")
            return None
        old = self.display
        self.display = new
        mapper = self.session.mapper
        mapper.region = self._hand_region(new)
        mapper.screen_x, mapper.screen_y, mapper.screen_w, mapper.screen_h = new.x, new.y, new.width, new.height
        self.session.controller.config.scroll_gain = (mapper.region[3] - mapper.region[1]) / COVERAGE
        self.motion.screen = new.rect
        self.motion.jump()  # 途中を通らず、新しいディスプレイへ移る
        self.assist.move_to_display(new.rect, time.monotonic())
        if self.hud_state is not None:
            self.hud_state.screen_rect = new.rect
        dx = (new.x + new.width / 2) - (old.x + old.width / 2)
        dy = (new.y + new.height / 2) - (old.y + old.height / 2)
        direction = ("up" if dy < 0 else "down") if abs(dy) >= abs(dx) else ("left" if dx < 0 else "right")
        self._log(f"ディスプレイを移った: {new.describe()}")
        return direction

    def _hand_loop(self) -> int:
        args, session, assist = self.args, self.session, self.assist
        last_state = None
        last_log = 0.0
        meter = LoadMeter(self.source)
        while not self.stopping:
            frame = self.source.read()
            if frame is None:
                print("フレームを取得できなかった。", file=sys.stderr)
                return 1
            # 繰り返しのたびに macOS の一時的なオブジェクトを解放する（pool.py）。
            with autorelease_pool():
                now = time.monotonic()
                obs, hands = self._detect(frame, now)
                status = session.update(hands or [], now)
                assist.update(now, obs, status)
                if self.hud_state is not None:
                    self.hud_state.update(status, now)
                    self.hud_state.zoom = assist.zoom_info()
                    self.hud_state.glyph_at = status.glyph_at
                # 開始と終了だけを知らせる（待機とピースの認識中の行き来は出さない）。
                active = status.state.value == "active"
                if active != last_state:
                    if last_state is not None:
                        self._log("追跡を開始した" if active else "追跡を終了した")
                    last_state = active
                meter.frame(now, time.monotonic() - now)
                if args.debug:
                    meter.report(now)
                if args.debug and now - last_log > 0.3:
                    last_log = now
                    gaze = assist.gaze
                    print(
                        f"{status.state.value:6s} {status.pose.value:6s} 速さ {status.speed:4.2f}"
                        f" 視線 {'-' if gaze is None else f'{gaze[0]:.0f},{gaze[1]:.0f}'}"
                        f" 拡大 {'あり' if assist.zoom.is_open else 'なし'} ずれ {np.abs(session.mapper.offset).max():.3f}",
                        flush=True,
                    )
            if args.preview and self._draw_preview(frame, obs, None, None):
                break
        return 0

    # ---- gaze ---------------------------------------------------------

    def _run_gaze(self) -> int:
        args = self.args
        backend = create_backend(dry_run=args.dry_run)
        self.backend_name = backend.name
        self.runtime = Runtime(
            self.profile,
            backend,
            PointerConfig(head_range=args.head_range, fix_radius=args.fix_radius, unlock_radius=args.unlock_radius),
            WinkConfig(min_hold=args.wink_hold, pause_hold=args.pause_hold),
            adapt=not args.no_adapt,
            log=self._log,
            motion_config=MotionConfig(rate=args.rate),
            targets=self.finder,
            smooth=args.smooth,
            pinch_config=PinchConfig(fine_gain=args.fine_gain),
        )
        self.motion = self.runtime.motion
        position = current_mouse_position()
        if position is not None:
            self.runtime.pointer.cursor = np.asarray(position, dtype=np.float64)
        if args.hud and not args.preview and gaze_hud.is_available():
            self.hud_state = gaze_hud.HudState(dry_run=args.dry_run, debug=args.debug, warning=self._warning())
            self.hud = gaze_hud.create(self.hud_state, tuple(self.profile.screen))
        self._print_banner()
        if self.hud is not None:
            return self.hud.run(self._gaze_loop, self._output_tick, rate=args.rate)
        threading.Thread(target=self._output_loop, name="handpointer-output", daemon=True).start()
        return self._gaze_loop()

    def _output_tick(self):
        return self.motion.tick(time.monotonic())

    def _output_loop(self) -> None:
        """カーソルの出力。決まった時刻ごとに動かし、周期の揺れをなくす。"""
        period = 1.0 / self.args.rate
        deadline = time.monotonic()
        while not self.stopping:
            with autorelease_pool():
                self._output_tick()
            deadline += period
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                deadline = time.monotonic()  # 遅れたら追いつこうとせず、今から数え直す

    def _gaze_loop(self) -> int:
        args, runtime = self.args, self.runtime
        pointer = runtime.pointer
        last_mode = None
        last_log = 0.0
        while not self.stopping:
            frame = self.source.read()
            if frame is None:
                print("フレームを取得できなかった。", file=sys.stderr)
                return 1
            # 繰り返しのたびに macOS の一時的なオブジェクトを解放する（pool.py）。
            with autorelease_pool():
                now = time.monotonic()
                obs, hands = self._detect(frame, now)
                result = runtime.step(now, obs, hands)

                metrics = ""
                if obs is not None:
                    r, l = runtime.winks.scores(obs.blink)
                    metrics = (
                        f"{pointer.mode} 右目 {r:.2f} 左目 {l:.2f} 頭 {obs.head[0]:+.1f} {obs.head[1]:+.1f}"
                        f" 微調整 {pointer.offset:.0f}px{' 部品へ吸着' if pointer.snapped else ''}"
                    )
                    pinch = result.pinch
                    if pinch is not None and pinch.present:
                        gaps = " ".join(f"{k}={v:.2f}" for k, v in pinch.gaps.items())
                        state = pinch.pressed or ("閉じ始め" if pinch.closing else "開き")
                        metrics += f" 手 {state} {gaps} 指で {np.linalg.norm(pinch.offset):.0f}px"
                if self.hud_state is not None:
                    self.hud_state.update(result, now, metrics)
                if args.debug and pointer.mode != last_mode:
                    last_mode = pointer.mode
                    snapped = "・狙いの部品へ寄せた" if pointer.snapped else ""
                    print(f"  {'固定（顔の向きで微調整）' + snapped if last_mode == LOCK else '視線に追従'}", flush=True)
                if args.debug and metrics and now - last_log > 0.3:
                    last_log = now
                    print(metrics, flush=True)
            if args.preview and self._draw_preview(frame, obs, runtime, result.wink):
                break
        return 0

    # ---- 表示・終了 ---------------------------------------------------

    def _draw_preview(self, frame, obs, runtime: Runtime | None, wink) -> bool:
        image = cv2.flip(frame, 1)
        width = image.shape[1]
        lines = ["no face"]
        if obs is not None:
            for x, y in obs.points[468:478]:
                cv2.circle(image, (int(width - x), int(y)), 1, (80, 220, 255), -1, cv2.LINE_AA)
            winks = runtime.winks if runtime is not None else self.assist.winks
            r, l = winks.scores(obs.blink)
            lines = [
                f"right eye {r:.2f} (close>{winks.th.close['right']:.2f})",
                f"left eye  {l:.2f} (close>{winks.th.close['left']:.2f})",
                f"head yaw {obs.head[0]:+.1f} pitch {obs.head[1]:+.1f}",
            ]
            if runtime is not None:
                pointer = runtime.pointer
                lines.insert(0, f"mode {'STOPPED' if runtime.paused else pointer.mode}  head offset {pointer.offset:.0f}px")
                if wink is not None:
                    lines.append(f"wink {wink.candidate or '-'} {wink.progress:.0%}  both {wink.both_progress:.0%}")
        for index, line in enumerate(lines):
            cv2.putText(image, line, (10, 24 + index * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, line, (10, 24 + index * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.imshow(PREVIEW, image)
        return (cv2.waitKey(1) & 0xFF) in (ord("q"), 27)

    def _print_banner(self) -> None:
        profile, args = self.profile, self.args
        mode = "確認のみ（マウスは動かさない）" if args.dry_run else "マウス操作あり"
        display = "画面表示あり" if self.hud is not None else ("カメラ映像のウィンドウ" if args.preview else "表示なし")
        print(f"handpointer  {mode}  {display}  出力 {self.backend_name}")
        if profile.validation_error_px is not None:
            print(
                f"  学習 {profile.created}  確認点での誤差 {profile.validation_error_px:.0f}px"
                f"  使用中の標本 {len(profile.adapt)} 件"
            )
        if self.mode == "hand":
            print(f"  手の範囲: {self.mapper_note}（速さ {args.hand_speed:g} 倍。学習し直すなら --calibrate-hand）")
            if self.lift > 0:
                print(f"    画面の下端で手首が見切れないよう、対応を映像の高さの {self.lift:.0%} 上へずらした（--hand-lift で調整）")
            print("  手の操作は元の handpointer と同じ:")
            print(f"    ピースを {args.start_hold:g} 秒で開始 / 手を下ろして休めても {args.lost_timeout / 60:g} 分は続く / ピースを止めて {args.stop_delay:g} 秒で終了の円が出て、{args.stop_hold:g} 秒で一周して終了")
            print("    親指+人差し指=左クリック・ドラッグ（素早く 2・3 回でダブル・トリプル） / 親指+中指=右クリック")
            print("    グーで動かす=スクロール / ピースで横に振る=デスクトップ切り替え / 電話の手つき=音声入力")
            print("    ピースで上に振る=Mission Control / 下に振る=元の画面へ戻る")
            print(f"    👍 を {args.display_hold:g} 秒=別のディスプレイへ移る（もう一度で戻る）")
            print("  目線の補助:")
            if args.warp:
                print("    行き先を見てから、止めていた手をその方向へ動かし始めると、見ている場所へ飛ぶ")
            print("    どちらかの目でウィンクすると拡大鏡（手の動きが約 1/5.5 になる）。閉じるのもウィンク")
            print("  終了は端末で Ctrl+C。学習のやり直しは --calibrate。")
            return
        print("  見た場所へカーソルが動く。視線を止めると固定され、顔を少し向けると細かく動く。")
        if self.hand_tracker is not None:
            print("  手元で親指と人差し指をつまむ=左クリック / 親指と中指=右クリック（離したときに押す）")
            print("  つまんだまま手を動かす=カーソルを細かく動かす。手は膝や机の上でよい（カメラに写れば高さは問わない）")
        print(f"  右目ウィンク=右クリック / 左目ウィンク=左クリック / 両目を {args.pause_hold:.0f} 秒閉じる=停止・開始")
        print("  終了は端末で Ctrl+C。学習のやり直しは --calibrate。")

    def _shutdown(self) -> None:
        self.stopping = True
        if self.session is not None:
            self.session.stop()  # 押しているボタンを必ず離す（元の handpointer と同じ）
        if self.motion is not None:
            # 離す操作は出力の周期で送られる。出力のスレッドはもう止まっているので、ここで送り切る。
            self.motion.tick(time.monotonic())
        adapted = (self.runtime.adapted if self.runtime else 0) + (self.assist.adapted if self.assist else 0)
        if self.profile is not None and adapted:
            try:
                self.profile.save(self.args.profile)
                print(f"使用中の標本 {adapted} 件を学習結果に足した。")
            except OSError as exc:
                print(f"学習結果を保存できなかった: {exc}", file=sys.stderr)
        if self.hud_state is not None:
            self.hud_state.stop()
        if self.finder:
            self.finder.stop()
        if self._face_pool is not None:
            self._face_pool.shutdown(wait=True)
        if self.tracker:
            self.tracker.close()
        if self.hand_tracker:
            self.hand_tracker.close()
        if self.source:
            self.source.close()
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception:
            pass


class LoadMeter:
    """処理が追いついているかを測る。--debug のとき 3 秒ごとに端末へ出す。

    手が遅れてついてくるときに、どこで遅れているかを切り分けるためのもの。
      処理   1 秒に処理したフレームの数（カメラは 30）
      1 回   1 フレームの処理（検出・操作・表示の更新）にかかった時間
      待ち   カメラから届いたフレームが、処理を始めるまでに待っていた時間
      捨て   処理が追いつかず、使わずに捨てたフレームの数
    """

    def __init__(self, source, every: float = 3.0) -> None:
        self.source = source
        self.every = every
        self._start: float | None = None
        self._frames = 0
        self._busy = 0.0
        self._wait = 0.0
        self._dropped = getattr(source, "dropped", 0)

    def frame(self, now: float, busy: float) -> None:
        if self._start is None:
            self._start = now
        self._frames += 1
        self._busy += busy
        self._wait += getattr(self.source, "age", 0.0)

    def report(self, now: float) -> None:
        if self._start is None or now - self._start < self.every:
            return
        span, frames = now - self._start, max(self._frames, 1)
        dropped = getattr(self.source, "dropped", 0)
        print(
            f"  処理 {self._frames / span:4.1f} fps / 1 回 {self._busy / frames * 1000:4.1f} ms"
            f" / 待ち {self._wait / frames * 1000:4.1f} ms / 捨て {dropped - self._dropped}",
            flush=True,
        )
        self._start, self._frames, self._busy, self._wait, self._dropped = now, 0, 0.0, 0.0, dropped


def current_mouse_position():
    """いまのマウスの位置。取れなければ None。"""
    if sys.platform != "darwin":
        return None
    try:
        import Quartz

        location = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (float(location.x), float(location.y))
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.filter_log:
        # MediaPipe が 60 秒ごとに出す送信失敗のログで端末が埋もれるため、
        # 検出器を読み込む前に濾し器を挟む。
        from .logfilter import install

        install()
    return App(args).run()
