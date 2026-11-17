"""ハンドトラッキングの状態機械。

有効化するまで一切ポインタを動かさない。カメラに手が写るたびに勝手に
カーソルが飛ぶと PC が使えなくなるため、ピースを一定時間保持する操作を
「有効化」の合図にしている。有効化後はその手だけを追う。

操作の対応（Meta Quest の手トラッキングに合わせている）

  親指 + 人差し指をつまむ  : 左ボタン（つまんだまま動かせばドラッグ、
                             素早く 2 回でダブルクリック）
  親指 + 中指をつまむ      : 右クリック
  グーにして動かす         : スクロール（紙をつかんで動かす感覚）
  ピースを保持             : 解除
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from . import geometry as geo
from .controller import PointerController
from .filters import MedianFilter, OneEuroFilter
from .gestures import (
    HoldTimer,
    Hysteresis,
    Pose,
    PoseThresholds,
    SwipeDetector,
    classify_pose,
    pinch_allowed,
)
from .hand import Hand
from .mapping import Mapper
from .mouse_backend import BUTTON_LEFT, BUTTON_RIGHT


class State(Enum):
    """全体の状態。"""

    IDLE = "idle"  # 待機。ピースを探している
    ARMING = "arming"  # ピースを検出し、保持時間を計測中
    ACTIVE = "active"  # 追跡中。ポインタを操作する


@dataclass
class SessionConfig:
    """操作感を決める設定。"""

    # 有効化・無効化
    activate_hold_sec: float = 3.0
    deactivate_hold_sec: float = 1.5
    hold_grace_sec: float = 0.25
    # 手を見失ってからボタンを離すまで / 追跡をやめるまで。
    # 画面から一瞬外れただけで追跡が切れると、そのたびにピースからやり直しになる。
    # 数秒のあいだは待ち、戻ってきたらそのまま続ける。
    release_on_lost_sec: float = 0.25
    lost_timeout_sec: float = 5.0
    # つまみ判定。手のひらの大きさで割った指先間距離に対する入り／戻り閾値。
    # TODO: この 2 つの値は合成モデルでの実測（つまむと 0.1 前後、開くと 1.0 前後）
    #       から決めた暫定値。実際の手では指の太さやカメラの画角で変わりうるが、
    #       実機で測っていない。複数人で数回つまんだ値を集めたら、そこから
    #       決め直す（あわせて自動校正も入れたい）。
    # つまみの判定は、開いているときの距離を 1 としたときの縮み具合で決める。
    # 絶対値では合わせられない。同じ人でも手の向きやカメラとの距離で、
    # 開いているときの値が 0.6 から 1.5 まで変わるため、固定の閾値だと
    # ある向きでは触れていないのに反応し、別の向きでは触れても反応しない。
    # 指先の隔たりは「親指の先と指の末節との最短距離」で測る。指先どうしの
    # 距離で測っていたときより、開いているときの値が 0.80〜0.86 倍に出る
    # （親指の先は指の先より末節の途中に近いため）。同じ深さで反応させるため、
    # 割合はその分だけ大きく取っている（0.28 → 0.34、0.45 → 0.55）。
    pinch_on: float = 0.34
    pinch_off: float = 0.55
    # つまみ始めたとみなす縮み具合。ここからカーソルを止める。
    pinch_approach: float = 0.62
    # 閾値が極端にならないための上下限（絶対値）。
    # 下限は「これ以上近ければ触れているとしか言えない」距離。手のひら比
    # 0.24 は手のひら 9 cm に対して約 2 cm で、指先の landmark は指の腹の
    # 内側にあるため、触れているときでもこの程度は離れて出る。
    # 待機姿勢で親指を人差し指の近くに置く人は開いているときの距離が小さく、
    # その 0.28 倍だと触れても届かない閾値になる。下限で受け止める。
    pinch_threshold_min: float = 0.24
    pinch_threshold_max: float = 0.45
    # 入り閾値に対する戻り閾値の最小比。
    pinch_band_min: float = 1.30
    # 開いているときの距離の基準を、直近この秒数の中央値で取る。
    # 少しずつ下げていく方式では、閉じ始めの区間で基準が動きに引きずられ、
    # ゆっくり閉じるほど閾値が縮んで反応しなくなった。
    # 最大値だと、有効化のピースのように一時的に大きい値を拾って基準が
    # 上がりすぎる。中央値なら、窓の大半を占める「開いている状態」の値になり、
    # 短いつまみや一時的な外れ値には動かない。
    # 手の向きが変わって開いたときの値が変わっても、2 秒で追いつく。
    pinch_baseline_window_sec: float = 2.0
    # つまみ距離を何フレームぶんの中央値で見るか。指先の landmark は
    # 1 フレームだけ大きく跳ねることがあり、そのままだと誤クリックと
    # 押しっぱなしの両方が起きる。
    # 人差し指は短くする。ダブルクリックの速さに追いつく必要があるため。
    pinch_smoothing: int = 3
    # 中指は長くする。右クリックは素早い連打をしないので、
    # 反応の速さより誤爆しないことを優先する。
    pinch_smoothing_middle: int = 5
    # 左ボタンを押すまでの猶予。この間にグーになったら押下を取り消す
    press_delay_sec: float = 0.0
    # つまんだ直後にカーソルを止める時間と、ドラッグに移行する移動量。
    # 短いつまみがドラッグにならないよう、止める時間を長めに取る。
    click_freeze_sec: float = 0.28
    # 押す前にカーソルを止めておく範囲。狙いを保つために広く取る。
    drag_break_px: float = 45.0
    # 押した後にドラッグへ移る移動量。押した時点で位置は決まっているので、
    # ここを広くすると選択の開始が遅れて、狙った文字の次から選択されてしまう。
    drag_break_pressed_px: float = 10.0
    # グーの判定が 1 フレーム抜けてもスクロールを切らない猶予
    scroll_grace_sec: float = 0.30
    # ボタンを押している最中にグーを作ったとき、スクロールへ移るまでの保持時間。
    # 短い誤検出でドラッグを切らず、意図して握り続けたときは移れるようにする。
    scroll_takeover_sec: float = 0.25
    # スクロールの移動量を何フレームぶんの中央値で見るか。
    # 位置ではなく移動量に掛ける。位置を中央値で均すと出力が階段状になり、
    # 同じ速さで動かしていても送る量が 0 と 2 倍の間で振れて、がたつく。
    # 移動量に掛ければ、一定の速さなら一定の値が出る。
    scroll_smoothing: int = 3
    # 移動量をならす強さ。0 に近いほど滑らかで、追従が少し遅れる。
    scroll_ease: float = 0.35
    # グーの判定が抜けても、この時間までは動きをスクロールに回す。
    # 判定は 1〜2 フレーム抜けることがあり、その間の動きを捨てると
    # 短い操作ほど送る量が減って、反応しないように感じる。
    # 手を開く動きを拾わないよう、姿勢そのものの猶予より短くする。
    scroll_emit_grace_sec: float = 0.12
    # 逆方向に戻したとき、これだけ動くまでは無視する（ピクセル）。
    # スクロールを終える直前の反動で、送った分が戻るのを防ぐ。
    scroll_reverse_px: float = 90.0
    # 手が止まったとみなす 1 フレームの移動量（ピクセル）と、その状態が
    # 続いたら向きの記録を捨てる時間。捨てないと、グーを解かずに逆向きへ
    # 動かしたときに戻り扱いのままで、最初の 90 ピクセルが消える。
    # 反動は止まらずに戻すので、間を置いた動きとは分けられる。
    scroll_still_px: float = 1.5
    scroll_settle_sec: float = 0.12
    # ポインタの基準点 pinch / palm / index_tip / wrist
    pointer_source: str = "pinch"
    # pinch のとき、親指と人差し指のどちらに寄せるか。0 で親指の先、1 で人差し指の先。
    pointer_bias: float = 0.4
    # つまむ点の位置を覚え直すのをやめる基準。直近の最大値からこれだけ
    # 下がったら、つまみ始めたとみなして覚えるのをやめる。
    # 絶対値で決めると、手の写り方によって開いているときの値が違うため
    # 合わせられない。最大値からの下がり幅なら人や姿勢に依らない。
    pointer_hold_drop: float = 0.08
    # 直近の最大値の減衰。1 フレームごとにこの割合だけ小さくなる。
    # 速すぎると最大値がつまむ動きに追随してしまい、いつまでも覚え続ける。
    pointer_peak_decay: float = 0.995
    # 平滑化
    smooth_min_cutoff: float = 0.5
    # ドラッグ中に平滑化をどれだけ強めるか。1 未満で滑らかになる。
    drag_smooth: float = 0.45
    smooth_beta: float = 0.030
    # 速度から先読みする時間（秒）。カメラが撮ってから画面に出るまでには
    # 取り込み・検出・描画のぶんだけ遅れがあり、そのままだと手より遅れて見える。
    # 速度を使って先へ出しておくと打ち消せる。
    pointer_lead_sec: float = 0.045
    # 先読みで動かす量の上限（ピクセル）。landmark が 1 フレーム跳ねたときに、
    # その速度で大きく飛ばさないための歯止め。
    pointer_lead_max_px: float = 40.0
    # 速度推定のカットオフ周波数（Hz）。上げると止めたときの行き過ぎが減り、
    # 静止時の揺れが増える。
    smooth_d_cutoff: float = 1.0
    # 先読みに使う速度推定のカットオフ周波数（Hz）。
    pointer_lead_cutoff: float = 8.0
    # 先読みを効かせ始める／丸ごと効かせる手の速さ（ピクセル/秒）。
    # 止まっているときの速度は landmark の揺れそのもので、そこに先読みを
    # 掛けると揺れが増える。動かしているときだけ効かせる。
    # landmark の揺れそのものも速度として出てしまう。実測で、揺れだけで
    # 毎秒 530 ピクセルまで出る（ゆっくり動かしたときが毎秒 320）。
    # 揺れと紛れない速さまで上げる。遅れは速さに比例して増えるので、
    # 遅い側で先読みを切っても失うものは小さい（実測 5 ピクセル）。
    pointer_lead_from_px: float = 450.0
    pointer_lead_full_px: float = 900.0
    # 同じ手とみなす移動量の上限（正規化座標）
    max_jump: float = 0.35
    # 有効領域のずらし量を戻す速さと、その速さで戻る手の速さ（手のひら/秒）。
    offset_decay: float = 0.985
    offset_decay_speed: float = 1.2
    # 位置を合わせ直した直後は戻さない秒数。合わせたばかりの分を削ると、
    # スクロールやピースを終えた時点でカーソルがずれる。
    offset_hold_sec: float = 0.4
    # 腕を元の位置へ戻す動きを、どこから吸収し始めるか（同じ向きへ続けて
    # 動いた距離、正規化カメラ座標）と、そこから先をどの割合で吸収するか。
    # 速さでは分けられない。狙いを定める動きも素早いことがあるため。
    # 距離なら分けられる。戻す動きは 0.2〜0.35 と長く、狙いを定める動きは
    # 0.03〜0.08 と短い。
    offset_return_after: float = 0.10
    offset_return_max: float = 1.60
    # 吸収の割合の上限。腕を元の位置まで戻したらずらしが 0 になるよう、
    # 必要なら割合を上げる（戻す距離が短いほど大きくなる）。1 を超えると
    # カーソルは手と逆向きに少し動くので、上げ過ぎない。
    offset_return_max_cap: float = 2.50
    # 音声入力。電話の手つき（親指と小指を立てる）をこの秒数保つと入り切りする。
    # 文字起こしは OS に任せ、割り当てられたキーを送るだけ。
    enable_voice: bool = True
    # 短いと、手を動かす途中でこの形に見えた瞬間に切り替わってしまう。
    voice_hold_sec: float = 1.3
    # 見失っている間、同じ手とみなす範囲を 1 秒あたりどれだけ広げるか。
    # 画面の外へ出て別の場所から戻ってくると、元の位置から離れるため、
    # 広げないと「別の手」とみなされて再開できない。
    reacquire_expand: float = 1.2
    # 右クリックと認めるための、人差し指との差。中指のほうがこれ以上近いこと
    right_click_margin: float = 0.18
    # 人差し指を立てて横に振る操作
    enable_swipe: bool = True
    # 振ったと認める移動量。手のひらの大きさを 1 とした値。
    # 1.2 は画角の 25% ほど（およそ 12 センチ）を横切る動きにあたる。
    swipe_distance_palms: float = 1.0
    swipe_window_sec: float = 1.0
    # この時間だけ姿勢が続いてから見はじめる。形を作る途中の動きを拾わない
    swipe_arm_sec: float = 0.20
    # 姿勢の判定が途切れても続きとみなす猶予。振っている最中は landmark が
    # 乱れて姿勢の判定が落ちやすいため、長めに取る。
    swipe_grace_sec: float = 0.60
    # 終了の計測を進めてよい手の速さ（手のひら/秒）。これより速く動いている
    # 間は「保持している」とみなさない。ピースにしたまま手を動かしただけで
    # 解除の計測が始まると、何をしていても勝手に終了へ進んでしまう。
    # 実測では、静止していても landmark の揺れで 0.6 前後まで出る。
    # 横に振ると 2.4 まで上がるので、その間に置く。
    deactivate_speed_max: float = 0.9
    # 手の速さを測る窓の長さ（秒）。1 フレームごとの差で測ると landmark の
    # 揺れをそのまま拾い、静止していても速く動いているように見える。
    # 少し離れた 2 時点の距離で測れば、揺れは打ち消し合って残らない。
    speed_window_sec: float = 0.30
    swipe_cooldown_sec: float = 0.4
    # 縦の移動が横に対してこれを超えたら、振ったとみなさない。
    # 肘を軸に振ると弧を描いて縦にも動くため、余裕を持たせる。
    swipe_vertical_tolerance: float = 0.8
    # 機能の有効・無効
    enable_right_click: bool = True
    enable_scroll: bool = True
    pose_thresholds: PoseThresholds = field(default_factory=PoseThresholds)


@dataclass
class SessionStatus:
    """プレビュー表示用の 1 フレーム分の状態。"""

    state: State
    hands: list[Hand] = field(default_factory=list)
    hand: Hand | None = None
    # 追跡していないが画面に写っている手。判定値の表示に使う。
    debug_hand: Hand | None = None
    pose: Pose = Pose.OTHER
    arming_progress: float = 0.0
    deactivate_progress: float = 0.0
    pinch: dict[str, float] = field(default_factory=dict)
    left_down: bool = False
    scrolling: bool = False
    # 実際にウィンドウを切り替えた向き。右で +1、左で -1。
    swipe: int = 0
    # 手の速さ（手のひら/秒）。
    speed: float = 0.0
    # 横に振る動きが、切り替えに必要な量に対してどこまで届いているか。
    swipe_progress: float = 0.0
    # 音声入力。progress は電話の手つきを保っている割合、on は入り切りの状態。
    voice_progress: float = 0.0
    voice_on: bool = False
    # 手を見失っている間、追跡をやめるまでの残り秒数。
    lost_remaining: float = 0.0
    # そのフレームで使ったつまみの閾値と、カーソルを止め始める距離。
    pinch_on: float = 0.0
    pinch_approach: float = 0.0
    cursor: np.ndarray | None = None
    # ポインタの基準点（正規化カメラ座標）。手の形カーソルの原点に使う。
    pointer_raw: np.ndarray | None = None
    paused: bool = False
    note: str = ""


class Session:
    """フレームごとに手の一覧を受け取り、マウス操作へ変換する。"""

    def __init__(
        self,
        mapper: Mapper,
        controller: PointerController,
        config: SessionConfig | None = None,
    ) -> None:
        self.mapper = mapper
        self.controller = controller
        self.cfg = config or SessionConfig()
        self.state = State.IDLE
        self.paused = False
        self.note = "make a peace sign to start"

        self._activate = HoldTimer(self.cfg.activate_hold_sec, self.cfg.hold_grace_sec)
        self._deactivate = HoldTimer(self.cfg.deactivate_hold_sec, self.cfg.hold_grace_sec)
        self._index_pinch = Hysteresis(self.cfg.pinch_on, self.cfg.pinch_off)
        self._middle_pinch = Hysteresis(self.cfg.pinch_on, self.cfg.pinch_off)
        self._pinch_smooth = {
            "index": MedianFilter(self.cfg.pinch_smoothing),
            "middle": MedianFilter(self.cfg.pinch_smoothing_middle),
        }
        # 1 回のピースで切り替えるのは 1 回だけ。次に切り替えるにはピースを
        # 作り直す。振ったあとは手を元の位置に戻すのが自然で、その動きは
        # 逆向きの振りと区別がつかない。そのまま拾うと切り替えが元に戻ってしまう。
        self._swipe_locked = False
        # 有効化した直後はピースを出したままなので、そのまま解除の計測を
        # 始めるとすぐ切れてしまう。いったんピースを解くまで計測しない。
        self._deactivate_locked = False
        self._swipe = SwipeDetector(
            distance_palms=self.cfg.swipe_distance_palms,
            window_sec=self.cfg.swipe_window_sec,
            arm_sec=self.cfg.swipe_arm_sec,
            cooldown_sec=self.cfg.swipe_cooldown_sec,
            vertical_tolerance=self.cfg.swipe_vertical_tolerance,
            grace_sec=self.cfg.swipe_grace_sec,
        )
        self._filter = OneEuroFilter(
            self.cfg.smooth_min_cutoff,
            self.cfg.smooth_beta,
            d_cutoff=self.cfg.smooth_d_cutoff,
            lead=self.cfg.pointer_lead_sec,
            lead_max=self.cfg.pointer_lead_max_px,
            lead_from=self.cfg.pointer_lead_from_px,
            lead_full=self.cfg.pointer_lead_full_px,
            lead_cutoff=self.cfg.pointer_lead_cutoff,
        )
        # スクロールはポインタとは別に平滑化する。同じものを使うと、
        # スクロール中に進んだ分がポインタ側の状態に残り、解除時に滑ってしまう。
        # 移動量に対して、外れ値を落とす中央値と、細かい揺れをならす移動平均を
        # 順に掛ける。位置に掛けると出力が階段状になってがたつく。
        self._scroll_median = [MedianFilter(self.cfg.scroll_smoothing) for _ in range(2)]
        self._scroll_eased: np.ndarray | None = None

        self._locked_handedness: str | None = None
        self._last_pos: np.ndarray | None = None
        self._last_seen: float = 0.0
        self._prev_now: float | None = None
        self._pending_press_at: float | None = None
        self._freeze_until: float = 0.0
        self._freeze_pos: np.ndarray | None = None
        self._scroll_prev: np.ndarray | None = None
        self._scroll_until: float = 0.0
        self._fist_since: float | None = None
        self._fist_seen_at: float | None = None
        self._scroll_dir = [0, 0]
        self._scroll_back = [0.0, 0.0]
        # 手のひらから見たつまむ点の位置（手の大きさで割った値）と、
        # 指を開いているかを判断するためのつまみ距離の直近最大値。
        self._pinch_rel: np.ndarray | None = None
        self._pinch_peak: float | None = None
        self._pose: Pose = Pose.OTHER
        # 指ごとの「開いているときの距離」。人差し指と中指では開いたときの
        # 値が違うため、まとめて 1 つの基準にすると片方だけ合わなくなる。
        self._open_baseline: dict[str, float] = {}
        self._baseline_history: dict[str, list[tuple[float, float]]] = {}
        # つまみ始めてからカーソルを止めておく位置。
        self._click_hold: np.ndarray | None = None
        # 手の速さ（手のひら/秒）と、その計算に使う位置の履歴。
        self._speed: float = 0.0
        self._motion: list[tuple[float, np.ndarray]] = []
        self._peace_until: float = 0.0
        self._last_index_ratio: float | None = None
        self._frozen_at: np.ndarray | None = None
        self._offset_hold_until: float = 0.0
        self._pointer_prev: np.ndarray | None = None
        self._scroll_still_since: float | None = None
        self._return_run = np.zeros(2, dtype=np.float64)
        self._return_taken = np.zeros(2, dtype=np.float64)
        self._return_debt = np.zeros(2, dtype=np.float64)
        self._voice_hold = HoldTimer(self.cfg.voice_hold_sec)
        self._voice_locked = False
        # 音声入力が入っているかどうか。こちらでキーを送った回数から持つ。
        self.voice_on = False
        self._middle_prev = False

    # ---- 外部から呼ぶ操作 ---------------------------------------------

    def set_paused(self, paused: bool) -> None:
        """一時停止の切り替え。停止中はボタンを離し、ポインタを動かさない。"""
        if paused and not self.paused:
            self.controller.release_all()
        self.paused = paused

    def stop(self) -> None:
        """終了処理。押しているボタンを必ず離す。"""
        self.controller.release_all()
        self._deactivate_now("stopped")

    # ---- 毎フレームの更新 ---------------------------------------------

    def update(self, hands: list[Hand], now: float | None = None) -> SessionStatus:
        now = time.monotonic() if now is None else now
        dt = 1 / 30 if self._prev_now is None else max(now - self._prev_now, 1e-4)
        self._prev_now = now

        status = SessionStatus(state=self.state, hands=hands, paused=self.paused)
        if self.paused:
            status.note = "paused (F9 to resume)"
            self.note = status.note
            return status

        if self.state is State.ACTIVE:
            self._update_active(hands, now, dt, status)
        else:
            self._update_waiting(hands, now, status)

        status.state = self.state
        status.note = self.note
        status.cursor = None if self.controller.position is None else self.controller.position.copy()
        return status

    # ---- 待機・有効化 -------------------------------------------------

    def _update_waiting(self, hands: list[Hand], now: float, status: SessionStatus) -> None:
        candidate, pose = self._find_peace_hand(hands)
        status.hand = candidate
        status.pose = pose
        reference = candidate or (max(hands, key=lambda h: h.palm_size) if hands else None)
        status.debug_hand = None if candidate else reference
        if reference is not None:
            status.pinch = self._pinch_ratios(reference)

        fired = self._activate.update(candidate is not None, now)
        status.arming_progress = self._activate.progress
        self.state = State.ARMING if candidate is not None else State.IDLE

        if candidate is None:
            self.note = "make a peace sign to start"
            return
        self.note = f"hold peace... {int(self._activate.progress * 100)}%"
        self._last_pos = candidate.palm_center_raw.copy()
        self._locked_handedness = candidate.handedness

        if fired:
            self._activate_now(candidate, now)

    def _find_peace_hand(self, hands: list[Hand]) -> tuple[Hand | None, Pose]:
        """ピースをしている手を選ぶ。

        計測中は前フレームで見ていた手に近いものを、そうでなければ
        いちばん大きく写っている（カメラに近い）手を選ぶ。
        """
        peace_hands = [h for h in hands if classify_pose(h, self.cfg.pose_thresholds) is Pose.PEACE]
        if not peace_hands:
            pose = classify_pose(hands[0], self.cfg.pose_thresholds) if hands else Pose.OTHER
            return None, pose
        if self._last_pos is not None and self._activate.progress > 0:
            peace_hands.sort(key=lambda h: float(np.linalg.norm(h.palm_center_raw - self._last_pos)))
        else:
            peace_hands.sort(key=lambda h: -h.palm_size)
        return peace_hands[0], Pose.PEACE

    def _activate_now(self, hand: Hand, now: float) -> None:
        """追跡を開始する。フィルタと各ラッチを初期化する。"""
        self.state = State.ACTIVE
        self._locked_handedness = hand.handedness
        self._last_pos = hand.palm_center_raw.copy()
        self._last_seen = now
        self._filter.reset()
        # ピースを解いた直後に指先が近づいてもクリックしないよう抑止しておく。
        self._index_pinch.suppress()
        self._middle_pinch.suppress()
        self._middle_prev = False
        self._pending_press_at = None
        self._freeze_until = 0.0
        self._click_hold = None
        self._open_baseline.clear()
        self._baseline_history.clear()
        self._scroll_prev = None
        self._scroll_until = 0.0
        self._fist_since = None
        self._frozen_at = None
        self.mapper.reset_offset()
        self._reset_scroll()
        for smoother in self._pinch_smooth.values():
            smoother.reset()
        self._deactivate.reset()
        self._deactivate_locked = True
        self.note = f"tracking {hand.handedness.lower()} hand"

    def _deactivate_now(self, reason: str) -> None:
        """追跡をやめて待機に戻す。"""
        self.controller.release_all()
        self.state = State.IDLE
        self._locked_handedness = None
        self._last_pos = None
        self._activate.reset()
        self._deactivate.reset()
        self._index_pinch.reset()
        self._middle_pinch.reset()
        self._filter.reset()
        self._reset_scroll()
        self._frozen_at = None
        self._pending_press_at = None
        self._click_hold = None
        self._swipe.reset()
        self._swipe_locked = False
        self._peace_until = 0.0
        self._speed = 0.0
        self._motion.clear()
        self.mapper.reset_offset()
        for smoother in self._pinch_smooth.values():
            smoother.reset()
        self.note = f"{reason} / make a peace sign to start"

    # ---- 追跡中 -------------------------------------------------------

    def _match_locked(self, hands: list[Hand], now: float) -> Hand | None:
        """追跡中の手を今フレームの検出結果から選ぶ。

        前フレームの位置に近いものを優先し、左右が一致しない手には
        距離のペナルティを与える。大きく離れた手は別の手とみなす。

        見失っている間は、同じ手とみなす範囲を時間とともに広げる。
        画面の外へ出て別の場所から戻ってくると元の位置から離れるため、
        広げないと戻ってきても再開できず、ピースからやり直しになる。
        """
        if not hands or self._last_pos is None:
            return None
        lost = max(now - self._last_seen, 0.0)
        allowed = self.cfg.max_jump + lost * self.cfg.reacquire_expand
        best: tuple[float, float, Hand] | None = None
        for hand in hands:
            distance = float(np.linalg.norm(hand.palm_center_raw - self._last_pos))
            penalty = 0.0 if hand.handedness == self._locked_handedness else 0.12
            score = distance + penalty
            if best is None or score < best[0]:
                best = (score, distance, hand)
        assert best is not None
        return best[2] if best[1] <= allowed else None

    def _reset_scroll(self) -> None:
        """スクロールに関する状態をすべて捨てる。"""
        self._scroll_prev = None
        self._scroll_until = 0.0
        self._fist_since = None
        self._scroll_dir = [0, 0]
        self._scroll_back = [0.0, 0.0]
        self._scroll_eased = None
        self._fist_seen_at = None
        self._scroll_still_since = None
        for median in self._scroll_median:
            median.reset()
        self.controller.scroll_end()

    def _ignore_recoil(self, delta: np.ndarray) -> np.ndarray:
        """逆方向へのわずかな戻りを落とす。

        スクロールを終える直前、手を開く前に反動で少し戻してしまうことがある。
        そのまま送ると、せっかく送ったぶんが戻ってしまう。一定量を超えるまでは
        無視し、超えたらそこから新しい向きとして扱う（たまった分は捨てる）。
        """
        out = np.zeros(2, dtype=np.float64)
        for axis in (0, 1):
            value = float(delta[axis])
            if value == 0.0:
                continue
            sign = 1 if value > 0 else -1
            if self._scroll_dir[axis] in (0, sign):
                self._scroll_dir[axis] = sign
                self._scroll_back[axis] = 0.0
                out[axis] = value
                continue
            self._scroll_back[axis] += abs(value)
            if self._scroll_back[axis] >= self.cfg.scroll_reverse_px:
                # 意図して戻している。ここから逆向きとして扱う。
                self._scroll_dir[axis] = sign
                self._scroll_back[axis] = 0.0
                out[axis] = value
        return out

    def _pointer_raw(self, hand: Hand) -> np.ndarray:
        """ポインタの位置を正規化座標で返す。

        つまむ動作では親指と人差し指が同じようには動かない。親指のほうが
        大きく動くため、2 本の先の中点をそのまま使うと、つまむたびに
        カーソルが親指側へずれて狙った場所を押せない。

        そこで「手のひらの中心から見たつまむ点の位置」を覚えておき、
        指を開いている間だけ更新する。つまんでいる最中は手のひらを
        基準に置き直すので、指の動きではカーソルが動かない。
        """
        source = self.cfg.pointer_source
        if source != "pinch":
            return hand.point_raw(source)

        palm = hand.palm_center
        relative = (hand.pinch_point(self.cfg.pointer_bias) - palm) / hand.palm_size
        # 平滑化した値を使う。生の値は 1 フレームだけ跳ねるため、
        # つまんでいないのに覚えるのをやめてしまう。
        ratio = self._last_index_ratio
        if ratio is None:
            ratio = hand.pinch_ratio("index")
        peak = self._pinch_peak if self._pinch_peak is not None else ratio

        if self._pinch_rel is None:
            self._pinch_rel = relative
        elif (
            pinch_allowed(hand, self.cfg.pose_thresholds)
            # ピースの手は指の形が違うので、つまむ点の位置も普段と変わる。
            # ここで覚えると、ピースをやめた時点でカーソルがずれる。
            and self._pose is not Pose.PEACE
            and ratio >= peak - self.cfg.pointer_hold_drop
            and ratio > self.cfg.pinch_off
        ):
            # 指を開いているときだけ覚え直す。少しずつ寄せて揺れを抑える。
            self._pinch_rel = self._pinch_rel * 0.88 + relative * 0.12

        point = palm + self._pinch_rel * hand.palm_size
        return np.array([point[0] / hand.aspect, point[1]], dtype=np.float64)

    def _update_baseline(self, finger: str, ratio: float, now: float, pressing: bool) -> float:
        """その指の「開いているときの距離」を返す。直近 2 秒の中央値で取る。

        窓の大半は指を開いている状態なので、中央値はその値になる。
        短いつまみや、有効化のピースのような一時的に大きい値には動かない。

        押している間は記録しない。長く押し続けると窓が閉じた値だけになり、
        基準が下がって途中で離れてしまう。
        """
        history = self._baseline_history.setdefault(finger, [])
        if not pressing:
            history.append((now, ratio))
            window = self.cfg.pinch_baseline_window_sec
            while len(history) > 1 and now - history[0][0] > window:
                del history[0]
        if not history:
            history.append((now, ratio))
        values = sorted(value for _, value in history)
        baseline = values[len(values) // 2]
        self._open_baseline[finger] = baseline
        return max(baseline, self.cfg.pinch_threshold_min * 2)

    def _absorb_return(self, move: np.ndarray) -> None:
        """腕を元の位置へ戻す動きを、有効領域のずらし量へ吸収する。

        ずらしたままだと、戻した分だけカーソルが同じ向きへ動いてしまう。
        戻す動きはカーソルを動かすためのものではないので打ち消す。

        同じ向きへ続けて動いた距離で見分ける。閾値までは普通に追従させ、
        それを超えた分だけを吸収する。狙いを定める動きは短いので閾値に
        届かず、そのまま伝わる。閾値を超えたら 1 より大きい割合で吸収し、
        閾値までに漏れた分も取り戻す。
        """
        for axis in (0, 1):
            step = float(move[axis])
            if step == 0.0:
                continue
            run = self._return_run[axis]
            # 向きが変わったら測り直す。
            if run == 0.0 or (step > 0.0) != (run > 0.0):
                run = 0.0
                self._return_taken[axis] = 0.0
                self._return_debt[axis] = abs(float(self.mapper.offset[axis]))
            run += step
            self._return_run[axis] = run
            debt = float(self.mapper.offset[axis])
            if debt == 0.0 or (step > 0.0) != (debt < 0.0):
                continue  # ずらし量を増やす向きの動きは吸収しない
            after = self.cfg.offset_return_after
            beyond = abs(run) - after
            if beyond <= 0.0:
                continue
            # 腕を元の位置まで戻したときに、ちょうど 0 になる割合を使う。
            start = self._return_debt[axis]
            needed = start / (start - after) if start > after else self.cfg.offset_return_max_cap
            rate = min(max(self.cfg.offset_return_max, needed), self.cfg.offset_return_max_cap)
            want = beyond * rate - self._return_taken[axis]
            if want <= 0.0:
                continue
            taken = self.mapper.absorb_axis(axis, want)
            self._return_taken[axis] += taken

    def _freeze_pointer(self) -> None:
        """ポインタを止める。止めた時点の位置を覚えておく。"""
        if self._frozen_at is None and self.controller.position is not None:
            self._frozen_at = self.controller.position.copy()
        # 止めている間の移動は吸収の対象にしない（ずらしで打ち消してある）。
        self._pointer_prev = None
        self._return_run[:] = 0.0
        self._return_taken[:] = 0.0
        self._return_debt[:] = 0.0

    def _resume_pointer(self, hand: Hand) -> None:
        """止めていたポインタを、止めた位置のまま再開させる。

        グーやピースの間は手が動いてもポインタを動かさない。そのまま再開すると
        止めている間に動かした分だけポインタが飛ぶため、有効領域をずらして
        いまの手の位置が元の場所を指すようにしてから再開する。
        """
        if self._frozen_at is None:
            return
        self.mapper.rebase(self._pointer_raw(hand), self._frozen_at)
        self._filter.reset()  # ずらした直後の 1 点に飛びつかせる
        self._frozen_at = None
        # 合わせた直後にずらし量を戻すと、その分だけカーソルがずれていく。
        self._offset_hold_until = self._last_seen + self.cfg.offset_hold_sec

    def _pinch_ratios(self, hand: Hand, smooth: bool = False) -> dict[str, float]:
        """つまみ距離。smooth を立てると中央値で均した値を返す。

        判定にも表示にも均した値を使う。生の値と見比べても、跳ねが
        混ざっているせいで原因の切り分けにならない。
        """
        values = {"index": hand.pinch_gap("index"), "middle": hand.pinch_gap("middle")}
        if not smooth:
            return values
        if not pinch_allowed(hand, self.cfg.pose_thresholds):
            # 握る動作の途中では親指の先と人差し指の先が近づく。距離だけを見ると
            # つまんだのと区別がつかず、握るたびにクリックが出て範囲選択になる。
            # 人差し指の先が手のひらに沈んでいる間は、つまんでいない値として扱う。
            # 平滑化の前に入れるので、1〜2 フレームの誤検出ではドラッグが切れない。
            released = self.cfg.pinch_off + 0.01
            values = {name: max(value, released) for name, value in values.items()}
        return {name: self._pinch_smooth[name].update(value) for name, value in values.items()}

    def _update_active(
        self, hands: list[Hand], now: float, dt: float, status: SessionStatus
    ) -> None:
        hand = self._match_locked(hands, now)
        status.hand = hand

        if hand is None:
            lost = now - self._last_seen
            if lost > self.cfg.release_on_lost_sec:
                # ボタンを押したまま見失うと操作不能になるので必ず離す。
                self.controller.release_all(now)
                self._index_pinch.suppress()
                self._middle_pinch.suppress()
                # 戻ってきたときにポインタが飛ばないよう、位置を覚えておく。
                self._freeze_pointer()
            if lost > self.cfg.lost_timeout_sec:
                self._deactivate_now("hand lost")
            else:
                status.lost_remaining = self.cfg.lost_timeout_sec - lost
                self.note = f"hand lost... {status.lost_remaining:.1f}s"
            status.left_down = BUTTON_LEFT in self.controller.pressed
            return

        if now - self._last_seen > self.cfg.release_on_lost_sec:
            # 戻ってきた直後。見失っている間の飛びを動きとして拾わないよう、
            # 速さと振りの履歴を捨てる。
            self._motion.clear()
            self._speed = 0.0
            self._swipe.reset()
            self._scroll_prev = None
        self._last_seen = now
        self._last_pos = hand.palm_center_raw.copy()
        pose = classify_pose(hand, self.cfg.pose_thresholds)
        status.pose = pose
        self._pose = pose
        status.pinch = self._pinch_ratios(hand, smooth=True)
        self._last_index_ratio = status.pinch["index"]

        # 開いているときのつまみ距離を基準にして、閾値を決め直す。指ごとに測る。
        ratio = status.pinch["index"]
        self._pinch_peak = ratio if self._pinch_peak is None else max(
            ratio, self._pinch_peak * self.cfg.pointer_peak_decay
        )
        pressing = bool(self.controller.pressed)
        latches = {"index": self._index_pinch, "middle": self._middle_pinch}
        thresholds: dict[str, tuple[float, float]] = {}
        for finger, latch in latches.items():
            baseline = self._update_baseline(finger, status.pinch[finger], now, pressing)
            on = geo.clamp(
                baseline * self.cfg.pinch_on,
                self.cfg.pinch_threshold_min,
                self.cfg.pinch_threshold_max,
            )
            # 戻り閾値は入り閾値から一定の幅を空ける。下限で受け止めた入り閾値に
            # 対して幅が狭いままだと、指先の揺れで押下と解放が細かく入れ替わる。
            off = geo.clamp(
                baseline * self.cfg.pinch_off,
                max(on + 0.04, on * self.cfg.pinch_band_min),
                self.cfg.pinch_threshold_max + 0.15,
            )
            latch.set_thresholds(on, off)
            thresholds[finger] = (on, baseline * self.cfg.pinch_approach)
        status.pinch_on = thresholds["index"][0]

        # 手の速さ。手のひらの大きさで割るのでカメラとの距離に依らない。
        point = hand.pinch_point(self.cfg.pointer_bias)
        scaled = point / hand.palm_size
        self._motion.append((now, scaled))
        while self._motion and now - self._motion[0][0] > self.cfg.speed_window_sec:
            del self._motion[0]
        if len(self._motion) >= 2:
            span = max(now - self._motion[0][0], 1e-3)
            self._speed = float(np.linalg.norm(scaled - self._motion[0][1])) / span
        status.speed = self._speed

        # ピースのまま横に振ると、ウィンドウを切り替える。
        # 姿勢の判定は振っている最中に落ちやすいので、少しの間は続きとみなす。
        # 判定の外に出しているのは、姿勢が途切れたフレームでも計測を続けるため。
        if pose is Pose.PEACE:
            self._peace_until = now + self.cfg.swipe_grace_sec
        if self.cfg.enable_swipe:
            # 切り替えた直後は、ピースを解くまで次を受け付けない。
            if self._swipe_locked and now >= self._peace_until:
                self._swipe_locked = False
            watching = now < self._peace_until and not self._swipe_locked
            direction = self._swipe.update(point, hand.palm_size, watching, now)
            status.swipe_progress = self._swipe.progress(point, hand.palm_size)[0]
            if direction:
                self.controller.release_all(now)
                # 表示には実際に切り替えた向きを使う。振った向きとは反対になる。
                status.swipe = self.controller.switch_window(direction)
                self._deactivate.reset()
                self._freeze_pointer()
                self._swipe_locked = True
                self.note = "switch window"
                return

        # 0. 音声入力の入り切り。電話の手つきを保つ。
        # ドラッグ中は割り込ませない。掴んだものを途中で落としてしまう。
        if (
            self.cfg.enable_voice
            and pose is Pose.CALL
            and BUTTON_LEFT not in self.controller.pressed
        ):
            self.controller.release_all(now)
            self._index_pinch.suppress()
            self._middle_pinch.suppress()
            self._scroll_prev = None
            self._scroll_until = 0.0
            self._fist_since = None
            self._freeze_pointer()
            status.voice_on = self.voice_on
            if self._voice_locked:
                # 切り替えたばかり。いったん手を戻すまで次を受け付けない。
                self.note = "voice (open hand to arm again)"
                return
            fired = self._voice_hold.update(True, now)
            status.voice_progress = max(self._voice_hold.progress, 0.01)
            if fired:
                self.voice_on = not self.voice_on
                self.controller.toggle_dictation()
                self._voice_locked = True
                self.note = f"voice {'on' if self.voice_on else 'off'}"
            else:
                self.note = f"hold to {'stop' if self.voice_on else 'start'} voice..."
            status.voice_on = self.voice_on
            return

        self._voice_hold.update(False, now)
        self._voice_locked = False
        status.voice_on = self.voice_on

        # 1. 解除ジェスチャ。計測中はポインタを止めて意図を分かりやすくする。
        # ドラッグ中は割り込ませない。掴んだものを途中で落としてしまう。
        if pose is Pose.PEACE and BUTTON_LEFT not in self.controller.pressed:
            self.controller.release_all(now)
            self._index_pinch.suppress()
            self._middle_pinch.suppress()
            self._scroll_prev = None
            self._scroll_until = 0.0
            self._fist_since = None
            self._freeze_pointer()

            if self._deactivate_locked:
                # 有効化に使ったピースがまだ続いている。いったん解くまで待つ。
                self.note = "peace (release once to arm stop)"
                return

            # 終了の計測は、手がほぼ止まっているときだけ進める。
            # ピースにしたまま手を動かしただけで計測が始まると、
            # 何をしていても勝手に終了へ進んでしまう。
            still = self._speed <= self.cfg.deactivate_speed_max
            fired = self._deactivate.update(still, now)
            # 計測が始まる前でも円を出す。何も出ないと、解除の操作を
            # 受け付けているのかどうかが分からない。
            status.deactivate_progress = max(self._deactivate.progress, 0.01)
            if still:
                self.note = f"hold peace to stop... {int(self._deactivate.progress * 100)}%"
            else:
                self.note = "peace (hold still to stop)"
            if fired:
                self._deactivate_now("stopped by peace sign")
            return
        self._deactivate.update(False, now)
        self._deactivate_locked = False  # ピースを解いた。次は解除の計測に入れる

        # 2. スクロール。グーの間はポインタを動かさず、移動量をスクロールに回す。
        if pose is Pose.FIST:
            # グーの判定は 1 フレーム単位で途切れる。抜けるたびにスクロールが
            # 切れると使いものにならないので、少しの間は続きとみなす。
            self._scroll_until = now + self.cfg.scroll_grace_sec
            if self._fist_since is None:
                self._fist_since = now
        elif now >= self._scroll_until:
            self._fist_since = None

        # ボタンを押している最中は、短い誤検出でドラッグを切らない。
        # ただし意図して握り続けているなら、ボタンを離してスクロールへ移る。
        # ここで移れないと、ボタンが残っている限りスクロールが一切できなくなる。
        # 握り続けているならボタンを離してスクロールへ移る。いま握っていることを
        # 条件に入れる。入れないと、ドラッグ中に一瞬グーと誤検出しただけで、
        # その 0.25 秒後にドラッグが切れる（誤検出はもう終わっているのに）。
        held = (
            pose is Pose.FIST
            and self._fist_since is not None
            and now - self._fist_since >= self.cfg.scroll_takeover_sec
        )
        blocked_by_drag = BUTTON_LEFT in self.controller.pressed and not held

        if self.cfg.enable_scroll and now < self._scroll_until and not blocked_by_drag:
            self.controller.release_all(now)
            self._index_pinch.suppress()
            self._middle_pinch.suppress()
            self._pending_press_at = None
            self._freeze_pointer()
            # 画面端でクランプした値を使うと、有効領域を出た瞬間に差分が 0 になり、
            # 手を動かしているのにスクロールが止まる。ここでは制限しない値を使う。
            point = self.mapper.to_screen(self._pointer_raw(hand), clamp_to_screen=False)
            # 送るのは、グーを保っている間と、判定が抜けた直後の短い間だけ。
            # 長く送り続けると、手を開く動きがそのままスクロールになってしまう。
            emitting = pose is Pose.FIST or (
                self._fist_seen_at is not None
                and now - self._fist_seen_at <= self.cfg.scroll_emit_grace_sec
            )
            if pose is Pose.FIST:
                self._fist_seen_at = now
            if self._scroll_prev is not None and emitting:
                raw = point - self._scroll_prev
                # 中央値で 1 フレームだけの跳ねを落とし、移動平均で細かい揺れをならす。
                middle = np.array(
                    [self._scroll_median[axis].update(float(raw[axis])) for axis in (0, 1)]
                )
                if self._scroll_eased is None:
                    # 0 から立ち上げると短い操作でほとんど送れない。
                    # 最初の値をそのまま初期値にする。
                    self._scroll_eased = middle
                else:
                    ease = self.cfg.scroll_ease
                    self._scroll_eased = self._scroll_eased * (1.0 - ease) + middle * ease
                delta = self._ignore_recoil(self._scroll_eased.copy())
                self.controller.scroll_by(float(delta[0]), float(delta[1]))
                # 手が止まったら、向きの記録と平滑化を捨てる。ここから先の
                # 逆向きは反動ではなく、意図した操作として扱う。反動は
                # 止まらずに戻すので、間を置いた動きとは分けられる。
                pace = max(
                    float(np.linalg.norm(middle)), float(np.linalg.norm(self._scroll_eased))
                )
                if pace > self.cfg.scroll_still_px:
                    self._scroll_still_since = None
                elif self._scroll_still_since is None:
                    self._scroll_still_since = now
                elif now - self._scroll_still_since >= self.cfg.scroll_settle_sec:
                    self._scroll_dir = [0, 0]
                    self._scroll_back = [0.0, 0.0]
                    self._scroll_eased = None  # 次の動きを初期値にする
                    for median in self._scroll_median:
                        median.reset()
            self._scroll_prev = point.copy()
            status.scrolling = True
            self.note = "scrolling (fist)"
            return
        if blocked_by_drag:
            # ドラッグに阻まれているだけなら、握っている時間の計測は続ける。
            # ここで消すと保持時間が積み上がらず、いつまでも移れない。
            self.note = "scroll waits for the drag to end"
            self._scroll_prev = None
            self._scroll_eased = None
            for median in self._scroll_median:
                median.reset()
            self.controller.scroll_end()
        else:
            self._reset_scroll()

        # 3. 手を開いたら、押している状態をすべて解く。
        # つまみの判定が外れて押しっぱなしになると、範囲選択などが止まらず
        # 解除する手立てが無くなる。指を開けば必ず離れる逃げ道を用意する。
        # ポインタは動かし続ける（開いた手は自然な指差しの形のため）。
        if pose is Pose.OPEN:
            if self.controller.pressed:
                self.note = "released by open hand"
            self.controller.release_all(now)
            self._index_pinch.suppress()
            self._middle_pinch.suppress()
            self._pending_press_at = None
            self._freeze_until = 0.0

        # 4. ポインタ移動。つまんだ直後だけカーソルを固定してクリック位置をぶらさない。
        self._resume_pointer(hand)
        index_ratio = status.pinch["index"]
        middle_ratio = status.pinch["middle"]
        want_left = self._index_pinch.update(index_ratio)
        want_middle = self._middle_pinch.update(middle_ratio)

        pointer_raw = self._pointer_raw(hand)
        status.pointer_raw = pointer_raw
        # 腕を元の位置へ戻す動きを、ずらし量へ吸収する。ずらしたままだと、
        # 戻した分だけカーソルが同じ向きへ動いてしまう。狙いを定める動きは
        # ゆっくりなので、速く動かしている間だけ吸収する。
        # 押している間は吸収しない。ドラッグの移動をそのまま伝える必要がある。
        # 押している間とクリックのために止めている間は吸収しない。
        # ドラッグの移動はそのまま伝える必要があり、止めている間は
        # カーソルが動かないので吸収する意味がない。
        holding = bool(self.controller.pressed) or self._click_hold is not None
        if self._pointer_prev is not None and not holding:
            self._absorb_return(pointer_raw - self._pointer_prev)
        self._pointer_prev = pointer_raw.copy()
        # 有効領域のずらし量のうち、画角からはみ出している分だけを少しずつ戻す。
        # はみ出したままだと届かない側ができる。戻す速さは手の速さに比例させる。
        # 速く動かしている間なら戻していることに気づかず、止まっている間は
        # 動かない。画角に収まっている分は残す。全部戻すと、止めた位置に
        # 合わせたずらしまで削れてカーソルがずれる。
        if now >= self._offset_hold_until:
            pace = min(1.0, self._speed / self.cfg.offset_decay_speed)
            self.mapper.relax_offset(1.0 - (1.0 - self.cfg.offset_decay) * pace)

        # ドラッグ中は平滑化を強める。範囲選択のように押したまま動かす操作は
        # 速さより滑らかさが要る。
        dragging = BUTTON_LEFT in self.controller.pressed
        drag_scale = self.cfg.drag_smooth if dragging else 1.0
        self._filter.lead = 0.0 if dragging else self.cfg.pointer_lead_sec
        self._filter.min_cutoff = self.cfg.smooth_min_cutoff * drag_scale
        self._filter.beta = self.cfg.smooth_beta * drag_scale
        # 押したまま動かす間は先読みを切る。範囲選択のような操作は速さより
        # 滑らかさが要る。実測で、先読みを入れると進み方のむらが
        # 3.5 → 5.1 ピクセルに増える。
        target = self.mapper.to_screen(pointer_raw)
        smoothed = self._filter.update(target, dt)

        # つまみ始めた時点でカーソルを止める。指を閉じる動きで手全体が少し動くため、
        # 押した瞬間には狙った場所から外れていることがある。閉じ始めた位置を
        # 保っておけば、細かいボタンでも狙ったところを押せる。
        approach = max(
            geo.clamp(limit, self.cfg.pinch_threshold_min, self.cfg.pinch_threshold_max + 0.25)
            for _, limit in thresholds.values()
        )
        status.pinch_approach = approach
        # どちらの指でも、閉じ始めたらカーソルを止める。
        closing = any(
            status.pinch[finger] < thresholds[finger][1] for finger in thresholds
        )
        left_down = BUTTON_LEFT in self.controller.pressed
        # 固定を作るのは押す前だけ。押している間に作り直すと、ドラッグの
        # 移動が固定のたびに捨てられ、カーソルがほとんど進まなくなる。
        if closing and self._click_hold is None and not left_down:
            self._click_hold = smoothed.copy()

        release_hold = False
        if self._click_hold is not None:
            limit = self.cfg.drag_break_pressed_px if left_down else self.cfg.drag_break_px
            if float(np.linalg.norm(smoothed - self._click_hold)) > limit:
                release_hold = True  # 動かした。ドラッグへ移る
            elif not closing and not left_down:
                release_hold = True  # つままずに指を開いた

        if release_hold:
            # 止めていた位置から滑らかにつなぐ。
            # 手と画面の対応をずらす方法だと、ずらし量に上限があるため
            # 積み上がると補正が半端になり、そこで瞬間移動が起きる。
            # 平滑化の出発点を止めていた位置にすれば、上限に関係なく滑らかに戻る。
            start = self._click_hold.copy()
            self._click_hold = None
            self._filter.reset()
            self._filter.update(start, dt)
            smoothed = self._filter.update(target, dt)

        output = self._click_hold if self._click_hold is not None else smoothed
        self.controller.move_to(float(output[0]), float(output[1]))

        # 5. 左ボタン。押下は press_delay_sec だけ確定を遅らせる。
        left_down = BUTTON_LEFT in self.controller.pressed
        if want_left and not left_down:
            if self._pending_press_at is None:
                self._pending_press_at = now
            if now - self._pending_press_at >= self.cfg.press_delay_sec:
                self.controller.set_button(BUTTON_LEFT, True, now)
                self._pending_press_at = None
        elif not want_left:
            self._pending_press_at = None
            if left_down:
                self.controller.set_button(BUTTON_LEFT, False, now)

        # 6. 右クリック。つまんだ瞬間に 1 回だけ送る。左ボタン中は無効。
        left_down = BUTTON_LEFT in self.controller.pressed
        # 中指が人差し指よりはっきり親指に近いときだけ右クリックにする。
        # 両方の値が近いと、どちらでつまんだのか区別できず誤爆する。
        if (
            self.cfg.enable_right_click
            and want_middle
            and not self._middle_prev
            and not left_down
            and not want_left
            and middle_ratio + self.cfg.right_click_margin < index_ratio
        ):
            self.controller.click(BUTTON_RIGHT, now)
        self._middle_prev = want_middle

        status.left_down = BUTTON_LEFT in self.controller.pressed
        if status.left_down:
            self.note = "click" if self._click_hold is not None else "drag"
        else:
            self.note = f"tracking ({pose.value})"
