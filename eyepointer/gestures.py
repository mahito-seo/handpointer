"""手の姿勢の分類と、時間方向のヒステリシス・保持判定。

判定に使う量はすべて手のひらの大きさで割った比か、長さで正規化した比のため、
手の大小・カメラからの距離・画面内での回転に依存しない。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from . import geometry as geo
from .hand import LONG_FINGERS, THUMB_TIP, Hand


class Pose(Enum):
    """おおまかな手の形。"""

    OTHER = "other"
    PEACE = "peace"
    FIST = "fist"
    OPEN = "open"
    # 親指と小指を立てた形（電話をかける手つき）。音声入力の切り替えに使う。
    CALL = "call"


@dataclass
class PoseThresholds:
    """姿勢判定の閾値。既定値は合成モデルでの実測値から決めている。

    参考値（曲げた指 / 伸ばした指の伸び具合）= 0.40 / 1.00、
    ピースの 2 本指の開き 39 度、閉じた 2 本指 1 度。
    """

    extended_min: float = 0.80
    curled_max: float = 0.78
    # 指先が手のひらに近ければ、伸び具合が高く出ていても曲げているとみなす。
    # 指をカメラ側へ折り込むと、関節が投影上で重なって伸び具合が当てにならなく
    # なる。そのときでも指先と手のひらの距離は素直に小さくなる。
    curled_tip_max: float = 0.80
    # 指先の位置で「曲げている」と判断してよい伸び具合の上限。
    # まっすぐ伸びている指は、指先がどこにあっても伸ばしているとみなす。
    curled_tip_straight_max: float = 0.92
    # 伸び具合を問わず「曲げている」とみなす、指先と手のひらの距離。
    # 小指は短く landmark が揺れやすいうえ、指自体を伸ばしたまま根元だけで
    # 畳む折り方がある。実機で、しっかり畳んだ小指の伸び具合が 0.96 と出て
    # （指先の距離は 0.50）、上の 2 条件のどちらも通らずピースが 11% しか
    # 通らなかった。パーは指先がここまで近づかない（実測で、倒しても 0.64、
    # 45 度以内なら 0.92）。
    curled_tip_sure: float = 0.60
    peace_spread_min: float = 12.0
    # ピースと認めるための、親指と人差し指・中指の先の距離（手のひら比）の下限。
    # 人差し指をまっすぐ伸ばしたまま親指を先端に付けると、指の形だけ見れば
    # ピースとほとんど同じになる。親指が付いている間はピースとみなさない。
    peace_pinch_min: float = 0.45
    # 立てた 2 本と畳んだ 2 本の、指先と手のひらの距離の差の下限。
    # 手のひら全体が傾くと指先の位置は一様に近づくが、この差は変わらない。
    # パーをピースと取り違えないための、いちばん効く条件。
    peace_tip_gap_min: float = 0.35
    # パーと認めるための、親指と人差し指・中指の先の距離の下限。
    open_pinch_min: float = 0.45
    # グーの判定。4 本とも曲げていて、指先が手のひらに寄っていること。
    # 親指の位置は条件に入れない。親指を握り込んだグーでは親指の先が
    # 人差し指の先のすぐ近くに来るため、親指で分けようとすると
    # 握り方によってグーと認識されなくなる。
    # 人差し指の先と手のひらの距離でも分けられない。実際の手では
    # つまんだときの値と重なる範囲がある。
    fist_straight_max: float = 0.62
    fist_tip_max: float = 0.68
    # 握った形でもつまみとして扱う、つまむ点の張り出し（手のひら比）の下限。
    # グーをつまみと取り違えるとスクロールが止まるので、グー側に余裕を取る。
    # 合成モデルでの実測は、向きを変えたグーが 0.25 まで、つまみが人差し指を
    # 0.7 まで曲げても 0.45。グーの 1.7 倍を境にする。
    pinch_reach_min: float = 0.42
    open_straight_min: float = 0.90
    open_thumb_min: float = 0.70
    # 電話の手つき。小指と親指を立て、他の 3 本を畳む。
    # 合成モデルでの実測は、小指の伸び具合が 1.00（グーとピースでは 0.39）、
    # 親指と小指の先の距離が 2.26（ピース 0.37、グー 0.43、パー 2.07）。
    # パーは 3 本を畳む条件で外れる。
    call_pinky_min: float = 0.80
    call_thumb_min: float = 0.70
    call_spread_min: float = 1.10


def is_curled(hand: Hand, finger: str, th: PoseThresholds) -> bool:
    """その指を曲げているか。

    伸び具合だけで見ると、指をカメラ側へ折り込んだときに関節が投影上で
    重なり、小さい値どうしの比になって当てにならない。指先と手のひらの
    距離はその場合でも素直に小さくなるので、どちらかが成り立てば
    曲げているとみなす。
    """
    straight = hand.straightness(finger)
    if straight <= th.curled_max:
        return True
    tip = hand.tip_to_palm_ratio(finger)
    # 指先が手のひらのすぐそばにあるなら、指が伸びていても畳んでいる
    # （指自体を伸ばしたまま根元だけで畳む折り方）。
    if tip <= th.curled_tip_sure:
        return True
    # 指先が手のひらに近くても、指がまっすぐ伸びていれば曲げてはいない。
    # この条件が無いと、指を開いただけの手をピースと取り違える。
    return tip <= th.curled_tip_max and straight <= th.curled_tip_straight_max


def is_fist_shape(hand: Hand, th: PoseThresholds | None = None) -> bool:
    """握った手の形か。親指の位置は見ない。

    親指を握り込むと親指の先が人差し指の先のすぐ近くに来るため、
    親指を条件に入れると握り方によってグーと認識されなくなる。
    """
    th = th or PoseThresholds()
    if not all(hand.straightness(f) <= th.fist_straight_max for f in LONG_FINGERS):
        return False
    tips = [hand.tip_to_palm_ratio(f) for f in LONG_FINGERS]
    return sum(tips) / len(tips) <= th.fist_tip_max


def pinch_reach(hand: Hand, finger: str = "index") -> float:
    """つまむ点が手のひらの中心からどれだけ張り出しているか（手のひら比）。

    つまむときは指先どうしが手のひらの前へ出るので大きく、握ると指先が
    手のひらに沈むので小さくなる。指先間の距離だけでは両者が重なるため、
    これで分ける。
    """
    mid = (hand.pts[THUMB_TIP] + hand.tip(finger)) / 2
    return geo.dist(mid, hand.palm_center) / hand.palm_size


def pinch_allowed(hand: Hand, th: PoseThresholds | None = None) -> bool:
    """つまみとして扱ってよい手か。

    握る動作の途中では親指の先と人差し指の先が近づく。距離だけを見ると
    つまんだのと区別がつかず、握るたびにクリックが出て範囲選択になる。
    握った形の間はつまみとして扱わない。

    ただし、他の指をしっかり畳んだままつまむ持ち方は、指の曲がり具合だけ
    見ると握った形と区別がつかない。つまむ点が手のひらの前へ張り出して
    いれば、握ってはいないのでつまみとして扱う。
    """
    th = th or PoseThresholds()
    if not is_fist_shape(hand, th):
        return True
    return pinch_reach(hand) >= th.pinch_reach_min


def tip_gap(hand: Hand) -> float:
    """立てた 2 本と畳んだ 2 本の、指先と手のひらの距離の差。

    ピースなら大きく、手を開いていれば 0 付近になる。手のひらの向きが
    変わると指先の位置は一様に近づくが、差は残るため取り違えにくい。
    """
    raised = min(hand.tip_to_palm_ratio("index"), hand.tip_to_palm_ratio("middle"))
    folded = max(hand.tip_to_palm_ratio("ring"), hand.tip_to_palm_ratio("pinky"))
    return raised - folded


def classify_pose(hand: Hand, th: PoseThresholds | None = None) -> Pose:
    """手の形を 4 種類に分類する。"""
    th = th or PoseThresholds()
    straight = {f: hand.straightness(f) for f in LONG_FINGERS}

    if (
        straight["index"] >= th.extended_min
        and straight["middle"] >= th.extended_min
        and is_curled(hand, "ring", th)
        and is_curled(hand, "pinky", th)
        and hand.spread_deg("index", "middle") >= th.peace_spread_min
        and min(hand.pinch_ratio("index"), hand.pinch_ratio("middle")) >= th.peace_pinch_min
        and tip_gap(hand) >= th.peace_tip_gap_min
    ):
        return Pose.PEACE

    if (
        straight["pinky"] >= th.call_pinky_min
        and is_curled(hand, "index", th)
        and is_curled(hand, "middle", th)
        and is_curled(hand, "ring", th)
        and hand.straightness("thumb") >= th.call_thumb_min
        and hand.pinch_ratio("pinky") >= th.call_spread_min
    ):
        return Pose.CALL

    if is_fist_shape(hand, th):
        return Pose.FIST

    if (
        all(v >= th.open_straight_min for v in straight.values())
        and hand.straightness("thumb") >= th.open_thumb_min
        and min(hand.pinch_ratio("index"), hand.pinch_ratio("middle")) >= th.open_pinch_min
    ):
        return Pose.OPEN

    return Pose.OTHER


def pose_report(hand: Hand, th: PoseThresholds | None = None) -> dict:
    """姿勢判定の内訳を返す。

    「グーと認識されない」ときに、どの条件で落ちているのかを示すために使う。
    判定そのものは classify_pose が行い、こちらは同じ条件を数値付きで並べる。
    """
    th = th or PoseThresholds()
    straight = {f: hand.straightness(f) for f in LONG_FINGERS}
    tips = {f: hand.tip_to_palm_ratio(f) for f in LONG_FINGERS}
    mean_tip = sum(tips.values()) / len(tips)
    spread = hand.spread_deg("index", "middle")
    pinch_index = hand.pinch_ratio("index")
    centimeters = {
        finger: None if (d := hand.pinch_distance(finger)) is None else d * 100.0
        for finger in ("index", "middle")
    }
    return {
        "pose": classify_pose(hand, th),
        "straightness": straight,
        "tip_to_palm": tips,
        "mean_tip": mean_tip,
        "spread": spread,
        "tip_gap": tip_gap(hand),
        # クリック判定に使っている値と、測り方ごとの値。
        "pinch": {"index": hand.pinch_gap("index"), "middle": hand.pinch_gap("middle")},
        "pinch_flat": {"index": pinch_index, "middle": hand.pinch_ratio("middle")},
        "pinch_solid": {"index": hand.pinch_solid("index"), "middle": hand.pinch_solid("middle")},
        "pinch_cm": centimeters,
        "pinch_reach": pinch_reach(hand),
        "call": {
            "小指が伸びている": straight["pinky"] >= th.call_pinky_min,
            "他の 3 本が曲がっている": all(
                is_curled(hand, f, th) for f in ("index", "middle", "ring")
            ),
            "親指が伸びている": hand.straightness("thumb") >= th.call_thumb_min,
            "親指と小指が離れている": hand.pinch_ratio("pinky") >= th.call_spread_min,
        },
        "palm_size": hand.palm_size,
        "peace": {
            "人差し指が伸びている": straight["index"] >= th.extended_min,
            "中指が伸びている": straight["middle"] >= th.extended_min,
            "薬指が曲がっている": is_curled(hand, "ring", th),
            "小指が曲がっている": is_curled(hand, "pinky", th),
            "2 本指が開いている": spread >= th.peace_spread_min,
            "親指が離れている": min(pinch_index, hand.pinch_ratio("middle")) >= th.peace_pinch_min,
            "立てた指と畳んだ指の差がある": tip_gap(hand) >= th.peace_tip_gap_min,
        },
        "fist": {
            "4 本とも曲がっている": all(v <= th.fist_straight_max for v in straight.values()),
            "指先が手のひらに近い": mean_tip <= th.fist_tip_max,
        },
        "pinch_allowed": pinch_allowed(hand, th),
    }


@dataclass
class SwipeDetector:
    """横に振る動きを見つける。

    指を立てた状態が続いている間の移動を見て、横向きに大きく動いたら
    1 度だけ発火する。誤って発火しないよう条件を重ねている。

    - 姿勢が arm_sec だけ続くまでは見ない（形を作る途中の動きを拾わない）
    - 移動量は手のひらの大きさで割って測る（カメラとの距離に依らない）
    - 縦の移動が横に対して大きいものは振ったとみなさない
    - 発火したら cooldown_sec の間は次を受け付けない
    """

    distance_palms: float = 1.0
    # 直近この秒数の移動量を見る。短いと、ゆっくり振ったときに
    # 一度も条件を満たさないまま終わる。
    window_sec: float = 1.0
    arm_sec: float = 0.20
    # 姿勢の判定が数フレーム途切れても続きとみなす猶予。
    # これが無いと、振っている最中の 1 フレームの取りこぼしで測り直しになる。
    grace_sec: float = 0.25
    cooldown_sec: float = 0.9
    vertical_tolerance: float = 0.6
    _samples: list = field(default_factory=list, init=False)
    _since: float | None = field(default=None, init=False)
    _last_active: float | None = field(default=None, init=False)
    _cooldown_until: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._samples.clear()
        self._since = None
        self._last_active = None

    def progress(self, point, palm_size: float) -> tuple[float, float]:
        """いまの横・縦の移動量（必要量に対する割合）。

        振っても切り替わらないときに、条件のどこまで届いているかを
        画面と記録で見えるようにするためのもの。
        """
        if not self._samples:
            return 0.0, 0.0
        _, x0, y0 = self._samples[0]
        scale = max(palm_size, 1e-6) * max(self.distance_palms, 1e-6)
        return (float(point[0]) - x0) / scale, (float(point[1]) - y0) / scale

    def ready(self, now: float) -> bool:
        """姿勢が十分続いて、振る動きを見はじめているか。

        形を作る途中の動きを拾わないよう、少し待ってから見はじめる。
        """
        return self._since is not None and now - self._since >= self.arm_sec

    def update(self, point, palm_size: float, active: bool, now: float) -> int:
        """右へ振ったら +1、左へ振ったら -1、それ以外は 0 を返す。"""
        if not active:
            # すぐには捨てない。判定が 1 フレーム途切れただけで測り直しになると、
            # 振り切る前に条件が満たせなくなる。
            if self._last_active is None or now - self._last_active > self.grace_sec:
                self.reset()
            return 0
        self._last_active = now
        if self._since is None:
            self._since = now
        self._samples.append((now, float(point[0]), float(point[1])))
        while self._samples and now - self._samples[0][0] > self.window_sec:
            self._samples.pop(0)

        if now - self._since < self.arm_sec or now < self._cooldown_until:
            return 0
        if len(self._samples) < 3:
            return 0

        _, x0, y0 = self._samples[0]
        scale = max(palm_size, 1e-6)
        dx = (float(point[0]) - x0) / scale
        dy = (float(point[1]) - y0) / scale
        if abs(dx) < self.distance_palms or abs(dy) > abs(dx) * self.vertical_tolerance:
            return 0

        self._cooldown_until = now + self.cooldown_sec
        self._samples.clear()
        self._since = now  # 続けて振れるよう、腕を戻す時間を置いてから再開する
        return 1 if dx > 0 else -1


class Hysteresis:
    """入りと戻りで閾値を変えるラッチ。

    1 つの閾値で判定すると、値が閾値付近で揺れたときに状態が高速に往復して
    クリックが連打される。入りを厳しく、戻りを緩くすることでこれを防ぐ。
    """

    def __init__(self, on_below: float, off_above: float) -> None:
        if not on_below < off_above:
            raise ValueError("on_below は off_above より小さくなければならない")
        self.on_below = float(on_below)
        self.off_above = float(off_above)
        self.state = False
        self.blocked = False

    def reset(self) -> None:
        self.state = False
        self.blocked = False

    def set_thresholds(self, on_below: float, off_above: float) -> None:
        """閾値を差し替える。手の写り方に合わせて毎フレーム決め直すために使う。"""
        self.on_below = float(on_below)
        self.off_above = float(max(off_above, on_below + 0.02))

    def suppress(self) -> None:
        """今の入力ではもう入らないようにする。

        グーを作る途中と解く途中は指先が一度近づくため、そのままだと
        意図しないクリックが出る。抑止をかけた後は、戻り閾値を一度
        超える（＝はっきり指を離す）まで再び入らない。
        """
        self.state = False
        self.blocked = True

    def update(self, value: float) -> bool:
        """value が小さいほど「入り」。つまむ距離のような量を想定している。"""
        if self.blocked:
            if value > self.off_above:
                self.blocked = False
            return False
        if self.state:
            if value > self.off_above:
                self.state = False
        else:
            if value < self.on_below:
                self.state = True
        return self.state


@dataclass
class HoldTimer:
    """条件が続いた時間を測り、規定時間に達したら 1 度だけ発火する。

    検出は数フレーム単位で取りこぼすことがあるため、grace_sec の間の中断は
    「続いている」とみなす。これがないと、ピースを保持しているつもりでも
    途中で計測がやり直しになって有効化できない。
    """

    hold_sec: float = 1.2
    grace_sec: float = 0.25
    _start: float | None = field(default=None, init=False)
    _last_active: float | None = field(default=None, init=False)
    _fired: bool = field(default=False, init=False)

    def reset(self) -> None:
        self._start = None
        self._last_active = None
        self._fired = False

    @property
    def progress(self) -> float:
        """0..1 の進捗。保持していないときは 0。"""
        return self._progress_at(self._last_active) if self._start is not None else 0.0

    def _progress_at(self, now: float | None) -> float:
        if self._start is None or now is None:
            return 0.0
        if self.hold_sec <= 0:
            return 1.0
        return min((now - self._start) / self.hold_sec, 1.0)

    def update(self, active: bool, now: float) -> bool:
        """条件の成否と現在時刻を渡す。規定時間に達した瞬間だけ True を返す。"""
        if active:
            if self._start is None or (
                self._last_active is not None and now - self._last_active > self.grace_sec
            ):
                self._start = now
                self._fired = False
            self._last_active = now
            if not self._fired and self._progress_at(now) >= 1.0:
                self._fired = True
                return True
            return False

        if self._last_active is not None and now - self._last_active > self.grace_sec:
            self.reset()
        return False
