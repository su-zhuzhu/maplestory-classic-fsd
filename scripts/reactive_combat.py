# -*- coding: utf-8 -*-
"""reactive_combat.py —— 新轻量反应式战斗的纯逻辑（无 cv2/ONNX/Win32/发键，供 scripts/main.py 使用与离线单测）

2026-12-22 用户新规则（覆盖旧的“只打同层/朝向成本评分”）：
  * MonsterTrackTracker 只做 IoU 稳定ID，不参与选谁。
  * 观察资格仍保留：只有当前帧真实 observed、累计>=target_confirm_hits帧且存续>=target_confirm_age_sec 的怪才可参战；
    predicted旧框/一闪而过的ID不能成为目标，也不能让巡逻被“假目标”打断。
  * pick_target 用怪物框底边 y2 与玩家脚底 y（名字牌锚点y + player_feet_offset_y_px）的差判断是否同层：
        abs(monster.y2 - player_feet_y) <= same_layer_y_tolerance_px（根 config.py 默认40，建议35~45）。
    第一优先：同层怪中 |dx|（怪框中心x-玩家x）最近的一只；并列取track_id较小者。
    第二优先：同层无怪时，从其他层怪中选 |dx| 最近的一只。
    目标防抖：上一帧锁定目标仍满足确认资格且仍在“当前被选中的同一优先级层”时，只有新目标比它近至少
        target_switch_min_improvement_px（根config默认30px）才切换；否则保留上一目标。上一目标消失/未确认/
    不再属于该优先级（例如新出现了同层怪，而旧目标在别层）则立即按新优先级选。
  * 同层目标：沿用 D 技能主动测距学习器决定 ATTACK / APPROACH（normal/probe/explore/vertical_trial...）。
  * 其他层目标：只返回 mode="pursue"（追击并换层靠近），不按D、不计学习；由 main 的巡逻导航按
    layer_relation=above/below 找上行/下行路线；实测进入同层容差后才回到 attack/approach。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from humanlike_control import HumanlikeConfig, DIR_LEFT, DIR_RIGHT

TIER_SAME_LAYER = "same_layer"
TIER_OTHER_LAYER = "other_layer"
RELATION_SAME = "same"
RELATION_ABOVE = "above"
RELATION_BELOW = "below"


@dataclass(frozen=True)
class ReactiveConfig:
    provisional_range_px: float = 120.0       # 学习器未 ready 时的临时交战距离（不是学到的射程）
    same_layer_y_tolerance_px: float = 40.0   # abs(怪物框底边y2 - 玩家脚底y) <= 此值才算同层（config.py 同名字段）
    player_feet_offset_y_px: float = 22.0     # 玩家脚底 y = 名字牌锚点中心 y + 此偏移
    target_switch_min_improvement_px: float = 30.0  # 同优先级内换目标所需的最小“更近”幅度，防等距抽搐
    track_iou_threshold: float = 0.30         # 轻量IoU关联阈值
    track_max_age_sec: float = 0.28           # 漏检短时保持上限（只给可见/调试，不用于选目标）
    attack_skill_name: str = "skill_d"        # 当前唯一自动技能 D 的独立学习账本名（A只是普通攻击，不参与）
    target_confirm_hits: int = 4              # 至少被观测到这么多帧（新track首帧hits=1）
    target_confirm_age_sec: float = 0.20      # 且首次观测至今至少这么久；predicted旧框一律不选

    def __post_init__(self) -> None:
        if isinstance(self.target_confirm_hits, bool) or int(self.target_confirm_hits) != self.target_confirm_hits or int(self.target_confirm_hits) < 1:
            raise ValueError("target_confirm_hits 必须是 >=1 的整数")
        for name in ("track_max_age_sec", "target_confirm_age_sec", "same_layer_y_tolerance_px",
                     "target_switch_min_improvement_px"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} 必须是非负有限数，实际 {value!r}")
        if not math.isfinite(float(self.provisional_range_px)) or float(self.provisional_range_px) <= 0.0:
            raise ValueError("provisional_range_px 必须是正的有限数")
        if not math.isfinite(float(self.player_feet_offset_y_px)):
            raise ValueError("player_feet_offset_y_px 必须是有限数")


@dataclass
class MonsterTrack:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    last_seen: float
    observed: bool = True
    conf: float = 0.0
    hits: int = 1
    det_index: int | None = None      # 本帧观测框在输入 detections 序列中的下标（仅观测到的轨迹有；供debug把ID标回原始红框）
    first_seen: float = 0.0           # 本条轨迹首次被观测到的时刻；用于确认存续时长

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def is_predicted(self) -> bool:
        return not bool(self.observed)   # 旧 HitFeedbackDetector 只对当前帧真实检测框做像素确认


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 1e-9 else 0.0


class MonsterTrackTracker:
    """贪心 IoU 跟踪：每帧先匹配旧轨迹，再给未匹配的新框分配 track_id。纯内存。"""

    def __init__(self, cfg: ReactiveConfig | None = None) -> None:
        self.cfg = cfg or ReactiveConfig()
        self._next_id = 1
        self._tracks: list[MonsterTrack] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []

    def update(self, detections: Iterable, now: float) -> list[MonsterTrack]:
        now = float(now)
        # 保留调用方原始 detections 下标：过滤非法框后下标会错位，不能拿过滤后的下标标原始红框。
        boxes: list[tuple[float, float, float, float, float, int]] = []
        for original_index, d in enumerate(detections or ()):
            try:
                x1, y1, x2, y2, conf = float(d.x1), float(d.y1), float(d.x2), float(d.y2), float(getattr(d, "conf", 0.0))
            except (AttributeError, TypeError, ValueError):
                continue
            if all(math.isfinite(v) for v in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2, conf, original_index))
        old = self._tracks
        for tr in old:
            tr.observed = False
            tr.det_index = None
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(old):
            for bi, (x1, y1, x2, y2, _c, _orig) in enumerate(boxes):
                iou = _iou((tr.x1, tr.y1, tr.x2, tr.y2), (x1, y1, x2, y2))
                if iou >= float(self.cfg.track_iou_threshold):
                    pairs.append((iou, ti, bi))
        pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
        used_t: set[int] = set()
        used_b: set[int] = set()
        for _iou_v, ti, bi in pairs:
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti); used_b.add(bi)
            tr = old[ti]
            x1, y1, x2, y2, conf, original_index = boxes[bi]
            tr.x1, tr.y1, tr.x2, tr.y2 = x1, y1, x2, y2
            tr.last_seen = now
            tr.observed = True
            tr.conf = conf
            tr.hits += 1
            tr.det_index = original_index
        survivors: list[MonsterTrack] = []
        for tr in old:
            if tr.observed or (now - tr.last_seen) <= float(self.cfg.track_max_age_sec):
                survivors.append(tr)
        for bi, (x1, y1, x2, y2, conf, original_index) in enumerate(boxes):
            if bi in used_b:
                continue
            survivors.append(MonsterTrack(self._next_id, x1, y1, x2, y2, now, True, conf, 1, det_index=original_index, first_seen=now))
            self._next_id += 1
        self._tracks = survivors
        return list(survivors)


@dataclass(frozen=True)
class TargetPick:
    target: MonsterTrack | None
    tier: str | None                  # same_layer / other_layer / None
    candidates: tuple[MonsterTrack, ...] = ()   # 本次全部已确认可观察目标（按输入顺序）
    nearest_track_id: int | None = None         # 不考虑防抖时当前优先级里|dx|最近的ID
    kept_previous: bool = False                 # 是否因防抖保留了上帧目标（它不是当前最近）
    reason: str = ""


def pick_target(tracks: Iterable[MonsterTrack], *, player_x: float, player_feet_y: float,
                same_layer_y_tolerance: float = 40.0, previous_id: int | None = None,
                switch_min_improvement_px: float = 30.0) -> TargetPick:
    """按用户规则选一只：同层(|y2-feet|<=tol)按|dx|最近；无同层再从其他层按|dx|最近；同优先级内防抖。

    tracks 应是已经通过observed/确认门槛的候选；本函数只负责层级分类、距离排序与防抖。
    距离=|怪框中心x-player_x|（水平接近距离）；并列时取track_id较小者保证确定性。
    """
    eligible = [t for t in (tracks or ()) if getattr(t, "observed", True)]
    if not eligible:
        return TargetPick(None, None, (), None, False, "no eligible target")
    try:
        px, feet = float(player_x), float(player_feet_y)
        tol = float(same_layer_y_tolerance)
        improvement = float(switch_min_improvement_px)
    except (TypeError, ValueError):
        return TargetPick(None, None, tuple(eligible), None, False, "invalid player geometry")
    if not all(math.isfinite(v) for v in (px, feet, tol, improvement)) or tol < 0.0 or improvement < 0.0:
        return TargetPick(None, None, tuple(eligible), None, False, "non-finite player geometry")

    def bottom_dy(t: MonsterTrack) -> float:
        return float(t.y2) - feet

    same = [t for t in eligible if abs(bottom_dy(t)) <= tol + 1e-9]
    tier = TIER_SAME_LAYER if same else TIER_OTHER_LAYER
    pool = same if same else eligible
    def nearest_key(t: MonsterTrack):
        return (abs(float(t.cx) - px), int(t.track_id))
    best = min(pool, key=nearest_key)
    best_d = abs(float(best.cx) - px)
    chosen = best
    kept = False
    prev = next((t for t in pool if int(t.track_id) == int(previous_id)), None) if previous_id is not None else None
    if prev is not None and int(prev.track_id) != int(best.track_id):
        prev_d = abs(float(prev.cx) - px)
        if prev_d - best_d + 1e-9 < improvement:
            chosen = prev
            kept = True
    reason = (f"tier={tier} nearest=#{int(best.track_id)} d={best_d:.1f} "
              f"{'kept_previous' if kept else 'selected'}=#{int(chosen.track_id)} d={abs(float(chosen.cx) - px):.1f}")
    return TargetPick(chosen, tier, tuple(eligible), int(best.track_id), kept, reason)


@dataclass(frozen=True)
class CombatDecision:
    mode: str                       # none / attack / approach(同层) / pursue(其他层：追击换层靠近，不出招)
    target_id: int | None = None
    direction: str | None = None    # 攻击朝向/接近/追击方向 left/right（dx==0用patrol_dir）
    dx: float | None = None         # 怪框中心x - 玩家锚点x（带符号）
    dy: float | None = None         # 怪框中心y - 玩家锚点y（带符号；供测距学习器）
    abs_dx: float | None = None
    exploratory: bool = False       # 仅同层ATTACK：当前射程外的学习性出招（probe/explore）
    probe: bool = False
    attack_reason: str = ""
    reason: str = ""
    predicted: bool = False
    candidates: tuple[MonsterTrack, ...] = ()
    # ---- 2026-12-22 新选怪口径 ----
    same_layer: bool = True
    layer_relation: str = RELATION_SAME      # same / above / below（按怪框底边相对玩家脚底）
    target_bottom_y: float | None = None
    player_feet_y: float | None = None
    target_bottom_dy: float | None = None    # 怪框底边y2 - 玩家脚底y
    target_tier: str = TIER_SAME_LAYER
    target_kept_previous: bool = False
    pick_reason: str = ""


class ReactiveCombat:
    """选怪 + 同层战斗决策 + 其他层追击标记（纯逻辑，状态只有上一锁定目标ID与确认门槛）。"""

    def __init__(self, cfg: ReactiveConfig | None = None, humanlike_cfg: HumanlikeConfig | None = None) -> None:
        self.cfg = cfg or ReactiveConfig()
        self._humanlike_cfg = humanlike_cfg or HumanlikeConfig()   # 保留兼容旧构造签名，新pick_target不使用朝向成本权重
        self.last_target_id: int | None = None                    # 目标防抖：上一帧锁定且仍合格的ID

    def reset(self) -> None:
        self.last_target_id = None

    def decide(self, tracks: Iterable[MonsterTrack], player_center: tuple[float, float] | None,
               patrol_dir: str, now: float, learner=None) -> CombatDecision:
        if player_center is None:
            self.reset()                    # 无锚点不保留旧锁定，免得恢复时用过时优先级
            return CombatDecision("none", reason="no player anchor", candidates=())
        try:
            ax, ay = float(player_center[0]), float(player_center[1])
        except (TypeError, ValueError, IndexError):
            self.reset()
            return CombatDecision("none", reason="invalid player anchor", candidates=())
        if not (math.isfinite(ax) and math.isfinite(ay)):
            self.reset()
            return CombatDecision("none", reason="invalid player anchor", candidates=())
        eligible: list[MonsterTrack] = []
        for tr in tracks or ():
            # 观察资格不放宽：predicted旧框、一闪而过的误检不可选、不可打断巡逻。
            if not tr.observed:
                continue
            if int(tr.hits) < int(self.cfg.target_confirm_hits):
                continue
            if (float(now) - float(tr.first_seen)) + 1e-9 < float(self.cfg.target_confirm_age_sec):
                continue
            eligible.append(tr)
        feet_y = ay + float(self.cfg.player_feet_offset_y_px)
        pick = pick_target(eligible, player_x=ax, player_feet_y=feet_y,
                           same_layer_y_tolerance=float(self.cfg.same_layer_y_tolerance_px),
                           previous_id=self.last_target_id,
                           switch_min_improvement_px=float(self.cfg.target_switch_min_improvement_px))
        target = pick.target
        if target is None:
            self.reset()
            return CombatDecision("none", reason=pick.reason or "no confirmed target", candidates=())
        self.last_target_id = int(target.track_id)
        dx, dy = target.cx - ax, target.cy - ay
        abs_dx = abs(dx)
        direction = DIR_RIGHT if dx > 0 else (DIR_LEFT if dx < 0 else patrol_dir)
        predicted = not target.observed
        bottom_dy = float(target.y2) - feet_y
        same_layer = abs(bottom_dy) <= float(self.cfg.same_layer_y_tolerance_px) + 1e-9
        relation = RELATION_SAME if same_layer else (RELATION_ABOVE if bottom_dy < 0.0 else RELATION_BELOW)
        common = dict(candidates=tuple(eligible), same_layer=bool(same_layer), layer_relation=relation,
                      target_bottom_y=float(target.y2), player_feet_y=float(feet_y), target_bottom_dy=float(bottom_dy),
                      target_tier=pick.tier or TIER_SAME_LAYER, target_kept_previous=bool(pick.kept_previous),
                      pick_reason=pick.reason)
        if not same_layer:
            # 其他层：第二优先选中即进入COMBAT追击；不按D（未进同层容差），不消耗试探/学习样本。
            reason = (f"pursue_{relation} #{target.track_id} abs_dx={abs_dx:.1f} bottom_dy={bottom_dy:+.1f} "
                      f"(tol±{float(self.cfg.same_layer_y_tolerance_px):g}) {pick.reason}")
            return CombatDecision("pursue", int(target.track_id), direction, dx, dy, abs_dx, False, False, "", reason, predicted, **common)

        exploratory = False
        probe = False
        attack_reason = ""
        should_attack = False
        if learner is not None:
            d = learner.decide_attack(self.cfg.attack_skill_name, abs_dx, dy, now=now)
            est = d.estimate
            if est.ready:
                should_attack = bool(d.attack)
                exploratory = bool(d.attack and d.exploratory)
                probe = bool(d.attack and d.probe)
                attack_reason = d.mode
            elif d.mode == "collect" and d.attack:
                should_attack = abs_dx <= float(self.cfg.provisional_range_px)
                attack_reason = "collect" if should_attack else "approach_for_collect"
            else:
                should_attack = False
                attack_reason = d.mode
        else:
            should_attack = abs_dx <= float(self.cfg.provisional_range_px)
            attack_reason = "provisional" if should_attack else "approach_provisional"

        if should_attack:
            return CombatDecision("attack", int(target.track_id), direction, dx, dy, abs_dx, exploratory, probe, attack_reason,
                                  f"attack #{target.track_id} {attack_reason} {pick.reason}", predicted, **common)
        return CombatDecision("approach", int(target.track_id), direction, dx, dy, abs_dx, False, False, attack_reason,
                              f"approach #{target.track_id} abs_dx={abs_dx:.1f} {attack_reason} {pick.reason}", predicted, **common)
