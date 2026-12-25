# -*- coding: utf-8 -*-
"""NavigatorConfig：地图/决策/执行三层参数集中处。

除地图像素标定外，新决策层的数值均为**未标定起步默认值**，只为让离线逻辑可运行；实机按日志只调这里。
旧注意力框、track 确认帧数、锁定宽限、旧射程学习/探针参数已随架构废除。
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NavigatorConfig:
    # ---- 实测单位换算（地图/屏幕<->世界）----
    px_per_mm_x: float = 15.73
    px_per_mm_y: float = 14.08
    feet_offset_y_px: float = 22.0
    # ---- 平台归属 / 换层几何（build_map 连通图与运行时共用）----
    same_layer_y_tol_px: float = 40.0
    same_platform_y_tol_mm: float = 2.84
    monster_platform_x_margin_mm: float = 1.53
    jump_max_height_px: float = 75.0
    jump_band_min_px: float = 35.0
    jump_band_max_px: float = 85.0
    rope_attach_tol_mm: float = 6.0
    rope_attach_x_margin_mm: float = 1.53
    platform_land_y_tol_mm: float = 1.70
    platform_land_x_margin_mm: float = 1.53
    platform_end_tol_mm: float = 0.38

    # ---- 决策层：降频 + 滞回（未标定起步默认值）----
    decision_period_sec: float = 0.20          # 顶层决策拍周期；执行层不受此限制
    decision_switch_confirm_sec: float = 0.15  # 挑战者需连续胜出的确认延迟
    decision_switch_margin: float = 10.0       # 挑战者相对当前决策的最小领先分
    platform_rebind_confirm_sec: float = 0.15   # 当前真实平台不再匹配后，另一真实平台需连续确认多久才切换
    platform_lost_grace_sec: float = 0.80       # 世界脚底短暂无法匹配任何平台时保留最后真实平台的宽限（不降级 __temp__）
    attack_reward_px: float = 1500.0           # 命中收益折算到分数（与路程同轴）
    walk_cost_px_per_px: float = 1.0           # 剩余走路距离的分数权重
    turn_penalty_px: float = 40.0              # 需要反向/转身时的惩罚
    movement_trend_bonus_px: float = 25.0      # 顺当前移动趋势的补偿
    movement_trend_window_sec: float = 0.12    # 估计玩家自身移动趋势的短窗
    move_direction_min_hold_sec: float = 0.50  # 同平台 MOVE_TO 保持当前方向的最小时间（未标定；用户建议0.4~0.6s）
    move_direction_reverse_margin: float = 100.0  # 反方向最高分必须高出当前方向最高分此余量才准掉头（未标定；用户建议80~120）
    attack_intent_min_mean: float = 0.5        # 同平台目标后验均值达到此值才决策 ATTACK，否则 MOVE_TO
    # Attack 物理候选包络（未标定起步值；当前有效命中样本 |dx|<340、dy∈[-80,+60]px 附近，留少量余量）
    attack_max_abs_dx_px: float = 360.0        # 已有样本格的 |dx| 硬上限；超过只 MOVE_TO 靠近，不 ATTACK
    attack_unknown_max_abs_dx_px: float = 240.0  # attempts==0 未知格探索更紧的水平包络（未标定；先靠近到240px内才允许首次试探）
    attack_max_dy_up_px: float = 100.0         # 目标在玩家上方（dy<0）最大允许 |dy|
    attack_max_dy_down_px: float = 80.0        # 目标在玩家下方（dy>0）最大允许 dy
    exploratory_attack_cooldown_sec: float = 3.0  # 仅 attempts==0 的未知格探索：两次未知格 ATTACK 承诺的最小间隔
    patrol_baseline_score: float = 0.0         # Patrol 保底分
    action_continuity_bonus_px: float = 30.0   # 继续当前已承诺意图/平台的粘性分
    climb_off_base_score: float = -40.0        # 在绳上时 ClimbOff 基础分（未标定）；另有高切换门槛
    climb_off_switch_margin: float = 120.0     # ClimbOff 挑战当前动作所需的额外门槛（防溜溜球）
    # 同列表中的平台探索项（无可见怪时仍能巡逻到别的平台）：未标定起步值
    exploration_reward_px: float = 260.0
    explore_unvisited_bonus_px: float = 120.0
    explore_revisit_penalty_px: float = 80.0

    # ---- 换层路程成本（分数单位 px，未标定）----
    jump_cost_px: float = 90.0
    drop_cost_px: float = 80.0
    climb_up_cost_px: float = 120.0
    climb_down_cost_px: float = 100.0
    failed_transition_cooldown_sec: float = 180.0  # 落点不在目标平台时封锁该有向路线；0=不记忆

    # ---- 执行层：保持/落地/DROP/绳对准/抓绳/下绳（原物理闭环参数，未标定起点）----
    hold_max_sec: float = 60.0
    jump_reverse_pause_sec: float = 0.10
    land_stable_tol_px: float = 2.5
    land_stable_sec: float = 0.12
    land_min_air_sec: float = 0.30
    landing_unknown_timeout_sec: float = 0.50    # 锚点已稳定但世界脚底在绳/空中无法匹配任何平台：观察多久后丢弃本次（不判失败/不换平台）
    ground_macro_stall_timeout_sec: float = 1.50  # 地面宏阶段（助跑/走位）连续多久无明显位移判定卡死（未标定起点）
    ground_macro_stall_min_progress_mm: float = 0.30  # 地面宏阶段参考点至少推进多少毫米才刷新无进展计时（未标定起点）
    drop_point_tol_mm: float = 0.38
    drop_rope_clearance_mm: float = 2.0         # 下跳点与附着在源/目标平台的绳心最小水平间距（未标定起点；防 down+jump 挂绳）
    drop_release_pause_sec: float = 0.06
    drop_total_sec: float = 0.38
    drop_pre_sec: float = 0.06
    rope_stuck_sec: float = 0.30
    rope_stuck_min_move_px: float = 2.0
    rope_release_pause_sec: float = 0.08
    # 地图对准：只用小地图世界位置；容差单位 mm（rope_align_tol_mm*px_per_mm_x≈8px）
    rope_align_tol_mm: float = 0.50            # 松键/首选对准的目标带宽
    rope_align_hard_tol_mm: float = 0.62       # 兼容旧配置；中心对准最终带见 rope_align_accept_tol_mm
    rope_align_accept_tol_mm: float = 1.00     # 中心对准最终容忍≈一个小地图像素；预算用完仍在此带内可接受
    rope_align_max_corrections: int = 2        # 停稳后首选带外、最终带内：最多反向轻推补按几次（有界防来回点按）
    rope_inplace_align_tol_mm: float = 0.25    # 原地微调各目标偏移的首选带（窄于半间距，避免三个偏移互相误接受）
    rope_inplace_accept_tol_mm: float = 0.50   # 原地微调最终容忍
    # 短助跑扫掠跳抓（CLIMB_UP 主路径；朝平台更宽一侧跳，站在另一侧 1.0~1.5mm 处）
    rope_sweep_offset_min_mm: float = 1.00
    rope_sweep_offset_max_mm: float = 1.50
    rope_sweep_dir_hold_min_sec: float = 0.10
    rope_sweep_dir_hold_max_sec: float = 0.18
    rope_sweep_landing_clearance_mm: float = 3.00  # 落点侧越过绳芯需留的余量（暂定，可调）；不足则走原地微调
    rope_inplace_offsets_mm: tuple = (0.0, -0.5, 0.5)  # 极窄边缘回退：按顺序相对地图绳心微调原地 Up+Space
    rope_catch_confirm_world_samples: int = 3  # world_y 朝绳顶推进所需的新鲜不重复小地图样本数
    # 抓上后在本次运行内反校准 rope.x（不改地图 JSON）
    rope_calib_min_samples: int = 4
    rope_calib_max_spread_mm: float = 0.30
    rope_calib_max_abs_mm: float = 0.75
    rope_align_position_timeout_sec: float = 0.80  # 无新鲜小地图位置的最长等待；期间不按键
    rope_coast_lead_sec: float = 0.10
    rope_velocity_window_sec: float = 0.20
    rope_velocity_min_span_sec: float = 0.04
    rope_stop_window_sec: float = 0.06
    rope_stop_disp_px: float = 1.0
    rope_settle_timeout_sec: float = 0.45
    rope_cooldown_min_sec: float = 10.0
    rope_cooldown_max_sec: float = 15.0
    rope_grab_retries: int = 1                 # 兼容旧配置字段；上绳重试现由扫掠(正向+反向)/原地偏移列表决定
    rope_grab_leave_px: float = 2.0
    rope_grab_fallback_tol_px: float = 2.0
    rope_grab_near_tol_px: float = 4.0
    rope_grab_still_fail_sec: float = 0.40
    rope_top_min_elapsed_sec: float = 0.80
    rope_top_no_improve_sec: float = 0.35
    rope_top_min_rise_px: float = 6.0
    rope_top_progress_eps_px: float = 0.25
    climb_down_leave_px: float = 2.5
    climb_down_slide_min_sec: float = 0.15
    climb_down_slide_max_sec: float = 0.55
    climb_down_target_tol_mm: float = 0.85
    climb_down_grab_timeout_sec: float = 0.60
    patrol_edge_margin_mm: float = 4.0
    patrol_viewport_margin_px: float = 320.0

    def __post_init__(self) -> None:
        nonneg = (
            "px_per_mm_x", "px_per_mm_y", "same_layer_y_tol_px", "same_platform_y_tol_mm",
            "monster_platform_x_margin_mm", "jump_max_height_px", "jump_band_min_px", "jump_band_max_px",
            "rope_attach_tol_mm", "rope_attach_x_margin_mm", "platform_land_y_tol_mm", "platform_land_x_margin_mm",
            "platform_end_tol_mm", "decision_period_sec", "decision_switch_confirm_sec", "decision_switch_margin",
            "platform_rebind_confirm_sec", "platform_lost_grace_sec",
            "attack_reward_px", "walk_cost_px_per_px", "turn_penalty_px",
            "attack_max_abs_dx_px", "attack_unknown_max_abs_dx_px", "attack_max_dy_up_px", "attack_max_dy_down_px", "exploratory_attack_cooldown_sec",
            "movement_trend_bonus_px", "movement_trend_window_sec", "move_direction_min_hold_sec",
            "move_direction_reverse_margin", "patrol_baseline_score",
            "action_continuity_bonus_px", "climb_off_switch_margin", "exploration_reward_px",
            "explore_unvisited_bonus_px", "explore_revisit_penalty_px", "jump_cost_px", "drop_cost_px",
            "climb_up_cost_px", "climb_down_cost_px", "failed_transition_cooldown_sec", "hold_max_sec",
            "jump_reverse_pause_sec", "land_stable_tol_px", "land_stable_sec", "land_min_air_sec",
            "landing_unknown_timeout_sec", "ground_macro_stall_timeout_sec", "ground_macro_stall_min_progress_mm", "drop_point_tol_mm", "drop_rope_clearance_mm", "drop_release_pause_sec", "drop_total_sec", "drop_pre_sec",
            "rope_stuck_sec", "rope_stuck_min_move_px", "rope_release_pause_sec", "rope_align_tol_mm",
            "rope_inplace_align_tol_mm", "rope_inplace_accept_tol_mm",
            "rope_sweep_offset_min_mm", "rope_sweep_offset_max_mm", "rope_sweep_dir_hold_min_sec",
            "rope_sweep_dir_hold_max_sec", "rope_sweep_landing_clearance_mm",
            "rope_calib_max_spread_mm", "rope_calib_max_abs_mm",
            "rope_align_hard_tol_mm", "rope_align_accept_tol_mm", "rope_align_position_timeout_sec", "rope_coast_lead_sec", "rope_velocity_window_sec",
            "rope_velocity_min_span_sec", "rope_stop_window_sec", "rope_stop_disp_px", "rope_settle_timeout_sec",
            "rope_cooldown_min_sec", "rope_cooldown_max_sec", "rope_grab_leave_px",
            "rope_grab_fallback_tol_px", "rope_grab_near_tol_px", "rope_grab_still_fail_sec",
            "rope_top_min_elapsed_sec", "rope_top_no_improve_sec", "rope_top_min_rise_px",
            "rope_top_progress_eps_px", "climb_down_leave_px", "climb_down_slide_min_sec",
            "climb_down_slide_max_sec", "climb_down_target_tol_mm", "climb_down_grab_timeout_sec",
            "patrol_edge_margin_mm", "patrol_viewport_margin_px", "feet_offset_y_px",
        )
        for name in nonneg:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"NavigatorConfig.{name} 必须是非负有限数，实际 {value!r}")
        for name in ("px_per_mm_x", "px_per_mm_y", "hold_max_sec", "drop_total_sec", "decision_period_sec"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"NavigatorConfig.{name} 必须 >0")
        if float(self.attack_unknown_max_abs_dx_px) > float(self.attack_max_abs_dx_px) + 1e-9:
            raise ValueError("attack_unknown_max_abs_dx_px 不得大于 attack_max_abs_dx_px")
        if float(self.jump_band_max_px) < float(self.jump_band_min_px):
            raise ValueError("jump_band_max_px 必须 >= jump_band_min_px")
        if not (0.0 <= float(self.attack_intent_min_mean) <= 1.0):
            raise ValueError("attack_intent_min_mean 必须在 0..1")
        if isinstance(self.rope_grab_retries, bool) or int(self.rope_grab_retries) < 0:
            raise ValueError("rope_grab_retries 必须 >=0 的整数")
        if float(self.rope_cooldown_max_sec) < float(self.rope_cooldown_min_sec) or float(self.rope_cooldown_min_sec) <= 0.0:
            raise ValueError("rope_cooldown 范围无效")
        if float(self.rope_align_hard_tol_mm) < float(self.rope_align_tol_mm):
            raise ValueError("rope_align_hard_tol_mm 必须 >= rope_align_tol_mm")
        if float(self.rope_align_accept_tol_mm) + 1e-9 < float(self.rope_align_tol_mm):
            raise ValueError("rope_align_accept_tol_mm 必须 >= rope_align_tol_mm")
        if float(self.rope_inplace_accept_tol_mm) + 1e-9 < float(self.rope_inplace_align_tol_mm):
            raise ValueError("rope_inplace_accept_tol_mm 必须 >= rope_inplace_align_tol_mm")
        if float(self.rope_sweep_offset_max_mm) + 1e-9 < float(self.rope_sweep_offset_min_mm) or float(self.rope_sweep_offset_min_mm) <= 0.0:
            raise ValueError("rope_sweep_offset 范围无效")
        if float(self.rope_sweep_dir_hold_max_sec) + 1e-9 < float(self.rope_sweep_dir_hold_min_sec) or float(self.rope_sweep_dir_hold_min_sec) <= 0.0:
            raise ValueError("rope_sweep_dir_hold 范围无效")
        for name in ("rope_align_max_corrections", "rope_catch_confirm_world_samples", "rope_calib_min_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"{name} 必须是 >=1 的整数")
        offsets = self.rope_inplace_offsets_mm
        if isinstance(offsets, (str, bytes)) or not tuple(offsets):
            raise ValueError("rope_inplace_offsets_mm 必须是非空偏移序列")
        for value in offsets:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError("rope_inplace_offsets_mm 每项必须是有限数")
        if float(self.rope_align_position_timeout_sec) <= 0.0:
            raise ValueError("rope_align_position_timeout_sec 必须 >0")
        if float(self.climb_down_slide_max_sec) < float(self.climb_down_slide_min_sec):
            raise ValueError("climb_down_slide 范围无效")
