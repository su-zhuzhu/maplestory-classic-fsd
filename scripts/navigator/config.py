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
    attack_intent_min_mean: float = 0.5        # 后验均值低于此值且该格已达可靠样本门槛(HitRateConfig.reliable_min_attempts)才封锁 ATTACK；低样本格继续尝试
    cross_platform_attack_enabled: bool = True # 近距异平台目标通过同一命中包络即可原地ATTACK，不强制换层；False完整回退旧行为
    # Attack 物理候选包络（名义覆盖 800×600：水平 abs(dx)≤400，上方 dy≥-300，下方 dy≤300；未标定起步值）
    attack_max_abs_dx_px: float = 400.0        # 既有样本格可覆盖的前方距离硬上限（名义宽800）；超过只 MOVE_TO 靠近，不 ATTACK
    attack_unknown_max_abs_dx_px: float = 240.0  # 冷启动半径：仅当技能尚无可靠好格(attempts>=reliable_min且mean>=门槛)时，未知格只许240px内试探；有可靠好格后未知格按400通用包络做有界探索
    attack_max_dy_up_px: float = 300.0         # 目标在玩家上方（dy<0）最大允许 |dy|（名义高600的上半）
    attack_max_dy_down_px: float = 300.0       # 目标在玩家下方（dy>0）最大允许 dy（名义高600的下半）
    exploratory_attack_cooldown_sec: float = 3.0  # 仅 attempts==0 的未知格探索：两次未知格 ATTACK 承诺的最小间隔
    patrol_baseline_score: float = 0.0         # Patrol 保底分
    action_continuity_bonus_px: float = 30.0   # 继续当前已承诺意图/平台的粘性分
    climb_off_base_score: float = -40.0        # 在绳上时 ClimbOff 基础分（未标定）；另有高切换门槛
    climb_off_switch_margin: float = 120.0     # ClimbOff 挑战当前动作所需的额外门槛（防溜溜球）
    # 同列表中的平台探索项（无可见怪时仍能巡逻到别的平台）：未标定起步值
    exploration_reward_px: float = 480.0  # 探索基础收益（未完成平台的有效收益=基础+未访问奖励）
    explore_unvisited_bonus_px: float = 240.0 # 未访问/尚未有效访问平台额外奖励：满额=exploration_reward+此值
    explore_revisit_max_reward_px: float = 560.0  # 已有效访问平台离场冷却后线性恢复到的探索收益封顶（低于未访问满额）
    explore_revisit_cooldown_sec: float = 15.0    # 离开某平台后纯探索不回头的冷却秒数；只排除探索项，不影响怪物项
    explore_stale_full_sec: float = 60.0          # 离开满多少秒恢复奖励到达封顶；须大于冷却
    explore_visit_min_dwell_sec: float = 2.0      # 在真实平台上累计新鲜接地停留多久才算有效访问完成；短暂踩点不算
    explore_route_cost_factor: float = 0.40       # 仅探索打分对整条路线成本打折；怪物成本/实际执行代价不变
    # 跨平台群怪增量收益：最佳预期收益怪已按完整单怪分计入；其余可见可到达怪按收益排序递减加权，封顶。
    monster_group_weights: tuple = (0.5, 0.25, 0.125)  # 第2/3/4只额外怪的权重；空元组=关闭群怪奖励
    monster_group_bonus_cap_px: float = 300.0          # 单平台群怪奖励总分上限，避免低质怪堆压过近怪/新图

    # ---- 换层路程成本（分数单位 px，未标定）----
    jump_cost_px: float = 90.0
    drop_cost_px: float = 80.0
    climb_up_cost_px: float = 120.0
    climb_down_cost_px: float = 100.0
    failed_transition_cooldown_sec: float = 60.0   # 跳跃/落点失败且重试用尽后封锁该有向路线的秒数；0=不记忆

    # ---- 执行层：保持/落地/DROP/绳对准/抓绳/下绳（原物理闭环参数，未标定起点）----
    hold_max_sec: float = 60.0
    jump_reverse_pause_sec: float = 0.10
    land_stable_tol_px: float = 2.5
    land_stable_sec: float = 0.12
    land_min_air_sec: float = 0.30
    land_world_confirm_samples: int = 1   # 落地轨迹成立后，新鲜小地图world脚底匹配真实平台连续多少帧即立即收尾并松方向键
    land_descent_confirm_mm: float = 0.10   # world-first落地证据①：world脚底从本次最高点已回落这么多mm（上升途中穿过平台高度不算落地）
    land_apex_plateau_sec: float = 0.15     # world-first落地证据②：world脚底在最高点附近不再上升持续这么久（正落在平台顶）
    land_source_confirm_min_sec: float = 0.60  # 未见离台帧时，起跳后至少这么久才允许把源平台当真落点（防按键延迟/起跳初段误判；小地图腾空段被遮挡仍能收尾）
    air_unconfirmed_timeout_sec: float = 3.0   # world-first腾空阶段超过此秒数仍未确认落地：作废本次并松键重决策，不封锁路线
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
    rope_sweep_gap_candidates_mm: tuple = (1.0, 2.0, 3.0)  # 扫掠可停的实际离绳距候选格(mm，按地面world.x量化格)；不再用连续随机offset当最终目标
    rope_sweep_gap_tol_mm: float = 0.25          # 实测离绳距离命中某候选格的容差；超出不算对准完成
    rope_align_pulse_min_sec: float = 0.06       # sweep对准微调最短脉冲
    rope_align_pulse_max_sec: float = 0.35       # sweep对准单次脉冲最长按住时长（想更慢可一起调小）
    rope_align_pulse_gap_sec: float = 0.25       # 两个对准脉冲之间的停键冷却：降低按键频率/给惯性更多沉降时间，不改变游戏内移动速度
    rope_align_max_pulses: int = 10              # 单次对准尝试最多发几个脉冲；超限换站位/时长档重试
    rope_align_attempt_timeout_sec: float = 5.5  # 单次对准尝试总时长上限（含脉冲间gap；放慢节奏后仍够远处走到站位）
    rope_mirror_after_failures: int = 2          # 宽侧连续失败达到此次数后允许换到绳另一侧候选
    rope_launch_explore_epsilon: float = 0.15    # 运行内学习的小概率随机探索(0=纯利用)
    jump_arm_explore_epsilon: float = 0.15       # 实测上跳边起跳位置学习的小概率随机探索(0=纯利用，1=纯探索)
    # ---- 怪物遮挡短时目标记忆（仅确认检测；occluded 只保护旧承诺，不进入打分/出招/命中采样）----
    target_memory_enabled: bool = True
    target_memory_ttl_sec: float = 0.8            # 确认检测消失后的最长记忆宽限(秒)；起点未实机标定
    target_memory_min_iou: float = 0.10           # 预测框与当前确认框关联的 IoU 门限起点
    target_memory_max_center_dist_px: float = 48.0  # 同平台预测脚底中心与确认框脚底的最大关联距离(px)起点
    target_memory_velocity_alpha: float = 0.50    # 相对锚点速度的指数平滑系数(新息权重)
    target_memory_diag_confirm_conf: float = 0.50 # 诊断置信带 ge_conf 的分界，与正式 monster 确认门槛一致
    rope_inplace_offsets_mm: tuple = (0.0, -0.5, 0.5)  # 极窄边缘回退：按顺序相对地图绳心微调原地 Up+Space
    rope_catch_confirm_world_samples: int = 3  # world_y 朝绳顶推进所需的新鲜不重复小地图样本数
    # 抓上后在本次运行内反校准 rope.x（不改地图 JSON）
    rope_calib_min_samples: int = 4
    rope_calib_max_spread_mm: float = 0.30
    rope_calib_max_abs_mm: float = 0.75
    # 意外挂绳识别与自救：落地等待/超时或临时平台上，新鲜world持续落在绳心附近且纵向在绳范围内→停止MOVE，按Up回最近上平台
    rope_hang_x_tol_mm: float = 1.00              # 世界x距绳心不超过此值才算挂在绳列（还要不在任何真实平台上）
    rope_hang_y_stable_mm: float = 0.20           # world_y在确认窗内变化不超过此值才算挂住，排除只是下落经过绳旁
    rope_hang_confirm_sec: float = 0.20           # 连续满足挂绳条件多久才启动自救
    rope_recover_confirm_samples: int = 2         # 爬到顶后新鲜world连续匹配目标平台多少帧才收尾重同步
    rope_recover_land_y_tol_mm: float = 0.60      # 自救收尾用比普通落地更紧的高度带，避免还挂在绳上段(但已落进宽容差)就提前松Up
    rope_recover_no_progress_sec: float = 2.00    # Up已按住但world_y持续不上升多久判定本轮自救无进展
    rope_recover_timeout_sec: float = 10.0        # 单轮自救总时长上限；超限松Up，pause后重试，期间仍不发MOVE
    rope_recover_retry_pause_sec: float = 0.50    # 自救无进展/超时松键后隔多久再按住Up重试
    rope_align_position_timeout_sec: float = 0.80  # 无新鲜小地图位置的最长等待；期间不按键
    rope_coast_lead_sec: float = 0.10
    rope_velocity_window_sec: float = 0.20
    rope_velocity_min_span_sec: float = 0.04
    rope_stop_window_sec: float = 0.06
    rope_stop_disp_px: float = 1.0
    rope_settle_timeout_sec: float = 0.45
    rope_cooldown_min_sec: float = 10.0
    rope_cooldown_max_sec: float = 15.0
    rope_grab_retries: int = 3                 # 抓绳失败后额外重试次数(不含首次)：上绳最多 1+N 次；扫掠正/反向轮流，原地偏移按列表循环
    jump_retries: int = 3                      # 跳跃(JUMP_UP/DROP_DOWN)落回源平台后额外重试次数(不含首次)：最多 1+N 次，用尽才 mark_blocked
    jump_retry_pause_sec: float = 0.30         # 跳跃失败落回源平台后松键停顿多久再重新接近起跳/下跳点
    rope_grab_leave_px: float = 2.0
    rope_grab_fallback_tol_px: float = 2.0
    rope_grab_near_tol_px: float = 4.0
    rope_grab_still_fail_sec: float = 0.40
    rope_grab_unconfirmed_timeout_sec: float = 1.50  # 起抓后超过此秒数仍无world_y持续爬升确认：无论屏幕高度停在哪都判本次抓空并松Up（防斜坡落点/悬停卡死）
    rope_top_min_elapsed_sec: float = 0.80
    rope_top_no_improve_sec: float = 0.35       # 屏幕脚底多久未刷新上行高点才算顶部候选；还必须同时有下方世界坐标到达证据
    rope_top_min_rise_px: float = 6.0
    rope_top_progress_eps_px: float = 0.25
    rope_top_world_tol_mm: float = 1.0          # 新鲜 world 最高进展距地图绳 top_y 的容差（世界坐标有量化/细小像素误差，不要求恰好相等）
    climb_down_leave_px: float = 2.5
    climb_dismount_min_move_mm: float = 0.30   # 爬到顶后朝目标平台方向实际横移至少这么多世界mm才算已离开绳列（暂定，可调）
    climb_dismount_confirm_samples: int = 2    # 新鲜小地图位置连续多少帧确认“横移离开绳列且落在目标平台”即可松方向键收尾
    climb_down_slide_min_sec: float = 0.15
    climb_down_slide_max_sec: float = 0.55
    climb_down_target_tol_mm: float = 0.85
    climb_down_grab_timeout_sec: float = 0.60
    patrol_edge_margin_mm: float = 4.0            # 兼容旧配置/route_preview 箭头；执行器巡逻不再按平台两端往返
    patrol_viewport_margin_px: float = 320.0      # 兼容旧配置；执行器不再用屏幕锚点视口边缘翻向
    patrol_coverage_ttl_sec: float = 8.0           # “见到”有效期(秒)：某段最后进入视口后多久算过期需重扫；暂定可调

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
            "explore_unvisited_bonus_px", "explore_revisit_max_reward_px", "explore_revisit_cooldown_sec",
            "explore_route_cost_factor", "monster_group_bonus_cap_px", "jump_cost_px", "drop_cost_px",
            "climb_up_cost_px", "climb_down_cost_px", "failed_transition_cooldown_sec", "hold_max_sec",
            "jump_reverse_pause_sec", "land_stable_tol_px", "land_stable_sec", "land_min_air_sec", "air_unconfirmed_timeout_sec",
            "landing_unknown_timeout_sec", "ground_macro_stall_timeout_sec", "ground_macro_stall_min_progress_mm", "drop_point_tol_mm", "drop_rope_clearance_mm", "drop_release_pause_sec", "drop_total_sec", "drop_pre_sec",
            "rope_stuck_sec", "rope_stuck_min_move_px", "rope_release_pause_sec", "rope_align_tol_mm",
            "rope_inplace_align_tol_mm", "rope_inplace_accept_tol_mm",
            "rope_sweep_offset_min_mm", "rope_sweep_offset_max_mm", "rope_sweep_dir_hold_min_sec",
            "rope_sweep_dir_hold_max_sec", "rope_sweep_landing_clearance_mm",
            "rope_sweep_gap_tol_mm", "rope_align_pulse_min_sec", "rope_align_pulse_max_sec", "rope_align_pulse_gap_sec", "rope_align_attempt_timeout_sec",
            "rope_calib_max_spread_mm", "rope_calib_max_abs_mm",
            "land_descent_confirm_mm", "land_apex_plateau_sec", "land_source_confirm_min_sec",
            "rope_align_hard_tol_mm", "rope_align_accept_tol_mm", "rope_align_position_timeout_sec", "rope_coast_lead_sec", "rope_velocity_window_sec",
            "rope_velocity_min_span_sec", "rope_stop_window_sec", "rope_stop_disp_px", "rope_settle_timeout_sec",
            "rope_cooldown_min_sec", "rope_cooldown_max_sec", "rope_grab_leave_px",
            "rope_grab_fallback_tol_px", "rope_grab_near_tol_px", "rope_grab_still_fail_sec", "rope_grab_unconfirmed_timeout_sec", "jump_retry_pause_sec",
            "rope_top_min_elapsed_sec", "rope_top_no_improve_sec", "rope_top_min_rise_px",
            "rope_hang_x_tol_mm", "rope_hang_y_stable_mm", "rope_hang_confirm_sec", "rope_recover_land_y_tol_mm",
            "rope_recover_no_progress_sec", "rope_recover_timeout_sec", "rope_recover_retry_pause_sec",
            "rope_top_progress_eps_px", "rope_top_world_tol_mm", "climb_down_leave_px", "climb_dismount_min_move_mm", "climb_down_slide_min_sec",
            "climb_down_slide_max_sec", "climb_down_target_tol_mm", "climb_down_grab_timeout_sec",
            "patrol_edge_margin_mm", "patrol_viewport_margin_px", "patrol_coverage_ttl_sec", "feet_offset_y_px",
        )
        for name in nonneg:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"NavigatorConfig.{name} 必须是非负有限数，实际 {value!r}")
        for name in ("px_per_mm_x", "px_per_mm_y", "hold_max_sec", "drop_total_sec", "decision_period_sec", "patrol_coverage_ttl_sec"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"NavigatorConfig.{name} 必须 >0")
        if float(self.attack_unknown_max_abs_dx_px) > float(self.attack_max_abs_dx_px) + 1e-9:
            raise ValueError("attack_unknown_max_abs_dx_px 不得大于 attack_max_abs_dx_px")
        explore_full = float(self.exploration_reward_px) + float(self.explore_unvisited_bonus_px)
        if float(self.explore_revisit_max_reward_px) > explore_full + 1e-9:
            raise ValueError("explore_revisit_max_reward_px 不得大于未访问满额 exploration_reward_px+explore_unvisited_bonus_px")
        if float(self.explore_stale_full_sec) <= float(self.explore_revisit_cooldown_sec):
            raise ValueError("explore_stale_full_sec 必须大于 explore_revisit_cooldown_sec")
        if not math.isfinite(float(self.explore_visit_min_dwell_sec)) or float(self.explore_visit_min_dwell_sec) <= 0.0:
            raise ValueError("explore_visit_min_dwell_sec 必须 >0")
        if not math.isfinite(float(self.explore_stale_full_sec)):
            raise ValueError("explore_stale_full_sec 必须是有限数")
        if not (0.0 < float(self.explore_route_cost_factor) <= 1.0):
            raise ValueError("explore_route_cost_factor 必须在 (0,1]")
        weights = self.monster_group_weights
        if isinstance(weights, (str, bytes)):
            raise ValueError("monster_group_weights 必须是非负递减权重序列")
        parsed_weights = []
        for value in weights:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not (0.0 <= float(value) <= 1.0):
                raise ValueError("monster_group_weights 每项必须是 0..1 有限数")
            parsed_weights.append(float(value))
        if any(b > a + 1e-12 for a, b in zip(parsed_weights, parsed_weights[1:])):
            raise ValueError("monster_group_weights 必须非递增（额外怪越靠后权重不得更大）")
        if float(self.jump_band_max_px) < float(self.jump_band_min_px):
            raise ValueError("jump_band_max_px 必须 >= jump_band_min_px")
        if not (0.0 <= float(self.attack_intent_min_mean) <= 1.0):
            raise ValueError("attack_intent_min_mean 必须在 0..1")
        if not isinstance(self.cross_platform_attack_enabled, bool):
            raise ValueError("cross_platform_attack_enabled 必须是 bool")
        for name in ("rope_grab_retries", "jump_retries"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < 0:
                raise ValueError(f"{name} 必须 >=0 的整数")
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
        gaps = self.rope_sweep_gap_candidates_mm
        if isinstance(gaps, (str, bytes)) or not tuple(gaps):
            raise ValueError("rope_sweep_gap_candidates_mm 必须是非空候选序列")
        parsed_gaps = []
        for value in gaps:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError("rope_sweep_gap_candidates_mm 每项必须是 >0 有限数")
            parsed_gaps.append(float(value))
        if len(set(parsed_gaps)) != len(parsed_gaps):
            raise ValueError("rope_sweep_gap_candidates_mm 不得重复")
        if float(self.rope_sweep_gap_tol_mm) <= 0.0:
            raise ValueError("rope_sweep_gap_tol_mm 必须 >0")
        if float(self.rope_align_pulse_min_sec) <= 0.0 or float(self.rope_align_pulse_max_sec) < float(self.rope_align_pulse_min_sec):
            raise ValueError("rope_align_pulse 范围无效")
        if float(self.rope_align_attempt_timeout_sec) <= 0.0:
            raise ValueError("rope_align_attempt_timeout_sec 必须 >0")
        if not (0.0 <= float(self.rope_launch_explore_epsilon) <= 1.0):
            raise ValueError("rope_launch_explore_epsilon 必须在 0..1")
        if not (0.0 <= float(self.jump_arm_explore_epsilon) <= 1.0):
            raise ValueError("jump_arm_explore_epsilon 必须在 0..1")
        for name in ("target_memory_ttl_sec", "target_memory_max_center_dist_px"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} 必须是 >0 的有限数，实际 {value!r}")
        for name in ("target_memory_min_iou", "target_memory_velocity_alpha"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} 必须在 0..1，实际 {value!r}")
        if float(self.target_memory_velocity_alpha) <= 0.0:
            raise ValueError("target_memory_velocity_alpha 必须 >0")
        if not (0.0 < float(self.target_memory_diag_confirm_conf) <= 1.0):
            raise ValueError("target_memory_diag_confirm_conf 必须在 (0,1]")
        for name, minimum in (("rope_align_max_pulses", 1), ("rope_mirror_after_failures", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < minimum:
                raise ValueError(f"{name} 必须是 >={minimum} 的整数")
        for name in ("rope_align_max_corrections", "rope_catch_confirm_world_samples", "rope_calib_min_samples", "climb_dismount_confirm_samples", "land_world_confirm_samples", "rope_recover_confirm_samples"):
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
        if float(self.rope_hang_confirm_sec) <= 0.0:
            raise ValueError("rope_hang_confirm_sec 必须 >0")
        if float(self.rope_recover_timeout_sec) <= 0.0 or float(self.rope_recover_no_progress_sec) <= 0.0:
            raise ValueError("rope_recover 超时/无进展阈值必须 >0")
        if float(self.rope_hang_x_tol_mm) <= 0.0 or float(self.rope_hang_y_stable_mm) <= 0.0 or float(self.rope_recover_land_y_tol_mm) <= 0.0:
            raise ValueError("rope_hang/recover 识别容差必须 >0")
        if float(self.climb_down_slide_max_sec) < float(self.climb_down_slide_min_sec):
            raise ValueError("climb_down_slide 范围无效")
