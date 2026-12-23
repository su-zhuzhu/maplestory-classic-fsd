# -*- coding: utf-8 -*-
"""navigator.CLIMB_UP 四个必测离线场景 + 下绳中途脱离。

四个场景全部从公开的 PATROL 观测入口驱动（放一只在另一层视野圈内、已确认的怪 -> PATROL 选绳 -> TRANSITION(CLIMB_UP)），
用 SimRuntime 按 KeyTimeline 还原真实按键，用假物理体反馈脚底 y / 水平位置，验证：
  * 未对齐：绝不发 Up+Jump，挂 10~15s 绳冷却并回 PATROL；
  * 被挡卡住：连续 0.3s 水平位移 <2px 直接退出，不硬顶；
  * 抓空回落：最多按偏差方向干净补试 1 次，两次失败后冷却退出；
  * 到顶 y 不再变化：立即松 Up，并无缝切到目标平台方向，随后回到 PATROL；
并检查有界步数内结束、无 forced 盲跳、无残留按键。
"""

from __future__ import annotations

import math
import random
import unittest

from sim_harness import (
    DIR_LEFT,
    DIR_RIGHT,
    FakeLearner,
    Navigator,
    Observation,
    Platform,
    Rope,
    RopeBox,
    Sim,
    WorldPos,
    make_track,
    rope_box,
    MapData,
    NavigatorConfig,
    synthetic_config,
)

# 假世界：相机固定 offset；世界脚底 y = 屏幕脚底 y + 44。名字牌锚点 y = 脚底屏幕 y - 22（与 config 同口径）。
CAM_OFFSET_X = 533.0
WORLD_SCREEN_DY = 44.0
FEET_OFFSET = 22.0


class ClimbBody:
    """地图：p_low[0,600] y=500；p_high[250,650] y=300；绳 r1 x=300 top_y=300 bottom_y=500。

    初始玩家在 p_low 的 x=150、屏幕脚底456；p_high 上有一只已确认 observed 怪（世界中心x=250，脚底y=300）。
    """

    def __init__(self, mode: str, *, start_wx: float = 150.0, start_feet: float = 456.0, speed: float = 130.0) -> None:
        self.mode = mode                      # blocked / miss / top
        self.wx = float(start_wx)
        self.feet = float(start_feet)         # 屏幕坐标里的脚底 y
        self.start_feet = float(start_feet)
        self.speed = float(speed)
        self.rope_world_x = 300.0
        self.start_world_y = self.feet + WORLD_SCREEN_DY
        self.target_y = 300.0
        self.top_feet = self.start_feet - (self.start_world_y - self.target_y)
        self.climbed = False
        # 世界脚底300 / 世界中心x250 的怪 -> 屏幕 cx=783, 底边256, 中心226
        self.monster = make_track(7, 783.0, 226.0, 60.0, 60.0, now=0.0, age=5.0)

    @property
    def ax(self) -> float:
        return self.wx + CAM_OFFSET_X

    @property
    def ay(self) -> float:
        return self.feet - FEET_OFFSET

    def update(self, dt: float, rt, t: float) -> None:
        active = rt.active
        held = rt.held
        kind = active.cmd.kind if active is not None else None
        # ---- 垂直：起抓后的脚本化物理 ----
        if kind == "CLIMB_UP" and "up" in held:
            elapsed = max(0.0, t - active.start)
            if self.mode == "miss":
                # 起跳能离地约30px，但没抓上，0.55s后落回起跳点基线；之后一直停在那里。
                if elapsed < 0.55:
                    self.feet = self.start_feet - 30.0 * math.sin(math.pi * elapsed / 0.55)
                else:
                    self.feet = self.start_feet
            elif self.mode == "top":
                self.feet = max(self.top_feet, self.start_feet - 200.0 * elapsed)
                if self.feet <= self.top_feet + 1e-9:
                    self.climbed = True
        elif kind == "CLIMB_DISMOUNT":
            # 已到顶：脚底停在目标平台高度（256），只是按方向键横移上平台
            self.feet = self.top_feet
        else:
            if not (self.mode == "top" and self.climbed):
                self.feet = self.start_feet
        # ---- 水平：只有左右方向键在按且不在抓绳状态才移动 ----
        dir_key = None
        if DIR_RIGHT in held:       # 占位，实际键名见下（humanlike 默认 'right'/'left'）
            dir_key = DIR_RIGHT
        if "right" in held and "up" not in held:
            dir_key = DIR_RIGHT
        elif "left" in held and "up" not in held:
            dir_key = DIR_LEFT
        else:
            dir_key = None
        if dir_key is not None and self.mode != "blocked":
            vx = self.speed if dir_key == DIR_RIGHT else -self.speed
            self.wx += vx * dt
            if self.wx < 0.0:
                self.wx = 0.0
            if self.wx > 600.0:
                self.wx = 600.0

    def observe(self, t: float, active_token: int | None) -> Observation:
        world = WorldPos(self.wx, self.feet + WORLD_SCREEN_DY, "test_world")
        anchor = (self.ax, self.ay)
        rope_screen_cx = self.ax + (self.rope_world_x - self.wx)
        ropes = (rope_box(rope_screen_cx, 30.0, top=100.0, bottom=500.0),)
        return Observation(t, anchor, world, (self.monster,), ropes, active_token, 1366.0)


def _map() -> MapData:
    return MapData(
        platforms=(Platform("p_low", 0.0, 600.0, 500.0), Platform("p_high", 250.0, 650.0, 300.0)),
        ropes=(Rope("r1", 300.0, 300.0, 500.0),),
    )


def _make(mode: str, *, lead_sec: float, seed: int = 3, retries: int = 1):
    cfg = synthetic_config(rope_coast_lead_sec=lead_sec, rope_grab_retries=retries)
    nav = Navigator(_map(), config=cfg, rng=random.Random(seed), hcfg=None)
    body = ClimbBody(mode)
    sim = Sim(nav, body)
    return nav, body, sim


class ClimbUpClosedLoopTests(unittest.TestCase):
    MAX_TICKS = 1200   # 20s @60Hz：任何场景都必须远早于此退出/完成

    def _run_until(self, sim: Sim, predicate, max_ticks: int | None = None):
        limit = self.MAX_TICKS if max_ticks is None else int(max_ticks)
        for _ in range(limit):
            step = sim.tick()
            if predicate(step):
                return step
        self.fail("场景在限定步数内没有闭环结束（疑似死循环）：\n" + "\n".join(sim.log[-30:]))

    # ------------------------------------------------------------------ 场景1：未对齐
    def test_misaligned_stop_never_jumps_and_cools_rope(self):
        # 提供器按 vx*lead 预估惯性，但物理体松键立即停：会提前松键、停在离绳约20px外 -> 明显未对齐(>tol*1.2=12.6px)
        nav, body, sim = _make("misaligned", lead_sec=0.10)
        step = self._run_until(sim, lambda s: s.state == "PATROL" and s.phase == "ENTER")
        kinds = [c.kind for _t, c in sim.rt.commands]
        keys_down = [e.key for e in sim.rt.events if e.down]
        self.assertEqual(kinds, ["CLIMB_ALIGN"])                  # 只跑了方向对齐，没有抓绳命令
        self.assertNotIn("up", [e.key for e in sim.rt.events])    # 从未按 Up
        self.assertNotIn("space", [e.key for e in sim.rt.events]) # 从未按 Jump
        self.assertTrue(all(k == "right" for k in keys_down))
        # tol = max(8, 30*0.35)=10.5px；确实停在 tol*1.2=12.6px 之外
        self.assertGreater(abs(body.wx - 300.0), 10.5 * 1.2)
        self.assertEqual(sim.rt.held, set())                     # 零残留
        self.assertTrue(any("未对齐严禁 Up+Jump" in line for line in sim.log), "\n".join(sim.log))
        cd = nav.cooldown_until(rope_id="r1")
        self.assertIsNotNone(cd)
        cd_len = cd - sim.rt.t
        self.assertGreaterEqual(cd_len, 10.0 - 1e-6)
        self.assertLessEqual(cd_len, 15.0 + 1e-6)
        self.assertTrue(any("COOLDOWN rope=r1" in line for line in sim.log))
        # 结束后即使继续多帧也不应马上重抓（绳冷却生效；最多进入 PATROL 扫描/待机，不会再发 CLIMB_GRAB）
        sim.run(60)
        self.assertNotIn("CLIMB_UP", [c.kind for _t, c in sim.rt.commands])

    def test_stop_inside_hard_band_aligns_and_climbs_without_cooling_rope(self):
        # 仅略超软 tol(8px)、但在硬带 tol*1.2(9.6px) 内：应允许抓绳，不再因几像素滑行误差误判并冷却整根绳。
        class NearHardBandBody(ClimbBody):
            def observe(self, t, active_token):
                world = WorldPos(self.wx, self.feet + WORLD_SCREEN_DY, "test_world")
                anchor = (self.ax, self.ay)
                rope_screen_cx = self.ax + (self.rope_world_x - self.wx)
                ropes = (rope_box(rope_screen_cx, 20.0, top=100.0, bottom=500.0),)
                return Observation(t, anchor, world, (self.monster,), ropes, active_token, 1366.0)

        nav = Navigator(_map(), config=synthetic_config(rope_grab_retries=1), rng=random.Random(12), hcfg=None)
        body = NearHardBandBody("top", start_wx=291.4)       # 绳心300 - 锚点291.4 = +8.6px；绳宽20 -> soft=8.0 hard=9.6
        sim = Sim(nav, body)
        step = self._run_until(sim, lambda s: any("ROPE_ALIGNED" in e for e in s.events))
        aligned = [e for e in step.events if "ROPE_ALIGNED" in e][0]
        self.assertIn("gap=+8.6px<=hard±9.6px (soft±8.0px, hard)", aligned)
        self.assertIsNone(nav.cooldown_until(rope_id="r1"), "硬带内对准成功，不得冷却绳")
        self.assertFalse(any("CLIMB_ALIGN_FAILED" in line for line in sim.log), "\n".join(sim.log))
        # 随后正常短停并抓绳到顶，全程只走这根静态图里的 r1。
        self._run_until(sim, lambda s: s.state == "PATROL" and s.phase == "ENTER" and nav.current_platform.id == "p_high")
        self.assertTrue(any(c.kind == "CLIMB_UP" for _t, c in sim.rt.commands))
        self.assertEqual(sim.rt.held, set())
        sim.rt.shutdown()

    # ------------------------------------------------------------------ 场景2：被挡卡住
    def test_blocked_alignment_exits_after_03s_without_jump(self):
        nav, body, sim = _make("blocked", lead_sec=0.10)
        step = self._run_until(sim, lambda s: s.state == "PATROL" and s.phase == "ENTER" and any("blocked" in e for e in s.events))
        self.assertAlmostEqual(sim.rt.t, 0.30 + 0.02, delta=0.06)   # 0.3s 连续位移<2px 即退出，不是 8s 定时
        kinds = [c.kind for _t, c in sim.rt.commands]
        self.assertEqual(kinds, ["CLIMB_ALIGN"])
        self.assertNotIn("up", [e.key for e in sim.rt.events])
        self.assertNotIn("space", [e.key for e in sim.rt.events])
        self.assertEqual(sim.rt.held, set())
        self.assertEqual(body.wx, 150.0)
        self.assertTrue(any("blocked" in line and "不硬顶" in line for line in sim.log), "\n".join(sim.log))
        cd = nav.cooldown_until(rope_id="r1")
        self.assertTrue(10.0 - 1e-6 <= cd - sim.rt.t <= 15.0 + 1e-6)

    # ------------------------------------------------------------------ 场景3：抓空回落
    def test_missed_grab_falls_back_retries_once_then_cooldown(self):
        nav, body, sim = _make("miss", lead_sec=0.0, seed=11)
        self._run_until(sim, lambda s: s.state == "PATROL" and s.phase == "ENTER" and any("grab_failed" in e or "COOLDOWN rope=r1" in e for e in s.events))
        grabs = [(t, c) for t, c in sim.rt.commands if c.kind == "CLIMB_UP"]
        self.assertEqual(len(grabs), 2, "两次抓空：首发 + 干净补试 1 次，绝不无限重试")
        # 每次抓绳命令确实先按 Up 并点 Jump，且 Up 一直按住直到 Navigator 要求松开
        for tok in {c.token for _t, c in grabs}:
            evs = [e for e in sim.rt.events if e.token == tok]
            downs = [e for e in evs if e.down]
            self.assertEqual({e.key for e in downs}, {"up", "space"})   # Up + Jump 同时按下
            self.assertEqual(downs[0].t, downs[1].t)
            ups = [e for e in evs if e.key == "up"]
            self.assertEqual(ups[-1].down, False)
            self.assertEqual(ups[-1].why, "nav_release")   # 是闭环释放，不是等时间线自然走完
            self.assertGreater(ups[-1].t, downs[0].t)
        misses = [line for line in sim.log if "CLIMB_GRAB_MISS" in line]
        self.assertEqual(len(misses), 2, "\n".join(sim.log))
        self.assertTrue(all("fell_back_to_takeoff" in line for line in misses))
        self.assertTrue(any("CLIMB_RETRY" in line and "attempt=2" in line for line in sim.log), "\n".join(sim.log))
        self.assertEqual(sim.rt.held, set())
        cd = nav.cooldown_until(rope_id="r1")
        self.assertTrue(10.0 - 1e-6 <= cd - sim.rt.t <= 15.0 + 1e-6)
        kinds = [c.kind for _t, c in sim.rt.commands]
        self.assertEqual(kinds.count("CLIMB_ALIGN"), 1)   # 补试仍在已对齐位置，直接短停后重抓
        self.assertNotIn("CLIMB_DOWN", kinds)
        # 第二轮松 Up 后没有再自动抓第三次
        sim.run(30)
        self.assertEqual(sum(1 for _t, c in sim.rt.commands if c.kind == "CLIMB_UP"), 2)
        self.assertTrue(any("FREE" not in line for line in sim.log))  # 仅保证日志可读

    # ------------------------------------------------------------------ 场景4：到顶 y 不再变小
    def test_top_reached_releases_up_and_switches_to_target_direction(self):
        nav, body, sim = _make("top", lead_sec=0.0, seed=5)
        # 先跑到顶：CLIMB_DISMOUNT 被发出即到顶瞬间
        step = self._run_until(sim, lambda s: any("CLIMB_UP_TOP" in e for e in s.events))
        top_t = sim.rt.t
        self.assertEqual(step.phase, "CLIMB_DISMOUNT")
        self.assertTrue(step.release)
        self.assertIsNotNone(step.command)
        self.assertEqual(step.command.kind, "CLIMB_DISMOUNT")
        self.assertIn("right", step.command.keys)
        self.assertNotIn("up", step.command.keys)
        grabs = [(t, c) for t, c in sim.rt.commands if c.kind == "CLIMB_UP"]
        self.assertEqual(len(grabs), 1)
        grab_t = grabs[0][0]
        held_for = top_t - grab_t
        self.assertGreaterEqual(held_for, 0.80 + 0.35 - 1e-6)   # 持续上升>=0.8s 且 y 连续0.35s不再变小
        self.assertLess(held_for, 1.60)
        self.assertTrue(body.climbed)
        # 记录到顶瞬间：Up key-up 与方向 key-down 无缝衔接（同一仿真时刻，先松 Up 再按方向）
        top_events = [e for e in sim.rt.events if abs(e.t - top_t) < 1e-9 and (e.key in ("up", "right", "space"))]
        ups = [e for e in top_events if e.key == "up" and not e.down]
        right_downs = [e for e in top_events if e.key == "right" and e.down]
        self.assertTrue(ups and ups[0].why == "nav_release", [(e.key, e.down, e.why) for e in top_events])
        self.assertTrue(right_downs, [(e.key, e.down, e.why) for e in top_events])
        self.assertEqual(ups[-1].t, right_downs[0].t)
        # 之后脚底 y 恒定在目标高度 -> 收口回 PATROL，且没有残留
        self._run_until(sim, lambda s: s.state == "PATROL" and s.phase == "ENTER" and not s.command)
        self.assertEqual(sim.rt.held, set())
        self.assertAlmostEqual(body.feet, body.top_feet)
        self.assertEqual(nav.current_platform.id, "p_high")
        self.assertIsNone(nav.cooldown_until(rope_id="r1"))
        kinds = [c.kind for _t, c in sim.rt.commands]
        self.assertEqual(kinds.count("CLIMB_UP"), 1)
        self.assertEqual(kinds.count("CLIMB_DISMOUNT"), 1)
        self.assertIn("STATE TRANSITION[CLIMB_UP] -> PATROL reason=climbed_to_top on=p_high", "\n".join(sim.log))

    # ------------------------------------------------------------------ 起跳后在起点附近不动 >=0.4s 也算没抓上
    def test_grab_that_stays_near_takeoff_for_04s_fails_even_without_rising(self):
        class FrozenGrabBody(ClimbBody):
            def update(self, dt, rt, t):
                self.wx = 300.0  # 已对齐站定
                self.feet = self.start_feet  # Up+Jump 后脚底 y 完全不动
        cfg = synthetic_config(rope_grab_retries=1)
        nav = Navigator(_map(), config=cfg, rng=random.Random(1))
        body = FrozenGrabBody("top", start_wx=300.0)
        sim = Sim(nav, body)
        step = None
        for _ in range(120):
            step = sim.tick()
            if any("CLIMB_GRAB_MISS" in e for e in step.events):
                break
        self.assertIsNotNone(step)
        miss_lines = [line for line in sim.log if "CLIMB_GRAB_MISS" in line]
        self.assertTrue(miss_lines and "stayed_near_takeoff" in miss_lines[0], "\n".join(sim.log))
        self.assertIn("elapsed=0.40s", miss_lines[0])
        self.assertEqual(sim.rt.held, set())   # 首败已立即松 Up 进入干净补试等待

    # ------------------------------------------------------------------ 刚离开的平台进入 5~10s 冷却：战斗资格不再被巡逻冷却压制，看到上面/下面有怪立即去追
    def test_just_left_platform_cooling_does_not_block_combat_target(self):
        nav, body, sim = _make("top", lead_sec=0.0, seed=5)
        self._run_until(sim, lambda s: s.state == "PATROL" and s.phase == "ENTER" and not s.command)
        self.assertEqual(nav.current_platform.id, "p_high")
        finish_t = sim.rt.t
        cd_until = nav.cooldown_until(platform_id="p_low")
        self.assertIsNotNone(cd_until)
        self.assertTrue(5.0 - 1e-6 <= cd_until - finish_t <= 10.0 + 1e-6)
        # 刚到 p_high，旧平台 p_low 立刻刷出一只已确认 observed 怪（世界中心x=300、脚底y=500 -> 屏幕 cx=783,cy=426）
        body.monster = make_track(8, 783.0, 426.0, 60.0, 60.0, now=finish_t, age=5.0)
        step = None
        for _ in range(20):
            step = sim.tick()
            if step.state == "TRANSITION":
                break
        self.assertIsNotNone(step)
        self.assertEqual(step.state, "TRANSITION")
        self.assertEqual(step.transition_kind, "DROP_DOWN")
        self.assertEqual(step.target_platform_id, "p_low")
        self.assertEqual(nav.target_id, 8)
        self.assertLess(sim.rt.t, cd_until - 1e-6, "目标平台仍在巡逻冷却也必须立即作为战斗目标追击")
        self.assertLessEqual(sim.rt.t - finish_t, 4.0 / 60.0 + 1e-6, "看到已确认可达怪下一拍就去，不先待机")
        self.assertTrue(any("TARGET #8 route=drop" in line for line in sim.log), "\n".join(sim.log[-16:]))
        self.assertTrue(any("target #8 route=drop" in line for line in sim.log), "\n".join(sim.log[-16:]))
        self.assertFalse(any("IDLE_KEEP" in line or "IDLE_WAKE" in line for line in sim.log), "\n".join(sim.log[-16:]))
        sim.rt.shutdown()
        self.assertEqual(sim.rt.held, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
