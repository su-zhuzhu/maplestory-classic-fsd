# -*- coding: utf-8 -*-
"""verify_keyboard_executor.py —— 真实键盘执行器的实机冒烟验证（只发一次最短的技能键 D 点按）

用途：确认管理员进程下 SendInput 扫描码能真正送达前台游戏、按下/松开时序正确、结束后无残留按键。
测试动作非常保守：只调用 MotionComposer.plan_attack_burst(count=1, attack_key='d') → 真实按一次技能 D 约 60ms(±15%抖动) 后松开。
不按方向键、不跳、不移动。请在游戏内站在安全位置；角色应当只施放一次 D 技能（不会发送普通攻击 A）。

启动方式（普通权限直接运行即可，会自动像 scripts/main.py 一样请求 UAC 提权）：
    .venv\\Scripts\\python.exe scripts\\verify_keyboard_executor.py
  * 普通权限父进程弹“用户账户控制”→点“是”，会在新的管理员控制台自动重启本脚本；本窗口可关闭。
  * 点“否/取消”则不会启动子进程、不会发送任何按键。
  * 已经是管理员（例如管理员 PowerShell 直接运行同一命令）则跳过提权直接进入验证。

提权后的子进程会先在 30 秒内等待标题严格等于 config.WINDOW_TITLE_KEYWORD 的游戏窗口成为前台；检测到后立即播放。
全程只打印到终端，不写文件。按 F12 可急停；Ctrl+C 或任何异常都会尝试松开已按键；子进程结束时等回车再关窗。
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

# 允许从任意工作目录运行：根目录提供 config.py，scripts/ 提供新栈模块
SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (SCRIPTS_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from elevation import relaunch_elevated  # noqa: E402  （与 main.py 共用 ShellExecuteW runas 提权重启）
import keyboard_executor as ke  # noqa: E402  （scripts/win32_input.py 提供真实 Win32 键盘后端）
from humanlike_control import HumanlikeConfig, MotionComposer  # noqa: E402

cfg = ke.cfg   # keyboard_executor 已导入 config（只读取窗口标题）


WAIT_FOR_GAME_SEC = 30.0


def _pause_if_console() -> None:
    """在交互控制台里等回车，方便复制日志；管道/重定向输入时不阻塞。"""
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n[verify] 按回车键退出...")
    except (EOFError, KeyboardInterrupt):
        pass


def _wait_for_game_foreground(timeout_sec: float = WAIT_FOR_GAME_SEC) -> tuple[bool, str, int]:
    target = str(cfg.WINDOW_TITLE_KEYWORD)
    deadline = time.perf_counter() + float(timeout_sec)
    last_note = 0.0
    title = ke.foreground_title()
    print(f"[verify] 等待游戏进入前台（最多 {timeout_sec:g}s）：需要窗口标题严格等于 {target!r}，并绑定该游戏HWND（同标题其它窗口不算）", flush=True)
    print(f"[verify] 当前前台：{title!r}；请现在切到游戏窗口（不要最小化）...", flush=True)
    while time.perf_counter() < deadline:
        title = ke.foreground_title()
        candidates = ke.find_visible_windows_exact_title(target)
        for hwnd in candidates:
            if ke.game_is_foreground(target, hwnd):
                return True, title, hwnd
        now = time.perf_counter()
        if now - last_note >= 3.0:
            print(f"[verify] 仍在等待... 当前前台：{title!r} 候选HWND={candidates} | 剩余约 {max(0, deadline - now):.1f}s", flush=True)
            last_note = now
        time.sleep(0.05)
    return False, ke.foreground_title(), 0


def run_verification(*, wait_timeout_sec: float = WAIT_FOR_GAME_SEC) -> int:
    print("=" * 86, flush=True)
    print("[verify] 真实键盘执行器实机冒烟验证（仅一次 D 技能点按，不移动/不跳/不写文件；不发送A）", flush=True)
    print(f"[verify] 管理员权限 IsUserAnAdmin = {ke.is_process_elevated()}", flush=True)
    print(f"[verify] 目标窗口标题（必须严格等于）= {cfg.WINDOW_TITLE_KEYWORD!r}", flush=True)

    if not ke.is_process_elevated():
        print("[verify] 拒绝发送：当前进程不是管理员。游戏是提权进程，非管理员 SendInput 会被 UIPI 拦截。", flush=True)
        print("[verify] 请用管理员 PowerShell 在项目根目录运行：", flush=True)
        print(r"         .venv\Scripts\python.exe scripts\verify_keyboard_executor.py", flush=True)
        print("[verify] 或普通 PowerShell 一条命令弹 UAC：", flush=True)
        print(r'         Start-Process -FilePath ".venv\Scripts\python.exe" -ArgumentList "scripts\verify_keyboard_executor.py" -WorkingDirectory "$PWD" -Verb RunAs', flush=True)
        print("[verify] 已发送真实按键数：0", flush=True)
        return 2

    ok, title, game_hwnd = _wait_for_game_foreground(wait_timeout_sec)
    if not ok:
        print(f"[verify] 超时：未检测到已绑定的游戏窗口位于前台，未发送任何按键。最后前台：{title!r}", flush=True)
        return 3

    print(f"[verify] 检测到已绑定的游戏窗口在前台：{title!r} hwnd={game_hwnd}；准备播放单次 D 技能点按计划", flush=True)
    composer = MotionComposer(HumanlikeConfig())
    # start 任意基准；执行器会把最早事件对齐到播放起点立即开始。默认抖动±15%让这次点按也带自然波动。
    plan = composer.plan_attack_burst(
        0.0, count=1, direction=None,
        pulse_sec=composer.cfg.skill_d_pulse_sec,
        attack_key=composer.cfg.key_skill_d,
    )
    expected, origin, duration = ke.timeline_to_events(plan)
    print(f"[verify] 计划：共 {len(expected)} 个真实按键事件，预计总时长 {duration * 1000:.1f} ms", flush=True)
    for ev in expected:
        print(f"[verify]   PLAN  t+{ev.offset * 1000:7.1f} ms  key={ev.key:<5} {'DOWN' if ev.down else 'UP  '} tag={ev.tag}", flush=True)

    def on_event(e: ke.ExecutedKeyEvent) -> None:
        print(
            f"[verify]   SENT  t+{e.actual_offset_sec * 1000:7.1f} ms (sched {e.scheduled_offset_sec * 1000:7.1f} ms, "
            f"lag {e.lag_ms:+.3f} ms)  key={e.key:<5} {'DOWN' if e.down else 'UP  '} tag={e.tag}",
            flush=True,
        )

    executor = None
    try:
        executor = ke.KeyboardTimelineExecutor(on_event=on_event, target_hwnd=game_hwnd)   # 真实后端 + 管理员/精确HWND前台/F12保护
        print(f"[verify] 后端={type(executor.backend).__name__} | require_admin={executor.require_admin} | require_foreground={executor.require_foreground} | target_hwnd={executor.target_hwnd}", flush=True)
        report = executor.play(plan)
        print(f"[verify] 播放完成：completed={report.completed} | 真实事件 {len(report.events)} 个 | 按住中={executor.held_keys}", flush=True)
        lags = [e.lag_ms for e in report.events]
        if lags:
            print(f"[verify] 调度误差：最小 {min(lags):+.3f} ms | 最大 {max(lags):+.3f} ms（实际时刻取 SendInput 调用前 perf_counter）", flush=True)
        print("[verify] 预期结果：游戏角色只施放一次 D 技能；终端无异常、按住中为空 = 执行器侧通过。", flush=True)
        print("[verify] 请把以上全部输出复制给我，并告诉我：角色是否真的攻击了一次、有没有卡键/异常。", flush=True)
        return 0
    except ke.KeyboardExecutionError as exc:
        print(f"[verify] 执行中止：{type(exc).__name__}: {exc}", flush=True)
        print(f"[verify] 中止前已发送事件数：{len(exc.events)}", flush=True)
        for e in exc.events:
            print(f"[verify]   SENT-BEFORE-ABORT t+{e.actual_offset_sec * 1000:7.1f} ms key={e.key:<5} {'DOWN' if e.down else 'UP'}", flush=True)
        if executor is not None:
            print(f"[verify] 中止后残留按住键：{executor.held_keys}（应为空）；释放失败详情：{list(executor.last_release_errors)}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\n[verify] 收到 Ctrl+C，已停止并尝试释放已按键。", flush=True)
        if executor is not None:
            print(f"[verify] 残留按住键：{executor.held_keys}（应为空）；释放失败详情：{list(executor.last_release_errors)}", flush=True)
        return 130
    finally:
        if executor is not None:
            try:
                executor.close()
            except Exception as exc:
                print(f"[verify] 关闭执行器异常：{type(exc).__name__}: {exc}", flush=True)


def main() -> int:
    pause_on_exit = "--pause-on-exit" in sys.argv[1:]
    if not ke.is_process_elevated():
        # 与 main.py 一样：非管理员自动请求 UAC 并提权重启；取消则安全退出、不发任何键
        print("=" * 86, flush=True)
        print("[verify] 当前进程不是管理员（IsUserAnAdmin=False）。", flush=True)
        print("[verify] 游戏是提权进程，需要管理员权限才能真实发送键盘输入。", flush=True)
        print("[verify] 即将像 main.py 一样请求 UAC 提权，并在新的管理员窗口重新启动本脚本。", flush=True)
        print("[verify] 若弹出“用户账户控制”请点“是”；点“否/取消”则不会启动，也不会发送任何按键。", flush=True)
        ok, err = relaunch_elevated(__file__, sys.argv[1:])
        if not ok:
            print(f"[verify] 提权启动失败：{err}。未发送任何按键。", flush=True)
            rc = 2
        else:
            print("[verify] 已请求管理员权限并在新的管理员窗口启动；本窗口可关闭。", flush=True)
            print("[verify] 请到新管理员窗口看日志，并在 30 秒内把游戏切到前台，检测到后会自动发送一次技能 D 点按（不发送A）。", flush=True)
            rc = 0
        if pause_on_exit:
            _pause_if_console()
        return rc
    # 已提权：直接实机验证
    rc = run_verification()
    if pause_on_exit:
        _pause_if_console()
    return rc


if __name__ == "__main__":
    sys.exit(main())
