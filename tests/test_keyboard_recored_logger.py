# -*- coding: utf-8 -*-
"""keyboard_recored_logger 离线核心验证：真实时钟/归一化/自动连发剔除/未闭合丢弃/人工回调忽略注入/SendInput出口打点。"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import keyboard_recored_logger as kbrec  # noqa: E402
from win32_input import Win32KeyboardBackend  # noqa: E402

MS = 1_000_000


def _rec(source="auto", ticks=None):
    lines = []
    if ticks is None:
        r = kbrec.KeyboardRecoredLogger(source, echo=True, sink=lines.append)
    else:
        it = iter(ticks)
        r = kbrec.KeyboardRecoredLogger(source, echo=True, clock_ns=lambda: next(it), sink=lines.append)
    return r, lines


class NormalizeKeyTests(unittest.TestCase):
    def test_strings_aliases_and_case_are_normalized(self):
        self.assertEqual(kbrec.normalize_key(" LEFT "), "left")
        self.assertEqual(kbrec.normalize_key("jump"), "space")
        self.assertEqual(kbrec.normalize_key(" "), "space")
        self.assertEqual(kbrec.normalize_key("Spacebar"), "space")
        self.assertEqual(kbrec.normalize_key("RETURN"), "enter")
        self.assertEqual(kbrec.normalize_key("control"), "ctrl")
        self.assertEqual(kbrec.normalize_key("escape"), "esc")
        self.assertEqual(kbrec.normalize_key("D"), "d")
        self.assertEqual(kbrec.normalize_key(""), "unknown")
        self.assertEqual(kbrec.normalize_key(None), "unknown")

    def test_pynput_and_vk_keys_share_the_same_names(self):
        from pynput import keyboard as pk
        self.assertEqual(kbrec.normalize_key(pk.Key.left), "left")
        self.assertEqual(kbrec.normalize_key(pk.Key.space), "space")
        self.assertEqual(kbrec.normalize_key(pk.Key.shift_r), "shift")
        self.assertEqual(kbrec.normalize_key(pk.Key.ctrl_l), "ctrl")
        self.assertEqual(kbrec.normalize_key(pk.Key.alt_gr), "alt")
        self.assertEqual(kbrec.normalize_key(pk.Key.page_down), "pagedown")
        self.assertEqual(kbrec.normalize_key(pk.KeyCode.from_char("D")), "d")
        self.assertEqual(kbrec.normalize_key(pk.KeyCode.from_char(" ")), "space")
        self.assertEqual(kbrec.normalize_key(pk.KeyCode.from_vk(0x44)), "d")
        self.assertEqual(kbrec.normalize_key(0x20), "space")
        self.assertEqual(kbrec.normalize_key(0x0D), "enter")
        self.assertEqual(kbrec.normalize_key(0x5A), "z")
        self.assertEqual(kbrec.normalize_key(0xE2), "vk_0xe2")

    def test_ctrl_modified_control_chars_use_vk_or_c0_fallback_never_blank(self):
        from pynput import keyboard as pk
        # 实机 Ctrl+C：pynput KeyCode 的 char 是 Windows 映射的控制字符 '\x03'，vk 才是物理键 C(0x43)。
        self.assertEqual(kbrec.normalize_key(pk.KeyCode(vk=0x43, char="\x03")), "c")
        self.assertEqual(kbrec.normalize_key(pk.KeyCode(vk=0x56, char="\x16")), "v")
        self.assertEqual(kbrec.normalize_key(pk.KeyCode(char="\x03")), "c")       # 无 vk 时 C0 回退
        self.assertEqual(kbrec.normalize_key("\x03"), "c")
        self.assertEqual(kbrec.normalize_key("\x01"), "a")
        self.assertEqual(kbrec.normalize_key("\x1a"), "z")
        self.assertEqual(kbrec.normalize_key("\x7f"), "delete")
        self.assertEqual(kbrec.normalize_key("\x00"), "u+0000")
        for raw in ("\x03", "\x00", "\x7f", pk.KeyCode(vk=0x43, char="\x03")):
            name = kbrec.normalize_key(raw)
            self.assertTrue(name and name.isprintable() and not any(ch.isspace() for ch in name))


class EventAndRepeatTests(unittest.TestCase):
    def test_events_print_raw_monotonic_ns_action_key_and_repeat_flag(self):
        r, lines = _rec(ticks=[1_000_000_000, 1_060_000_000])
        down = r.record_auto_send("LEFT", True)
        up = r.record_auto_send("left", False)
        self.assertEqual((down.seq, down.mono_ns, down.key, down.action, down.auto_repeat, down.source),
                         (1, 1_000_000_000, "left", "down", False, "auto"))
        self.assertEqual((up.seq, up.mono_ns, up.action, up.auto_repeat), (2, 1_060_000_000, "up", False))
        self.assertEqual(lines[0], "EVENT seq=1 mono_ns=1000000000 key=left action=down auto_repeat=false source=auto injected=false")
        self.assertEqual(lines[1], "EVENT seq=2 mono_ns=1060000000 key=left action=up auto_repeat=false source=auto injected=false")

    def test_default_clock_is_monotonic_perf_counter_ns(self):
        r = kbrec.KeyboardRecoredLogger("auto", echo=False, sink=lambda _line: None)
        first = r.record_auto_send("d", True)
        second = r.record_auto_send("d", False)
        self.assertIsInstance(first.mono_ns, int)
        self.assertGreater(first.mono_ns, 0)
        self.assertGreaterEqual(second.mono_ns, first.mono_ns)

    def test_long_hold_auto_repeat_downs_are_flagged_and_not_counted_as_presses_or_new_holds(self):
        r, lines = _rec(ticks=[100 * MS, 180 * MS, 260 * MS, 340 * MS, 420 * MS, 500 * MS])
        ev = [r.record_auto_send("left", True), r.record_auto_send("left", True),
              r.record_auto_send("left", True), r.record_auto_send("left", False),
              r.record_auto_send("right", True), r.record_auto_send("right", False)]
        self.assertEqual([e.auto_repeat for e in ev], [False, True, True, False, False, False])
        self.assertEqual(sum("auto_repeat=true" in line for line in lines), 2)
        rep = r.report()
        self.assertEqual((rep.event_count, rep.down_events, rep.up_events, rep.auto_repeat_down, rep.effective_presses,
                          rep.closed_holds, rep.unclosed_down_discarded), (6, 4, 2, 2, 2, 2, 0))
        left = rep.keys["left"]
        self.assertEqual((left.down_events, left.auto_repeat_down, left.effective_presses, left.closed_holds),
                         (3, 2, 1, 1))
        self.assertEqual(left.hold_durations_ns, (240 * MS,))          # 从首次有效 down(100ms) 到 up(340ms)，不重置为连发时刻
        self.assertEqual(rep.keys["right"].hold_durations_ns, (80 * MS,))
        self.assertEqual((rep.max_repeat_run, left.max_repeat_run, rep.keys["right"].max_repeat_run), (2, 2, 0))

    def test_multiple_closed_holds_report_ms_distribution(self):
        r, lines = _rec(ticks=[100 * MS, 200 * MS, 300 * MS, 450 * MS])
        for down in (True, False, True, False):
            r.record_auto_send("d", down)
        rep = r.print_report()
        stats = rep.keys["d"]
        self.assertEqual(stats.hold_durations_ns, (100 * MS, 150 * MS))
        self.assertEqual((stats.closed_holds, stats.unclosed_down_discarded, stats.orphan_ups), (2, 0, 0))
        total = next(line for line in lines if line.startswith("KEYBOARD_REPORT "))
        key_line = next(line for line in lines if line.startswith("KEYBOARD_REPORT_KEY "))
        self.assertIn("source=auto events=4 down_events=2 up_events=2 auto_repeat_down=0 effective_presses=2 closed_holds=2", total)
        self.assertIn("first_mono_ns=100000000 last_mono_ns=450000000 span_ns=350000000 span_s=0.350000", total)
        self.assertIn("key=d down_events=2 auto_repeat_down=0 effective_presses=2 up_events=2 closed_holds=2", key_line)
        self.assertIn("hold_n=2 hold_ms_min=100.000 hold_ms_p50=125.000 hold_ms_mean=125.000 hold_ms_p90=145.000 hold_ms_max=150.000", key_line)

    def test_unclosed_down_is_discarded_from_hold_stats_and_orphan_up_is_only_counted(self):
        r, lines = _rec(ticks=[100 * MS, 250 * MS, 300 * MS, 380 * MS, 500 * MS, 600 * MS, 700 * MS])
        r.record_auto_send("left", True); r.record_auto_send("left", False)       # closed 150ms
        r.record_auto_send("right", True); r.record_auto_send("right", True)      # held, repeat; never released -> orphan down
        r.record_auto_send("space", False)                                        # orphan up
        r.record_auto_send("d", True); r.record_auto_send("d", False)             # closed 100ms
        rep = r.report()
        self.assertEqual([h.key for h in rep.holds], ["left", "d"])
        self.assertEqual([h.duration_ms for h in rep.holds], [150.0, 100.0])
        self.assertEqual((rep.down_events, rep.up_events, rep.auto_repeat_down, rep.effective_presses,
                          rep.closed_holds, rep.unclosed_down_discarded, rep.orphan_ups), (4, 3, 1, 3, 2, 1, 1))
        right = rep.keys["right"]
        self.assertEqual((right.down_events, right.auto_repeat_down, right.effective_presses, right.up_events,
                          right.closed_holds, right.unclosed_down_discarded, right.hold_durations_ns), (2, 1, 1, 0, 0, 1, ()))
        self.assertEqual((rep.keys["space"].closed_holds, rep.keys["space"].orphan_ups), (0, 1))
        r.print_report()
        right_line = next(line for line in lines if line.startswith("KEYBOARD_REPORT_KEY ") and "key=right " in line)
        self.assertIn("unclosed_down_discarded=1 orphan_ups=0 hold_n=0", right_line)
        self.assertEqual(rep.unclosed_down_discarded, 1)

    def test_invalid_action_is_rejected(self):
        r, _lines = _rec()
        with self.assertRaises(ValueError):
            r.record("d", "press")

    def test_down_down_up_down_intervals_and_kps_ignore_auto_repeat_and_split_global_vs_per_key(self):
        # 事件(ms): d↓0, d↓10(连发,剔除), d↑30, right↓100, d↓130, d↑160, right↑180, right↓250
        ms = MS
        seq = [("d", True, 0), ("d", True, 10), ("d", False, 30), ("right", True, 100),
               ("d", True, 130), ("d", False, 160), ("right", False, 180), ("right", True, 250)]
        r, lines = _rec(ticks=[t * ms for _k, _d, t in seq])
        for key, down, _t in seq:
            r.record_auto_send(key, down)
        rep = r.print_report()
        # 全局：有效 down 0/100/130/250 -> down→down = 100/30/120ms；相邻 up→down = 30→100=70, 180→250=70ms。
        self.assertEqual(rep.down_down_ns, (100 * ms, 30 * ms, 120 * ms))
        self.assertEqual(rep.up_down_ns, (70 * ms, 70 * ms))
        self.assertEqual((rep.effective_presses, rep.auto_repeat_down, rep.closed_holds), (4, 1, 3))
        self.assertEqual(rep.span_ns, 250 * ms)
        self.assertAlmostEqual(rep.kps, 16.0)
        # 逐键只取该键有效事件：d 同键 down→down = 130ms，同键 up→down = 130-30 = 100ms。
        d = rep.keys["d"]
        self.assertEqual(d.down_events, 3)                     # 含 1 次连发
        self.assertEqual(d.effective_presses, 2)
        self.assertEqual(d.hold_durations_ns, (30 * ms, 30 * ms))
        self.assertEqual(d.down_down_ns, (130 * ms,))
        self.assertEqual(d.up_down_ns, (100 * ms,))
        self.assertAlmostEqual(rep.per_key_kps(d), 8.0)
        # right 同键 down→down = 150ms，同键 up→down = 250-180 = 70ms。
        right = rep.keys["right"]
        self.assertEqual(right.down_down_ns, (150 * ms,))
        self.assertEqual(right.up_down_ns, (70 * ms,))
        self.assertEqual(right.hold_durations_ns, (80 * ms,))
        self.assertAlmostEqual(rep.per_key_kps(right), 8.0)
        self.assertAlmostEqual(sum(rep.per_key_kps(s) for s in rep.key_stats), rep.kps)
        total = next(line for line in lines if line.startswith("KEYBOARD_REPORT "))
        self.assertIn("span_ns=250000000 span_s=0.250000 kps=16.000", total)
        self.assertIn("down_down_n=3 down_down_ms_min=30.000 down_down_ms_p50=100.000 down_down_ms_mean=83.333 down_down_ms_p90=116.000 down_down_ms_max=120.000", total)
        self.assertIn("up_down_n=2 up_down_ms_min=70.000 up_down_ms_p50=70.000 up_down_ms_mean=70.000 up_down_ms_p90=70.000 up_down_ms_max=70.000", total)
        d_line = next(line for line in lines if line.startswith("KEYBOARD_REPORT_KEY ") and "key=d " in line)
        self.assertIn("hold_n=2 hold_ms_min=30.000 hold_ms_p50=30.000 hold_ms_mean=30.000 hold_ms_p90=30.000 hold_ms_max=30.000 kps=8.000", d_line)
        self.assertIn("down_down_n=1 down_down_ms_min=130.000 down_down_ms_p50=130.000 down_down_ms_mean=130.000 down_down_ms_p90=130.000 down_down_ms_max=130.000", d_line)
        self.assertIn("up_down_n=1 up_down_ms_min=100.000 up_down_ms_p50=100.000 up_down_ms_mean=100.000 up_down_ms_p90=100.000 up_down_ms_max=100.000", d_line)

    def test_kps_and_intervals_are_safe_with_zero_span_or_no_closed_holds(self):
        r, lines = _rec(ticks=[5 * MS])
        r.record_auto_send("d", True)
        rep = r.print_report()
        self.assertIsNone(rep.kps)                              # 仅一件事：跨度为0，KPS无定义
        self.assertEqual((rep.down_down_ns, rep.up_down_ns, rep.orphan_ups), ((), (), 0))
        self.assertEqual(rep.unclosed_down_discarded, 1)        # Hold 丢弃，但真实按下计入 KPS 分子
        self.assertIn("span_ns=0 span_s=0.000000 kps=- down_down_n=0", lines[1])
        d_line = lines[2]
        self.assertIn("hold_n=0 hold_ms_min=- hold_ms_p50=- hold_ms_mean=- hold_ms_p90=- hold_ms_max=- kps=- down_down_n=0", d_line)


class ManualCallbackTests(unittest.TestCase):
    def test_manual_callbacks_mark_repeat_and_ignore_injected_events(self):
        from pynput import keyboard as pk
        r, lines = _rec(source="manual", ticks=[100 * MS, 160 * MS, 220 * MS, 300 * MS])
        first = r.on_press(pk.Key.left)
        repeat = r.on_press(pk.Key.left)
        ignored_press = r.on_press(pk.KeyCode.from_char("d"), injected=True)
        up = r.on_release(pk.Key.left)
        ignored_release = r.on_release(pk.KeyCode.from_char("d"), injected=True)
        self.assertIsNotNone(first)
        self.assertTrue(repeat.auto_repeat)
        self.assertIsNone(ignored_press)
        self.assertEqual((up.key, up.action), ("left", "up"))
        self.assertIsNone(ignored_release)
        rep = r.report()
        self.assertEqual((rep.source, rep.event_count, rep.down_events, rep.up_events, rep.auto_repeat_down,
                          rep.effective_presses, rep.closed_holds, rep.ignored_injected), ("manual", 3, 2, 1, 1, 1, 1, 2))
        self.assertEqual(list(rep.keys), ["left"])
        self.assertEqual(rep.keys["left"].hold_durations_ns, (120 * MS,))   # 100ms首次down -> 220ms up；160ms连发不重置起点
        self.assertTrue(all("source=manual injected=false" in line for line in lines if line.startswith("EVENT ")))

    def test_empty_report_is_safe(self):
        r, lines = _rec(source="manual")
        rep = r.print_report()
        self.assertEqual((rep.event_count, rep.closed_holds, rep.unclosed_down_discarded, rep.first_mono_ns), (0, 0, 0, None))
        self.assertEqual((rep.kps, rep.down_down_ns, rep.up_down_ns), (None, (), ()))
        self.assertEqual(len(lines), 1)
        self.assertIn("events=0 down_events=0 up_events=0", lines[0])
        self.assertIn("kps=- down_down_n=0", lines[0])

    def test_manual_ctrl_c_regression_prints_key_c_and_reports_orphan_interval_kps(self):
        from pynput import keyboard as pk
        r, lines = _rec(source="manual", ticks=[262505602579300, 262505714393200])
        r.on_press(pk.Key.ctrl)
        second = r.on_press(pk.KeyCode(vk=0x43, char="\x03"))
        self.assertEqual((second.key, second.action, second.auto_repeat), ("c", "down", False))
        self.assertTrue(all("\x03" not in line and "key= " not in line for line in lines))
        self.assertIn("key=ctrl action=down auto_repeat=false source=manual injected=false", lines[0])
        self.assertIn("key=c action=down auto_repeat=false source=manual injected=false", lines[1])
        rep = r.print_report()
        self.assertEqual(list(rep.keys), ["c", "ctrl"])
        self.assertEqual((rep.effective_presses, rep.closed_holds, rep.unclosed_down_discarded, rep.orphan_ups), (2, 0, 2, 0))
        self.assertEqual(rep.down_down_ns, (111813900,))        # 两次真实按下之间；不是 Hold
        self.assertEqual(rep.up_down_ns, ())
        self.assertEqual([s.hold_durations_ns for s in rep.key_stats], [(), ()])
        total = lines[-3]
        self.assertIn("span_ns=111813900 span_s=0.111814 kps=17.887", total)
        self.assertIn("down_down_n=1 down_down_ms_min=111.814 down_down_ms_p50=111.814 down_down_ms_mean=111.814 down_down_ms_p90=111.814 down_down_ms_max=111.814", total)
        self.assertIn("up_down_n=0 up_down_ms_min=- up_down_ms_p50=- up_down_ms_mean=- up_down_ms_p90=- up_down_ms_max=-", total)
        self.assertTrue(all("kps=8.943 down_down_n=0" in line and "up_down_n=0" in line for line in lines[-2:]))


class FinalOnlyReportAndEnrichmentTests(unittest.TestCase):
    def test_default_is_silent_per_key_and_only_prints_final_report_with_observed_clock(self):
        lines = []
        r = kbrec.KeyboardRecoredLogger("auto", sink=lines.append)      # echo 默认 False
        self.assertFalse(r.echo)
        r.record_auto_send("d", True); r.record_auto_send("d", False)
        r.record_auto_send("left", True); r.record_auto_send("left", True); r.record_auto_send("left", False)
        self.assertEqual(lines, [], "逐键打点只留内存，不输出EVENT日志")
        rep = r.print_report()
        self.assertEqual(len(lines), 1 + len(rep.key_stats))
        self.assertTrue(all(line.startswith(("KEYBOARD_REPORT ", "KEYBOARD_REPORT_KEY ")) for line in lines))
        self.assertFalse(any("EVENT seq=" in line for line in lines))
        total = lines[0]
        self.assertIsInstance(rep.started_mono_ns, int)
        self.assertGreater(rep.started_mono_ns, 0)
        self.assertGreater(rep.observed_span_ns, 0)
        self.assertGreaterEqual(rep.observed_span_ns + rep.started_mono_ns, rep.last_mono_ns)
        self.assertIn(f"started_mono_ns={rep.started_mono_ns}", total)
        self.assertIn(f"observed_span_ns={rep.observed_span_ns}", total)
        self.assertGreater(rep.raw_kps, rep.kps > 0.0)
        self.assertAlmostEqual(rep.auto_repeat_ratio, 1 / 3)
        self.assertIn("raw_kps=", total)
        self.assertIn("auto_repeat_ratio=0.333", total)
        self.assertIn("observed_kps=", total)
        self.assertGreater(rep.observed_span_s, 0.0)
        self.assertGreater(rep.observed_kps, 0.0)
        left_line = next(line for line in lines if "key=left " in line)
        self.assertIn("max_repeat_run=1", left_line)
        self.assertIn("hold_ms_sd=0.000", left_line)

    def test_report_adds_dispersion_quantiles_all_adjacent_transition_types_and_key_escaping(self):
        # 事件(ms): d↓0, d↑100, d↓200, right↓250, d↑320, right↑400
        seq = [("d", True, 0), ("d", False, 100), ("d", True, 200), ("right", True, 250),
               ("d", False, 320), ("right", False, 400)]
        r, lines = _rec(ticks=[t * MS for _k, _d, t in seq])
        for key, down, _t in seq:
            r.record_auto_send(key, down)
        rep = r.print_report()
        # 相邻有效事件四类转移：DU(100,70), UD(100), rollover DD(50), UU(80)
        self.assertEqual(rep.down_up_ns, (100 * MS, 70 * MS))
        self.assertEqual(rep.up_down_ns, (100 * MS,))
        self.assertEqual(rep.rollover_dd_ns, (50 * MS,))
        self.assertEqual(rep.up_up_ns, (80 * MS,))
        # 跨键按键到按键 down→down 仍是相邻两次有效按下0→200→250。
        self.assertEqual(rep.down_down_ns, (200 * MS, 50 * MS))
        total = next(line for line in lines if line.startswith("KEYBOARD_REPORT "))
        self.assertIn("rollover_dd_n=1 rollover_dd_ms_min=50.000", total)
        self.assertIn("down_up_n=2 down_up_ms_min=70.000 down_up_ms_p50=85.000 down_up_ms_mean=85.000", total)
        self.assertIn("up_up_n=1 up_up_ms_min=80.000", total)
        self.assertIn("down_down_ms_sd=75.000 down_down_cv=0.600 down_down_ms_p10=65.000 down_down_ms_p25=87.500 down_down_ms_p75=162.500 down_down_ms_p95=192.500", total)
        # 自定义假时钟不做 whole-session 观测：字段为 -，不混用真实 perf_counter。
        self.assertIn("started_mono_ns=- observed_span_ns=- observed_span_s=- observed_kps=-", total)
        self.assertIsNone(rep.observed_kps)
        d_line = next(line for line in lines if line.startswith("KEYBOARD_REPORT_KEY ") and "key=d " in line)
        self.assertIn("hold_n=2 hold_ms_min=100.000 hold_ms_p50=110.000 hold_ms_mean=110.000", d_line)
        self.assertIn("hold_ms_sd=10.000 hold_cv=0.091 hold_ms_p10=102.000 hold_ms_p25=105.000 hold_ms_p75=115.000 hold_ms_p95=119.000", d_line)
        self.assertEqual(rep.keys["d"].hold_durations_ns, (100 * MS, 120 * MS))
        self.assertEqual(rep.keys["right"].hold_durations_ns, (150 * MS,))
        # 标点键名不再打印成含混的 key==。
        r2 = kbrec.KeyboardRecoredLogger("manual", sink=lines.append)
        r2.record("=", kbrec.ACTION_DOWN); r2.record("=", kbrec.ACTION_UP)
        rep2 = r2.print_report()
        self.assertIn('key="=" down_events=1', lines[-1])
        self.assertEqual(list(rep2.keys), ["="])


class SendExitTapTests(unittest.TestCase):
    def _backend(self, on_send, ok=True):
        backend = Win32KeyboardBackend(on_send=on_send)
        backend._scan_cache["d"] = (0x20, False)
        backend._scan_cache["left"] = (0x4B, True)
        backend._user32 = types.SimpleNamespace(SendInput=lambda *_args: 1 if ok else 0)
        return backend

    def test_win32_send_exit_records_only_successful_down_and_up(self):
        r, lines = _rec(ticks=[10 * MS, 20 * MS, 30 * MS, 40 * MS])
        backend = self._backend(r.record_auto_send, ok=True)
        backend.send("d", True)
        backend.send("d", False)
        rep = r.report()
        self.assertEqual([(e.key, e.action, e.auto_repeat, e.mono_ns) for e in r.snapshot()],
                         [("d", "down", False, 10 * MS), ("d", "up", False, 20 * MS)])
        self.assertEqual((rep.closed_holds, rep.unclosed_down_discarded), (1, 0))
        self.assertEqual(rep.holds[0].duration_ns, 10 * MS)
        # SendInput 失败：没有真正发出，不能打点。
        bad = self._backend(r.record_auto_send, ok=False)
        with self.assertRaises(OSError):
            bad.send("d", True)
        self.assertEqual(len(r.snapshot()), 2)
        self.assertTrue(lines[0].startswith("EVENT seq=1 mono_ns=10000000 key=d action=down auto_repeat=false source=auto"))

    def test_observer_failure_never_breaks_send_or_release(self):
        def broken(_key, _down):
            raise RuntimeError("observer down")
        backend = self._backend(broken)
        backend.send("d", True)
        backend.send("d", False)

    def test_real_executor_auto_timeline_lands_in_same_logger(self):
        import keyboard_executor as ke
        from humanlike_control import KeyTimeline
        r, _lines = _rec()
        backend = self._backend(r.record_auto_send)
        ex = ke.KeyboardTimelineExecutor(backend=backend, target_title="t", require_foreground=False,
                                         foreground_check=lambda: True, emergency_poll=lambda: False,
                                         require_admin=False, enable_timer_resolution=False)
        tl = KeyTimeline()
        tl.add("left", 0.0, 0.020)
        tl.add("d", 0.004, 0.010)
        report = ex.play(tl)
        ex.close()
        self.assertTrue(report.completed)
        rep = r.report()
        self.assertEqual((rep.effective_presses, rep.auto_repeat_down, rep.closed_holds, rep.unclosed_down_discarded), (2, 0, 2, 0))
        self.assertEqual(sorted(rep.keys), ["d", "left"])
        self.assertEqual([e.action for e in r.snapshot() if e.key == "d"], ["down", "up"])


if __name__ == "__main__":
    unittest.main()
