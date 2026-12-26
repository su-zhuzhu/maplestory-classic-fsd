# -*- coding: utf-8 -*-
"""main.run_live 退出计时：s/m/h/d 单位进位、999边界、一位小数，以及所有退出路径统一打印。"""
from __future__ import annotations

import contextlib
import io
import math
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import main  # noqa: E402


class ExecutionDurationFormatTests(unittest.TestCase):
    def test_small_and_within_999_seconds_keep_integer_valued_seconds_with_one_decimal(self):
        cases = {0.0: "0.0 s", 0.04: "0.0 s", 1.26: "1.3 s", 5.0: "5.0 s", 232.0: "232.0 s",
                 999.0: "999.0 s"}
        for seconds, expected in cases.items():
            with self.subTest(seconds=seconds):
                self.assertEqual(main._format_execution_duration(seconds), expected)

    def test_strictly_greater_than_999_carries_to_minutes_hours_days_one_decimal(self):
        cases = {
            999.0001: "16.7 m",            # 严格大于999秒（哪怕一点）就进位
            999.06: "16.7 m",
            1000.0: "16.7 m",
            3600.0: "60.0 m",              # 超过999分钟才到小时，不是满60分钟就提前换单位
            59_940.0: "999.0 m",            # 999分钟整仍保持m
            60_000.0: "16.7 h",
            86_400.0: "24.0 h",
            3_596_400.0: "999.0 h",         # 999小时整仍保持h
            3_600_000.0: "41.7 d",          # 超过999小时进到天
            86_400_000.0: "1000.0 d",       # d为最大单位，不再进位
        }
        for seconds, expected in cases.items():
            with self.subTest(seconds=seconds):
                self.assertEqual(main._format_execution_duration(seconds), expected)

    def test_invalid_or_negative_clock_values_fall_back_safely(self):
        for value in (-1.0, float("nan"), float("inf"), float("-inf"), None, "bad"):
            self.assertEqual(main._format_execution_duration(value), "0.0 s")


class RunLiveExitDurationLogTests(unittest.TestCase):
    def _run_with_result(self, result=None, *, error=None, elapsed=232.0, start=100.0):
        buf = io.StringIO()
        with mock.patch.object(main, "_run_live_impl", return_value=result, side_effect=error), \
             mock.patch.object(main.time, "perf_counter", side_effect=[start, start + elapsed]), \
             contextlib.redirect_stdout(buf):
            rc = main.run_live(map_path="dummy.json")
        return rc, buf.getvalue()

    def test_every_exit_code_normal_forced_manual_error_and_takeover_logs_same_format(self):
        # 0=正常/F12 StopRun等正常返回；1=初始化或运行错误；3=谎言探测仪接管确认后自动退出；130=手动Ctrl+C。
        for code in (0, 1, 3, 130):
            with self.subTest(code=code):
                rc, out = self._run_with_result(code, elapsed=232.0)
                self.assertEqual(rc, code)
                self.assertRegex(out, r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{6}\]\[INFO\]\[main\] 已执行 232\.0 s\n?$")

    def test_duration_formatting_applies_to_real_exit_log_minutes_and_days(self):
        rc, out = self._run_with_result(3, elapsed=3600.0)
        self.assertEqual(rc, 3)
        self.assertTrue(out.rstrip().endswith("[main] 已执行 60.0 m"), out)
        rc, out = self._run_with_result(0, elapsed=3_600_000.04)
        self.assertEqual(rc, 0)
        self.assertTrue(out.rstrip().endswith("[main] 已执行 41.7 d"), out)

    def test_unexpected_exception_still_logs_elapsed_in_finally_before_propagating(self):
        with self.assertRaises(RuntimeError):
            self._run_with_result(error=RuntimeError("boom"), elapsed=0.46)
        buf = io.StringIO()
        with mock.patch.object(main, "_run_live_impl", side_effect=KeyboardInterrupt), \
             mock.patch.object(main.time, "perf_counter", side_effect=[10.0, 11.26]), \
             contextlib.redirect_stdout(buf):
            with self.assertRaises(KeyboardInterrupt):
                main.run_live()
        self.assertRegex(buf.getvalue(), r"\]\[INFO\]\[main\] 已执行 1\.3 s\n?$")


if __name__ == "__main__":
    unittest.main()
