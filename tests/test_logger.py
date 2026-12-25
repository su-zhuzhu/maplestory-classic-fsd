# -*- coding: utf-8 -*-
"""统一日志格式：[日期时间][级别][模块名] 消息。"""
from __future__ import annotations

from datetime import datetime
import io
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from logger import Logger, format_log_line, get_logger  # noqa: E402


class UnifiedLogFormatTests(unittest.TestCase):
    FIXED = datetime(2026, 12, 25, 19, 35, 25)
    PREFIX = r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{6}\]\[(DEBUG|INFO|WARN|ERROR)\]\[[a-z_]+\] "

    def test_datetime_level_module_prefix_and_levels(self):
        buf = io.StringIO()
        log = Logger("main", stream=buf, color=False, now_fn=lambda: self.FIXED)
        self.assertTrue(log.info("启动 %s", "OK"))
        self.assertTrue(log.warning("注意"))
        self.assertTrue(log.error("失败"))
        self.assertTrue(log.debug("细节") is False, "默认 INFO 门槛过滤 DEBUG")
        lines = buf.getvalue().splitlines()
        self.assertEqual(lines[0], "[2026-12-25 19:35:25.000000][INFO][main] 启动 OK")
        self.assertEqual(lines[1], "[2026-12-25 19:35:25.000000][WARN][main] 注意")
        self.assertEqual(lines[2], "[2026-12-25 19:35:25.000000][ERROR][main] 失败")
        self.assertEqual(len(lines), 3)
        for line in lines:
            self.assertRegex(line, self.PREFIX)

    def test_debug_enabled_and_module_names(self):
        buf = io.StringIO()
        log = get_logger("build_map", stream=buf, color=False, level="DEBUG", now_fn=lambda: self.FIXED)
        log.debug("x=1")
        self.assertRegex(buf.getvalue().strip(), r"^\[2026-12-25 19:35:25\.000000\]\[DEBUG\]\[build_map\] x=1$")

    def test_stateless_format_matches_logger_and_accepts_explicit_time(self):
        self.assertEqual(format_log_line("nav", "INFO", "A %d", 2, when=self.FIXED),
                         "[2026-12-25 19:35:25.000000][INFO][nav] A 2")
        self.assertRegex(format_log_line("sample", "WARNING", "w"), self.PREFIX)

    def test_console_color_only_wraps_level_and_never_module_or_message(self):
        buf = io.StringIO()
        log = Logger("main", stream=buf, color=True, now_fn=lambda: self.FIXED)
        log.warn("W色")
        out = buf.getvalue().rstrip("\n")
        self.assertIn("[WARN]", re.sub(r"\x1b\[[0-9;]*m", "", out))
        self.assertTrue(out.startswith("[2026-12-25 19:35:25.000000][\x1b["))
        self.assertTrue(out.endswith("m][main] W色") or out.endswith("\x1b[0m][main] W色"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
