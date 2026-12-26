# -*- coding: utf-8 -*-
"""名字牌初始化命令行入口。

用法：
    python scripts/init.py [--force] [--max-seconds 180] [--clean-reference PATH]

本文件只负责把 scripts/ 和项目根目录加入导入路径并转发到 init_nameplate.main。
识别、遮挡门控、模板保存与诊断逻辑均在同目录的 init_nameplate.py。
公开符号转发供 `import init` 使用，避免调用方直接依赖实现模块。
"""
from __future__ import annotations

from pathlib import Path
import sys

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPTS_DIR.parent
for _path in (_SCRIPTS_DIR, _PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import init_nameplate as _implementation  # noqa: E402

__all__ = list(_implementation.__all__)
globals().update({_name: getattr(_implementation, _name) for _name in __all__})


if __name__ == "__main__":
    raise SystemExit(_implementation.main())
