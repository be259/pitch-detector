#!/usr/bin/env python3
"""
音高识别软件 — GUI 启动入口
macOS & Windows 通用

用法：
    python main.py
"""

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).parent))

from pitch_detector.gui import run_gui

if __name__ == "__main__":
    run_gui()
