"""``python -m uavdet.app`` 的入口：转调 :func:`uavdet.app.main.main`。"""

from __future__ import annotations

import sys


def run() -> int:
    """执行桌面程序并返回退出码（``python -m uavdet.app`` 使用）。"""
    # 这里才导入 Qt 相关实现，保证模块导入本身不依赖 PyQt6
    from uavdet.app.main import main

    return main()


if __name__ == "__main__":
    # 把 GUI 的返回值作为进程退出码，便于脚本/CI 判断是否正常退出
    sys.exit(run())
