"""桌面应用程序包（PyQt6）。

``import uavdet.app`` 本身是无副作用的：只有调用 :func:`main`，或第一次访问
某个窗口/worker 类时才会导入 PyQt6。因此没装 Qt 的机器上，命令行与云端流程
依然可用。

入口::

    python -m uavdet.app                 # 与 ``uavdet-app`` 等价
    uavdet.app.main:main                 # console script 指向这里
"""

from __future__ import annotations

from typing import Sequence

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """启动桌面程序（对 :mod:`uavdet.app.main` 的懒加载包装）。

    参数:
        argv: 命令行参数；``None`` 表示用 ``sys.argv``。
    返回:
        进程退出码（0 表示正常退出）。
    """
    # 延迟导入：只有真正启动 GUI 时才加载 PyQt6 相关模块
    from .main import main as _main

    return _main(argv)
