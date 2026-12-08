"""uavdet —— VisDrone2019-DET 无人机小目标检测项目包的顶层入口。

职责：
* 交付包的版本号 ``__version__``；
* 在不导入“重型依赖”的前提下，按需暴露固定类别表 ``CLASS_NAMES`` /
  ``NUM_CLASSES``。

关键概念 —— 惰性导出（PEP 562 模块级 ``__getattr__``）：
这个包被 CLI、绘图脚本和 PyQt6 桌面端共用。import 本包时必须只依赖标准库，
否则 ``python -m uavdet --help`` 在无 GPU、无 torch 的机器上就会失败。
因此 ``CLASS_NAMES`` 等常量不在模块顶层 import，而是等到第一次属性访问时才
去加载 :mod:`uavdet.types`（它本身也不依赖 Qt/torch）。

输入 / 输出：本模块没有函数式 I/O；``__getattr__`` 输入属性名，输出对应常量
或抛出 ``AttributeError``。

与其他模块的关系：``uavdet.types`` 定义类别顺序，这里只是转出一份引用；
真正的实现见 :mod:`uavdet.config`、:mod:`uavdet.cli` 等子模块。
"""

from __future__ import annotations

from typing import Any

# 交付版本号；随发布手动递增，供 --version、env 报告与图表元数据使用。
__version__ = "0.1.0"
# 公开 API：版本号 + 两个惰性转出的类别常量。
__all__ = ["__version__", "CLASS_NAMES", "NUM_CLASSES"]


def __getattr__(name: str) -> Any:
    """惰性导出类别常量，避免 import uavdet 时加载整个 types 模块。

    参数：
        name: 被访问的属性名（由 Python 在常规查找失败后自动传入）。

    返回：
        ``CLASS_NAMES``（10 个 VisDrone 类名的元组）或
        ``NUM_CLASSES``（类别数，当前恒为 10）。

    异常：
        AttributeError: 访问的是本模块未提供的属性；保留标准错误语义，
        以免 ``hasattr`` / ``getattr(..., default)`` 行为异常。

    副作用：首次访问时才真正 import :mod:`uavdet.types`（Python 会缓存该模块）。
    """
    # 只拦截这两个已知名字；其余名字必须维持“属性不存在”的语义。
    if name in {"CLASS_NAMES", "NUM_CLASSES"}:
        # 延迟导入：这一行在首次访问时才执行，保持包导入的开销极低。
        from . import types

        # 从 types 模块取同名常量并返回（元组 / 整数）。
        return getattr(types, name)
    # 未识别的属性照常抛 AttributeError，消息与标准行为保持一致。
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
