"""功能页（图片检测 / 视频与摄像头 / 模型与参数 / 实验结果）。

页面类是**懒导出**的：``import uavdet.app.pages`` 不会导入 Qt；
只有 ``from uavdet.app.pages import ImagePage`` 这类真正取用时才构建类，
与 app 包其余部分的懒加载策略一致。
"""

from __future__ import annotations

from typing import Any

__all__ = ["ImagePage", "StreamPage", "ModelPage", "ResultsPage"]

# 类名 → 所在模块名；__getattr__ 依此按需 import
_PAGE_MODULES = {
    "ImagePage": "image_page",
    "StreamPage": "stream_page",
    "ModelPage": "model_page",
    "ResultsPage": "results_page",
}


def __getattr__(name: str) -> Any:
    """按需导入并返回页面类（PEP 562 模块级 ``__getattr__``）。

    参数:
        name: 请求的属性名，例如 ``ImagePage``。
    返回:
        对应页面类对象。
    异常:
        AttributeError: 名字不在页面清单里。
    """
    # 先查类名映射；不是页面类就按正常的“属性不存在”处理
    module_name = _PAGE_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # 真正需要时才导入具体页面模块（这些模块会导入 PyQt6）
    import importlib

    # 从子模块里取出同名类并返回；Python 会缓存已导入模块，重复访问不会重复构建
    module = importlib.import_module(f"{__name__}.{module_name}")
    return getattr(module, name)
