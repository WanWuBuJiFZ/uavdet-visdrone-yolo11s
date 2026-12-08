"""Report figure renderers.

Each module exposes::

    render(run, out_dir) -> list[dict]

where every dict is either a :class:`~uavdet.plotting.style.FigureRecord`
payload (``data_status="ok"``) for a figure that was really written, or a
``data_status="missing"`` record explaining which input is absent. A renderer
never fabricates values and never writes a blank PNG as a success.

Modules:

* :mod:`uavdet.plotting.dataset`    — F01 class distribution, F02 object size, F03 objects/image
* :mod:`uavdet.plotting.training`   — F04 loss curves, F05 mAP curves, F06 P/R per epoch
* :mod:`uavdet.plotting.evaluation` — F07 per-class AP, F08 confusion matrix, F09 PR, F10 F1-conf
* :mod:`uavdet.plotting.cases`      — F11 successful cases, F12 failure cases

:mod:`uavdet.report` calls the renderers and writes the combined manifest.
"""

# ---------------------------------------------------------------------------
# 中文导读：报告配图渲染器的统一入口
#
# 本包是"论文/报告配图"的集合，每个子模块（dataset / training / evaluation /
# cases）都暴露同一个签名：
#     render(run, out_dir) -> list[dict]
# 返回值里每一项是一条配图记录：
#   * data_status="ok"      —— 图确实已经落盘，记录里带输出文件、尺寸与源数据；
#   * data_status="missing" —— 图画不出来，记录里写明缺哪个输入文件。
# 渲染器绝不编造数值，也绝不把"空白 PNG"当成成功。
#
# 这个 __init__ 本身不做计算，只把 style 模块里的公共配色、样式函数与导出
# 工具再导出一次，让各个渲染器与测试都从同一个入口 import。
# ---------------------------------------------------------------------------

from __future__ import annotations

# 从 style 子模块再导出公共符号：渲染器与测试都从这里取，避免到处写长路径。
from .style import (  # noqa: F401  (re-exported for renderers and tests)
    # 固定配色表：报告主色 / 指标 / 损失 / 数据划分 / 类别，全包共用一套语义。
    CLASS_COLORS,
    LOSS_COLORS,
    METRIC_COLORS,
    REPORT_COLORS,
    SPLIT_COLORS,
    # 样式与图元：样式版本号、配图记录类型、坐标轴/面板标记、字体回退工具。
    STYLE_VERSION,
    FigureRecord,
    add_panel_label,
    apply_style,
    choose_font_family,
    # 导出与数据溯源：建目录、输出路径、样式文件定位、缺失记录、存图、
    # 版本信息、0-1 转百分比、把画图用的原始数字落盘。
    ensure_dir,
    figure_output_paths,
    load_style_path,
    missing_record,
    save_figure,
    software_versions,
    style_axes,
    to_percent,
    write_source_data,
)

# 对外承诺稳定的公开 API 白名单；其余名字（如 LINE_STYLES）仅供包内部使用。
__all__ = [
    "STYLE_VERSION",
    "FigureRecord",
    "apply_style",
    "save_figure",
    "style_axes",
    "missing_record",
    "write_source_data",
    "software_versions",
    "to_percent",
    "add_panel_label",
    "ensure_dir",
]
