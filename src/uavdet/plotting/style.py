"""Shared report-figure style, palette and export helpers (no Qt, no YOLO).

Style provenance: the rules come from the approved course-project figures
(the legacy project's chart-style implementation), adapted into
this package as ``plotting/assets/sci-report.mplstyle`` so a cloud machine never
needs the original skill directory.

Colour semantics (must stay identical across every figure):

===============  ==============
metric           colour
===============  ==============
mAP@0.5          ``#0072B2`` blue
mAP@0.5:0.95     ``#009E73`` green
Precision        ``#E69F00`` orange
Recall           ``#D55E00`` vermilion
box loss         blue
cls loss         green
dfl loss         orange
train            solid line
val              dashed line
===============  ==============
"""

# ---------------------------------------------------------------------------
# 中文导读：报告配图的统一样式、配色与导出工具
#
# 这个模块只负责"怎么画、用什么颜色、怎么存"这些与具体图无关的事：
#   1. 固定配色表（REPORT_COLORS / METRIC_COLORS / LOSS_COLORS ...）——保证
#      所有配图的颜色语义完全一致，读者跨图看同一种颜色就是同一个量；
#   2. 字体选择与回退（choose_font_family）——按候选顺序挑第一个已安装的
#      无衬线字体，中文只在需要时替换，找不到就退回 DejaVu Sans；
#   3. 样式激活（apply_style）——套用 assets/sci-report.mplstyle，并强制
#      无头后端 Agg，保证服务器/CI 上没有显示器也能出图；
#   4. 坐标轴修饰（style_axes / add_panel_label）——去掉上/右边框、统一
#      刻度与网格，让所有图看起来出自同一套模板；
#   5. 导出（save_figure / write_source_data）——同时写 PNG/PDF/SVG，并把
#      画图用到的原始数字落盘，任何一张图都能回溯到具体数值；
#   6. 配图记录（FigureRecord / missing_record）——每张图写一条可追溯的
#      元数据；输入缺失时明确记录"缺什么、为什么"，而不是画一张空白图。
# ---------------------------------------------------------------------------

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .. import __version__
from ..types import CLASS_NAMES

__all__ = [
    "STYLE_VERSION",
    "REPORT_COLORS",
    "METRIC_COLORS",
    "LOSS_COLORS",
    "SPLIT_COLORS",
    "CLASS_COLORS",
    "FigureRecord",
    "apply_style",
    "available_fonts",
    "choose_font_family",
    "style_axes",
    "add_panel_label",
    "save_figure",
    "figure_output_paths",
    "write_source_data",
    "missing_record",
    "to_percent",
    "software_versions",
    "load_style_path",
    "ensure_dir",
]

# 样式版本号：会被写进每张图的 manifest；样式规则一改就应升级这个字符串。
STYLE_VERSION = "sci-report-1.0"

# 报告基础调色板（Okabe-Ito 色盲友好色系的子集），所有图只从这里取色。
# 语义：primary/secondary 用于两条主曲线，success/danger 语义借给 Precision/Recall，
# bg 是画布与保存背景，grid 是网格线，text/muted 分别是正文与脚注文字。
REPORT_COLORS: dict[str, str] = {
    "primary": "#0072B2",     # blue
    "secondary": "#009E73",   # green
    "success": "#E69F00",     # orange (Precision)
    "danger": "#D55E00",      # vermilion (Recall)
    "info": "#56B4E9",        # light blue
    "bg": "#FFFFFF",
    "grid": "#D8DDE3",
    "text": "#252525",
    "muted": "#6B7280",
}

# 指标配色：mAP@0.5 蓝、mAP@0.5:0.95 绿、Precision 橙、Recall 朱红、F1 紫。
# 白色/深色背景下都保持可区分，且不靠红绿对比区分（照顾色盲读者）。
METRIC_COLORS: dict[str, str] = {
    "map50": REPORT_COLORS["primary"],
    "map50_95": REPORT_COLORS["secondary"],
    "precision": REPORT_COLORS["success"],
    "recall": REPORT_COLORS["danger"],
    "f1": "#CC79A7",
}

# 三个损失项的配色：box 蓝、cls 绿、dfl 橙，与指标色共用同一套基础色。
LOSS_COLORS: dict[str, str] = {
    "box": REPORT_COLORS["primary"],
    "cls": REPORT_COLORS["secondary"],
    "dfl": REPORT_COLORS["success"],
}

# 数据划分配色：train 用主色（实线），val 用重色（虚线），颜色+线型双重区分。
SPLIT_COLORS: dict[str, str] = {
    "train": REPORT_COLORS["primary"],
    "val": REPORT_COLORS["danger"],
}

# 十类类别调色板（Okabe-Ito 扩展）：类别多时颜色不够用，需配合不同线型。
#: Ten-class palette (Okabe-Ito extended); used with distinct line styles.
CLASS_COLORS: tuple[str, ...] = (
    "#0072B2", "#009E73", "#E69F00", "#D55E00", "#56B4E9",
    "#CC79A7", "#F0E442", "#8C6D31", "#4B4B4B", "#7E57C2",
)
# 线型轮换表：与类别颜色一起使用，避免多曲线同色时无法分辨（黑白打印也受益）。
LINE_STYLES: tuple[str, ...] = ("-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1)))
# 数据点标记轮换表：散点/折线多点重叠时靠形状再提供一层区分。
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*", "h", "<")

# 字体回退顺序：先西文无衬线字体，再常见中文字体（覆盖 Linux/macOS/Windows）。
_FONT_CANDIDATES: tuple[str, ...] = (
    "Arial", "Helvetica", "DejaVu Sans", "Noto Sans CJK SC", "Source Han Sans SC",
    "Hiragino Sans GB", "Arial Unicode MS", "Microsoft YaHei", "PingFang SC",
)


def load_style_path() -> Path:
    """Locate the bundled ``sci-report.mplstyle`` (works after pip install)."""
    try:  # package resource (preferred)
        from importlib import resources

        # 通过包资源 API 定位样式文件：打包成 wheel/zip 安装后同样能找到。
        resource = resources.files("uavdet.plotting").joinpath("assets/sci-report.mplstyle")
        # as_file 把资源临时落成真实路径（zip 导入没有真实路径，必须走这层）。
        with resources.as_file(resource) as path:
            if Path(path).exists():
                return Path(path)
    except (ModuleNotFoundError, FileNotFoundError, AttributeError):
        pass
    # 退路：按源码目录直接拼路径，适用于开发模式（项目未安装成包）。
    local = Path(__file__).resolve().parent / "assets" / "sci-report.mplstyle"
    if local.exists():
        return local
    # 两条路都找不到：说明安装包不完整，明确报错而不是悄悄用 matplotlib 默认样式。
    raise FileNotFoundError(
        "bundled figure style assets/sci-report.mplstyle is missing from the install"
    )


def available_fonts() -> set[str]:
    # 收集 matplotlib 已登记的所有字体名；用 set 便于 O(1) 判断某个字体是否可用。
    from matplotlib import font_manager

    return {font.name for font in font_manager.fontManager.ttflist}


def choose_font_family(requested: str = "auto") -> str:
    """Pick the first installed sans-serif font, DejaVu Sans as the floor."""
    installed = available_fonts()
    if requested and requested != "auto":
        # 调用方点名了字体：装了就直接用；没装就退回 DejaVu Sans（不偷换成别的）。
        if requested in installed:
            return requested
        return "DejaVu Sans"
    # auto 模式：按 _FONT_CANDIDATES 的顺序挑第一个真正装了的字体。
    for name in _FONT_CANDIDATES:
        if name in installed:
            return name
    # 最后兜底：DejaVu Sans 随 matplotlib 一起安装，几乎必然存在。
    return "DejaVu Sans"


def _ensure_mpl_config_dir() -> None:
    """Point matplotlib at a writable cache dir (locked-down home directories)."""
    import os
    import tempfile

    if os.environ.get("MPLCONFIGDIR"):
        # 调用方已经指定了缓存目录：尊重它，不覆盖。
        return
    # 默认缓存目录在只读 HOME/沙箱里会建不了字体缓存，于是改到系统临时目录。
    candidate = Path(tempfile.gettempdir()) / "uavdet-mplconfig"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
    except OSError:  # pragma: no cover - unusual sandbox
        # 连临时目录都建不了（极端沙箱）：放弃设置，让 matplotlib 自己处理。
        return
    os.environ["MPLCONFIGDIR"] = str(candidate)


def apply_style(font_family: str = "auto", *, chinese: bool = False) -> dict[str, Any]:
    """Activate the bundled SCI report style; returns the effective rcParams."""
    _ensure_mpl_config_dir()
    import matplotlib
    import matplotlib.pyplot as plt

    # 强制使用无头后端 Agg：服务器/CI 上没有显示设备也能把图渲染出来。
    matplotlib.use("Agg", force=True)
    style_path = load_style_path()
    # 先套用随包发布的 .mplstyle（字号、线宽、图例等一批全局 rcParams）。
    plt.style.use(str(style_path))
    family = choose_font_family(font_family)
    if chinese and family in ("DejaVu Sans", ""):
        # Chinese output requires an installed CJK font; caller verifies the glyphs.
        # 需要中文却只拿到无 CJK 字形的 DejaVu Sans：再按中文字体候选找一轮。
        for candidate in ("Noto Sans CJK SC", "Source Han Sans SC", "Hiragino Sans GB",
                          "Arial Unicode MS", "Microsoft YaHei", "PingFang SC"):
            if candidate in available_fonts():
                family = candidate
                break
    # 字体族链：首选 family，缺字形时由 DejaVu Sans 兜底，避免整图报错。
    plt.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    # 关闭 Unicode 负号替换，防止部分字体里负号渲染成方框。
    plt.rcParams["axes.unicode_minus"] = False
    # 画布与保存背景统一为白色（论文/报告里默认白底，转 PDF 也更干净）。
    plt.rcParams["figure.facecolor"] = REPORT_COLORS["bg"]
    plt.rcParams["savefig.facecolor"] = REPORT_COLORS["bg"]
    return {
        # 返回实际生效的设置，供 manifest 记录"这张图是用什么样式、什么字体画的"。
        "style_path": str(style_path),
        "style_version": STYLE_VERSION,
        "font_family": family,
    }


def style_axes(ax, *, xlabel: str | None = None, ylabel: str | None = None,
               title: str | None = None, title_pad: float = 8.0,
               grid: bool = False) -> None:
    """Apply the report look to one axes (thin spines, no top/right frame)."""
    ax.set_facecolor(REPORT_COLORS["bg"])
    # 只有显式传了标签才设置；None 表示保留调用方已有的标签。
    if xlabel is not None:
        ax.set_xlabel(xlabel, color=REPORT_COLORS["text"])
    if ylabel is not None:
        ax.set_ylabel(ylabel, color=REPORT_COLORS["text"])
    if title:
        # 标题统一左对齐、深色、半粗体，并用 title_pad 与上方留一点间距。
        ax.set_title(title, color=REPORT_COLORS["text"], loc="left", pad=title_pad,
                     fontweight="semibold")
    # 去掉上方和右侧边框，只保留左/下两条轴线（报告图的常见惯例）。
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    # 保留的轴线用深灰细线，比纯黑更柔和，也不会抢过数据本身。
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#333333")
        ax.spines[side].set_linewidth(0.8)
    # 刻度文字颜色、字号与刻度线长度统一，保证多图并列时观感一致。
    ax.tick_params(colors=REPORT_COLORS["text"], labelsize=8, length=3, width=0.7, pad=4)
    # 网格默认关闭；需要时用浅灰细线，密度控制在"辅助读数"而不压过数据。
    if grid:
        ax.grid(True, color=REPORT_COLORS["grid"], linewidth=0.6, alpha=0.8)
    else:
        ax.grid(False)
    # 轻微留白：曲线两端不贴边，但也不会缩成中间一小团。
    ax.margins(x=0.02, y=0.08)


def add_panel_label(ax, label: str, *, x: float = -0.12, y: float = 1.06) -> None:
    """Place an ``(a)``/``(b)`` panel tag at a consistent position and size."""
    # 用轴坐标（transAxes）定位：与数据范围无关，(a)/(b) 永远钉在同一位置。
    ax.text(x, y, f"({label})", transform=ax.transAxes, fontsize=10,
            color=REPORT_COLORS["text"], fontweight="semibold",
            ha="left", va="bottom")


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def ensure_dir(path: str | Path) -> Path:
    # 递归建目录，已存在也不报错；返回 Path 方便调用方继续拼接文件路径。
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def figure_output_paths(out_dir: str | Path, basename: str,
                        formats: Sequence[str] = ("png", "pdf", "svg")) -> dict[str, Path]:
    # 为每个导出格式生成 "<basename>.<fmt>"：键是格式名，值是完整输出路径。
    base = Path(out_dir)
    return {fmt: base / f"{basename}.{fmt}" for fmt in formats}


def save_figure(fig, out_dir: str | Path, basename: str,
                formats: Sequence[str] = ("png", "pdf", "svg"),
                dpi: int = 300) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Save PNG/PDF/SVG and return ``(paths, sizes)`` including PNG pixel size.

    A blank/failed render must raise instead of leaving a white PNG behind: the
    caller only records a figure after this function returns.
    """
    import matplotlib.pyplot as plt

    ensure_dir(out_dir)
    paths = figure_output_paths(out_dir, basename, formats)
    sizes: dict[str, dict[str, Any]] = {}
    for fmt, path in paths.items():
        # bbox_inches="tight" 把画布收紧到实际内容，再加 0.04 英寸留白，去掉大片白边。
        fig.savefig(path, dpi=dpi, facecolor=REPORT_COLORS["bg"], bbox_inches="tight",
                    pad_inches=0.04)
        # 文件不存在或是 0 字节：这次导出其实失败了，抛错而不是留下"假成功"的白图。
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"figure export produced an empty file: {path}")
        sizes[str(path)] = {"format": fmt, "bytes": path.stat().st_size}
    # 关掉 figure 释放内存：批量出图时不会累积未关闭的画布。
    plt.close(fig)
    png = paths.get("png")
    if png and png.exists():
        from PIL import Image

        # 读回 PNG 的真实像素尺寸与 DPI，写进 manifest，便于核对导出设置是否生效。
        with Image.open(png) as image:
            sizes[str(png)]["width_px"], sizes[str(png)]["height_px"] = image.size
            sizes[str(png)]["dpi"] = float(image.info.get("dpi", (dpi, dpi))[0])
    return [str(p) for p in paths.values()], sizes


def to_percent(values: Any) -> np.ndarray:
    """Convert a 0-1 metric to percent **once** (stored source data stays 0-1)."""
    # 只在展示层乘一次 100：source_data 里始终保留 0-1 的原始值，避免重复放大。
    return np.asarray(values, dtype=float) * 100.0


def write_source_data(out_dir: str | Path, name: str, *,
                      arrays: Mapping[str, Any] | None = None,
                      columns: Mapping[str, Sequence[Any]] | None = None,
                      meta: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Persist the exact numbers a figure was drawn from.

    * ``source_data/<name>_data.npz`` — numeric arrays (curves, matrices, bars).
    * ``source_data/<name>_values.csv`` — the same numbers in human-readable form.
    * ``source_data/<name>_meta.json`` — units, transforms, class order, counts.

    This is what makes the figures traceable back to the run artefacts.
    """
    # 所有溯源文件统一放在 <out_dir>/source_data/ 下，与图片文件分开。
    target = ensure_dir(Path(out_dir) / "source_data")
    written: dict[str, str] = {}
    if arrays:
        # 数值数组存成压缩 npz：可被 numpy 原样读回，供复算或二次画图。
        npz_path = target / f"{name}_data.npz"
        np.savez_compressed(npz_path, **{key: np.asarray(value) for key, value in arrays.items()})
        written["npz"] = str(npz_path)
    if columns:
        import csv

        # 同批列必须等长，否则 CSV 无法按行对齐；宁可报错也不悄悄截断。
        csv_path = target / f"{name}_values.csv"
        headers = list(columns.keys())
        lengths = {len(list(values)) for values in columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"source columns for {name} have different lengths: {sorted(lengths)}")
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            # 按列做"拉链"拼成行；_csv_cell 负责把 numpy 标量/数组转成可写文本。
            for row in zip(*(list(values) for values in columns.values())):
                writer.writerow([_csv_cell(cell) for cell in row])
        written["csv"] = str(csv_path)
    if meta is not None:
        # 元数据（单位、变换、类别顺序、样本数等）写成人可读的 UTF-8 JSON。
        meta_path = target / f"{name}_meta.json"
        meta_path.write_text(
            json.dumps(dict(meta), indent=2, ensure_ascii=False, allow_nan=False, default=str),
            encoding="utf-8",
        )
        written["meta"] = str(meta_path)
    return written


def _csv_cell(value: Any) -> Any:
    # numpy 标量（float64/int64 等）先转成 Python 原生类型，csv 才能直接写。
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    # 数组/列表/元组压成"空格分隔的一格"，保证每一行 CSV 的列数固定。
    if isinstance(value, (np.ndarray, list, tuple)):
        return " ".join(_csv_cell(v) for v in value)
    return value


# ---------------------------------------------------------------------------
# figure records
# ---------------------------------------------------------------------------
@dataclass
class FigureRecord:
    """One entry of ``figure_manifest.json`` (traceable figure metadata)."""

    # 标识与定位：图号、标题、所属论文章节、run、作用域、输出目录 tag。
    figure_id: str
    title: str
    manuscript_section: str
    run_id: str
    scope: str
    figure_tag: str
    # 输入溯源：读了哪些文件、每个文件的 SHA256、用到的变量与单位。
    input_paths: list[str] = field(default_factory=list)
    input_sha256: dict[str, str] = field(default_factory=dict)
    variables: list[str] = field(default_factory=list)
    units: dict[str, str] = field(default_factory=dict)
    # 类别顺序固定成 CLASS_NAMES：保证混淆矩阵/柱状图的行列含义每张图一致。
    class_order: list[str] = field(default_factory=lambda: list(CLASS_NAMES))
    # 数据加工说明：过滤了什么、做了什么变换、有没有归一化，逐一记录。
    filters: list[str] = field(default_factory=list)
    transforms: list[str] = field(default_factory=list)
    normalization: list[str] = field(default_factory=list)
    sample_count: dict[str, int] = field(default_factory=dict)
    # 数据状态：ok = 图已真实写出；missing = 输入缺失（见 missing_record）。
    data_status: str = "ok"
    # 输出与复核：落盘路径/字节数与像素尺寸、源数据路径、软件版本、复核结论。
    output_paths: list[str] = field(default_factory=list)
    output_sizes: dict[str, dict[str, Any]] = field(default_factory=dict)
    source_data_paths: list[str] = field(default_factory=list)
    software_versions: dict[str, str] = field(default_factory=dict)
    style_version: str = STYLE_VERSION
    warnings: list[str] = field(default_factory=list)
    scientific_review: str = "pending"
    visual_review: str = "pending"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        # 逐字段摊平成普通 dict：JSON 可序列化，字段顺序与真实 manifest 保持一致。
        return {
            "figure_id": self.figure_id,
            "title": self.title,
            "manuscript_section": self.manuscript_section,
            "run_id": self.run_id,
            "scope": self.scope,
            "figure_tag": self.figure_tag,
            "input_paths": self.input_paths,
            "input_sha256": self.input_sha256,
            "variables": self.variables,
            "units": self.units,
            "class_order": self.class_order,
            "filters": self.filters,
            "transforms": self.transforms,
            "normalization": self.normalization,
            "sample_count": self.sample_count,
            "data_status": self.data_status,
            "output_paths": self.output_paths,
            "output_sizes": self.output_sizes,
            "source_data_paths": self.source_data_paths,
            "software_versions": self.software_versions,
            "style_version": self.style_version,
            "warnings": self.warnings,
            "scientific_review": self.scientific_review,
            "visual_review": self.visual_review,
            "notes": self.notes,
        }


def missing_record(figure_id: str, title: str, manuscript_section: str, *,
                   run_id: str, scope: str, figure_tag: str,
                   reason: str, required: Iterable[str] = ()) -> dict[str, Any]:
    """Record for a figure that cannot be built yet (never a blank placeholder)."""
    # 复用同一个 dataclass，但把 data_status 标成 missing：调用方一眼能分清
    # "画好了" 和 "画不出来"，也不会误以为有图可看。
    record = FigureRecord(
        figure_id=figure_id,
        title=title,
        manuscript_section=manuscript_section,
        run_id=run_id,
        scope=scope,
        figure_tag=figure_tag,
        data_status="missing",
        # required 里每个缺失输入都变成一条 warning，便于报告层逐条列出。
        warnings=[f"missing input: {p}" for p in required],
        notes=reason,
    )
    payload = record.to_dict()
    # 额外补两个键：到底缺哪些输入、为什么画不出来（人类可读的一句话）。
    payload["missing_inputs"] = list(required)
    payload["reason"] = reason
    return payload


def software_versions() -> dict[str, str]:
    """Versions recorded in every figure manifest entry."""
    # 固定记录本包版本、Python 版本与样式版本，先填好一定有值的三项。
    versions = {
        "uavdet": __version__,
        "python": platform.python_version(),
        "style": STYLE_VERSION,
    }
    for name in ("matplotlib", "numpy", "pandas", "PIL"):
        try:
            # 逐个尝试导入并读 __version__：可选依赖没装不该让整张图生成失败。
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            # 导入失败就记 unavailable，而不是抛异常中断整个报告流程。
            versions[name] = "unavailable"
    return versions
