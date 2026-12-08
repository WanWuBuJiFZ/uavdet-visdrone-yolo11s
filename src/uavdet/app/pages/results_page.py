"""实验结果页：选择 run 目录，展示真实阶段状态、指标、图表与缺失产物。

数据来源（只读，全部来自 CLI 写出的 run 目录）
--------------------------------------------
* 阶段状态：``manifest.json`` 里的 ``stages``（``pending/running/complete/…``）；
* 指标数字：``evaluation/metrics.json``，文件里保持 0-1，只有显示时才 ×100
  （本页只在 :func:`format_percent` 里换算这一次）；
* 图表：``figures/<tag>/`` 下真实存在的 PNG 文件；
* 每个“应该有却没有”的产物都会给一条明确的缺失提示——本页绝不画一个可能被误
  当成真实结果的占位符。

主要控件
--------
* 顶部工具栏：实验下拉框、路径输入框、【浏览…】【刷新】【载入】；
* 左栏：run id、scope 徽标、完成度徽标、时间戳、阶段状态表（5 行 × 5 列）、
  验证指标四联、附加指标行、缺失 / 告警提示、产物齐全提示；
* 右栏：可滚动的图表列表（等比缩放后的 PNG 卡片 + ``tag/文件名`` 说明）；
* 底部状态行：与主窗口状态栏同步。

数据流
------
点【刷新】→ :meth:`ResultsPage.refresh_runs` 扫 ``outputs/*`` 填下拉框；
选下拉项或点【载入】→ :meth:`ResultsPage.load_run` → :func:`read_run_summary`
把整个目录读成一个普通 dict（永不抛异常）→ :meth:`ResultsPage._apply_summary`
逐块刷新徽标、阶段表、指标、图表与提示。
本页不涉及 worker 线程：run 目录只有几个 JSON/PNG，直接在主线程读完即可。

口径
----
``smoke`` run 会打橙色 smoke 徽标，避免被读成正式实验；缺指标时显示 ``N/A``
而不是 0。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping
from typing import Any  # 重复导入（历史遗留）：不影响运行，保持原样

from ...types import STAGE_NAMES
from ..widgets import LazyExports
from ..i18n import tr

__all__ = [
    "ResultsPage",
    "PRODUCT_CHECKS",
    "SCOPE_LABELS",
    "format_percent",
    "format_count",
    "read_run_summary",
    "product_rows",
]

#: ``(阶段, run 内相对路径, 中文标签)`` —— GUI 逐个核对的产物清单；
#: 清单里的文件全部存在，界面才会显示“产物齐全”。
PRODUCT_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("audit", "audit/dataset_stats.json", "数据集统计"),
    ("audit", "audit/data_manifest.json", "数据清单"),
    ("train", "train/results.csv", "逐轮训练 CSV"),
    ("train", "train/weights/best.pt", "best.pt 权重"),
    ("evaluation", "evaluation/metrics.json", "验证指标"),
    ("evaluation", "evaluation/per_class.csv", "逐类指标"),
    ("benchmark", "benchmark/summary.json", "测速摘要"),
)

#: scope → 徽标文案；其它取值由调用方拼成 ``scope <值>`` 兜底（见 _apply_summary）。
SCOPE_LABELS = {"formal": "formal 正式", "smoke": "smoke 小样本"}

#: 阶段名 → 中文标签，覆盖 :data:`~uavdet.types.STAGE_NAMES` 里的五个阶段。
STAGE_LABELS = {
    "audit": "数据审计",
    "train": "训练",
    "evaluation": "验证评价",
    "benchmark": "测速",
    "figures": "图表",
}


# ---------------------------------------------------------------------------
# 纯函数辅助（不依赖 Qt，可独立 import / 单测）
# ---------------------------------------------------------------------------
def format_percent(value: Any, digits: int = 3) -> str:
    """把 0-1 的比例格式化成百分比字符串。

    参数:
        value: 原始比例（如 ``0.42992``），也接受字符串数字。
        digits: 百分号后保留的小数位数。

    返回:
        ``'42.992%'`` 这样的字符串；``None``、NaN、无穷大或无法转成数字时返回
        ``'N/A'``（缺指标显示 N/A，绝不显示成 0）。
    """
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    # 本页唯一的百分比换算点：存储的 0-1 比例在这里 ×100（只换算一次）
    return f"{number * 100:.{digits}f}%"


def _format_float(value: Any, digits: int = 2) -> str:
    """把毫秒 / FPS 之类的普通数字格式化成固定小数位。

    参数:
        value: 原始数值（可字符串）。
        digits: 保留的小数位数。

    返回:
        格式化后的字符串；``None`` / NaN / 无法解析时返回 ``'N/A'``。
    """
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    return f"{number:.{digits}f}"


def format_count(value: Any) -> str:
    """把计数格式化成带千分位的整数。

    参数:
        value: 计数值（可字符串）。

    返回:
        如 ``'1,234'``；``None`` 或无法转成整数时返回 ``'N/A'``。
    """
    if value is None:
        return "N/A"
    try:
        return f"{int(value):,}"  # 千分位分隔，读大数字更省力
    except (TypeError, ValueError):
        return "N/A"


def _read_json_safe(path: Path) -> tuple[Any, str | None]:
    """宽容地读一个 JSON 文件，把“读失败”变成返回值而不是异常。

    参数:
        path: 目标 JSON 路径。

    返回:
        ``(数据, 错误说明)``：
        * 文件不存在 → ``(None, None)``（“没有”不算错误，由调用方转成缺失提示）；
        * 解析失败 / 读不动 → ``(None, 中文错误说明)``；
        * 成功 → ``(解析结果, None)``。
    """
    if not path.is_file():
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle), None
    except (json.JSONDecodeError, OSError) as exc:
        return None, tr('{0} 无法解析：{1}').format(path.name, exc)


def figure_files(run_dir: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """列出 run 目录下真实存在的图表 PNG。

    参数:
        run_dir: run 目录（如 ``outputs/formal_001``）。

    返回:
        ``(figure_tags, records)``：前者是按名字排序的标签目录名列表，后者是
        每条形如 ``{"tag", "name", "path"}`` 的记录列表（标签、文件名、完整路径）；
        ``figures/`` 不存在时返回 ``([], [])``。
    """
    root = Path(run_dir) / "figures"
    if not root.is_dir():
        return [], []
    # 一级子目录就是图表标签（默认 v1，可由 config figures.tag 或 --figure-tag 改写）
    tags = sorted((child.name for child in root.iterdir() if child.is_dir()))
    records: list[dict[str, str]] = []
    for tag in tags:
        for png in sorted((root / tag).glob("*.png")):  # 只认 PNG，按文件名排序
            records.append({"tag": tag, "name": png.name, "path": str(png)})
    return tags, records


def product_rows(run_dir: str | Path, manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """把 :data:`PRODUCT_CHECKS` 展开成“每个产物一行”的核对表。

    参数:
        run_dir: run 目录。
        manifest: 已解析的 ``manifest.json``；``None`` 时所有阶段按 ``pending`` 处理。

    返回:
        每行 ``{"stage", "rel", "label", "status", "exists"}``：阶段名、相对路径、
        中文标签、该阶段在 manifest 里的状态、文件是否真的存在。
    """
    base = Path(run_dir)
    stages = dict((manifest or {}).get("stages") or {})
    rows: list[dict[str, Any]] = []
    for stage, rel, label in PRODUCT_CHECKS:
        label = tr(label)  # 标签走翻译，支持中英切换
        # manifest 里查不到该阶段时按 pending 处理，保证状态永远是已知字符串
        status = str((stages.get(stage) or {}).get("status") or "pending")
        exists = (base / rel).is_file()  # 磁盘上的真实情况，与状态分开记录
        rows.append({"stage": stage, "rel": rel, "label": label,
                     "status": status, "exists": exists})
    return rows


def read_run_summary(run_dir: str | Path) -> dict[str, Any]:
    """把一个 run 目录读成“界面够用的普通 dict”（永不抛异常）。

    参数:
        run_dir: run 目录；可以是不存在或残缺的目录。

    返回:
        摘要 dict，键固定，便于界面无条件读取：
        ``run_dir / run_id / ok / scope / created_at / updated_at / stages /
        metrics / benchmark / figure_tags / figures / missing / notes / complete``；
        ``ok=False`` 表示这不是可识别的 run 目录（原因写在 ``notes``），
        ``ok=True`` 时额外带 ``manifest``，并尽量带 ``is_formal_complete`` /
        ``aggregate``。

    副作用:
        只读文件，不写盘、不改目录。
    """
    from ...artifacts import run_summary

    base = Path(run_dir)
    # 先铺一套空值：后面任何一步失败，界面都能按空值渲染而不是崩
    summary: dict[str, Any] = {
        "run_dir": base,
        "run_id": base.name,
        "ok": False,
        "scope": "unknown",
        "created_at": None,
        "updated_at": None,
        "stages": [],
        "metrics": {},
        "benchmark": {},
        "figure_tags": [],
        "figures": [],
        "missing": [],
        "notes": [],
        "complete": False,
    }
    if not base.is_dir():
        summary["notes"].append(tr('目录不存在：{0}').format(base))
        return summary

    # manifest.json 是 run 的“身份证明”：没有它就无法确认阶段状态
    manifest, error = _read_json_safe(base / "manifest.json")
    if not isinstance(manifest, dict):
        summary["notes"].append(
            tr('缺少 manifest.json：这不是本项目生成的实验目录，无法确认阶段状态')
            + (f"（{error}）" if error else "")
        )
        return summary

    # ---- 身份信息：run_id / scope / 时间戳 ----
    summary["ok"] = True
    summary["manifest"] = manifest
    summary["run_id"] = str(manifest.get("run_id") or base.name)
    summary["scope"] = str(manifest.get("scope") or "unknown")
    summary["created_at"] = manifest.get("created_at")
    summary["updated_at"] = manifest.get("updated_at")

    # ---- 阶段状态：固定按 STAGE_NAMES 五个阶段铺行，缺的阶段记 pending ----
    stage_rows: list[dict[str, Any]] = []
    for stage in STAGE_NAMES:
        block = dict((manifest.get("stages") or {}).get(stage) or {})
        stage_rows.append({
            "name": stage,
            "label": tr(STAGE_LABELS.get(stage, stage)),
            "status": str(block.get("status") or "pending"),
            "attempts": int(block.get("attempts") or 0),
            "finished_at": block.get("finished_at"),
            "error": block.get("error"),
            "summary": dict(block.get("summary") or {}),
        })
    summary["stages"] = stage_rows
    statuses = {row["name"]: row["status"] for row in stage_rows}
    # “五阶段完成”必须五个都是 complete（skipped/failed/running 都不算）
    summary["complete"] = all(statuses.get(name) == "complete" for name in STAGE_NAMES)

    # ---- 验证指标（文件里是 0-1 原值，界面显示时才换算成百分比）----
    metrics, metrics_error = _read_json_safe(base / "evaluation" / "metrics.json")
    if isinstance(metrics, dict):
        summary["metrics"] = metrics
    elif metrics_error:
        summary["notes"].append(f"evaluation/{metrics_error}")

    # ---- 测速摘要（mean_ms / p95_ms / fps / effective_device）----
    benchmark, benchmark_error = _read_json_safe(base / "benchmark" / "summary.json")
    if isinstance(benchmark, dict):
        summary["benchmark"] = benchmark
    elif benchmark_error:
        summary["notes"].append(f"benchmark/{benchmark_error}")

    # ---- 图表：只登记磁盘上真实存在的 PNG ----
    tags, figures = figure_files(base)
    summary["figure_tags"] = tags
    summary["figures"] = figures

    # ---- 缺失产物：清单里“该有却没有”的，逐条写明阶段与当前状态 ----
    missing: list[str] = []
    for row in product_rows(base, manifest):
        if row["exists"]:
            continue
        missing.append(
            tr('缺失产物（{0} 阶段当前状态 {1}）：{2} — {3}').format(row['stage'], row['status'], row['rel'], row['label'])
        )
    if not figures:
        # 连一张图都没有：单独提示，避免只说“某阶段没完成”而看不出少了图
        figure_status = statuses.get("figures", "pending")
        missing.append(
            tr('缺失产物（figures 阶段当前状态 {0}）：figures/<tag>/*.png — 尚未生成图表').format(figure_status)
        )
    # 图生成了但被如实记为“缺项”（例如 F11 没有合法 case）时也要提示，否则界面
    # 会显示“0 条缺失提示”，而 figure_manifest.json 里其实记着缺项。
    for tag in tags:
        manifest_block, _error = _read_json_safe(base / "figures" / tag / "figure_manifest.json")
        if not isinstance(manifest_block, dict):
            continue
        for item in manifest_block.get("missing") or []:
            missing.append(
                tr('图表缺项（{0}，status={1}）：{2} — {3}').format(tag, manifest_block.get('status'), item.get('figure_id'), item.get('reason') or 'no reason recorded')
            )
    summary["missing"] = missing

    try:  # 复用 CLI 的聚合逻辑，只用来算“正式实验是否完整”徽标
        aggregate = run_summary(_open_context(base, manifest))
    except Exception as exc:  # noqa: BLE001 - badge is cosmetic, never fatal
        # 聚合失败不影响页面主体：记一条说明，页面继续显示已读到的内容
        summary["notes"].append(tr('无法汇总 run（{0}: {1}）').format(type(exc).__name__, exc))
    else:
        summary["is_formal_complete"] = bool(aggregate.get("is_formal_complete"))
        summary["aggregate"] = aggregate

    return summary


def _open_context(run_dir: Path, manifest: dict[str, Any]) -> Any:
    """为 :func:`uavdet.artifacts.run_summary` 造一个最小可用的运行上下文。

    参数:
        run_dir: run 目录。
        manifest: 已解析的 manifest；提供 run_id / scope / 阶段状态。

    返回:
        :class:`~uavdet.types.RunContext`；``config`` 故意留空，因为聚合只用
        manifest 与目录内容。
    """
    from ...types import RunContext

    return RunContext(
        run_id=str(manifest.get("run_id") or run_dir.name),
        run_dir=run_dir,
        config={},
        scope=str(manifest.get("scope") or "formal"),
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# 页面本体
# ---------------------------------------------------------------------------
# 懒导出：导入本模块时不 import Qt，第一次取 ResultsPage 时才由 _build() 构建类。
_lazy = LazyExports(__name__, lambda: _build()).register("ResultsPage")


def __getattr__(name: str) -> Any:
    """按需构建并返回页面类（PEP 562 的模块级 ``__getattr__``）。

    参数:
        name: 请求的属性名；本模块只注册了 ``ResultsPage``。

    返回:
        构建好的页面类；重复访问命中 :class:`LazyExports` 的缓存。

    异常:
        名字不在注册表里时，由 :meth:`LazyExports.resolve` 抛 ``AttributeError``。
    """
    return _lazy.resolve(name)


def _build() -> dict[str, Any]:
    """导入 Qt 并定义 :class:`ResultsPage`（惰性执行一次）。

    返回:
        ``{"ResultsPage": ResultsPage}``，交给 :class:`LazyExports` 缓存并按名导出。

    副作用:
        首次调用时才 ``import PyQt6``；模块级 import 不会拉起 Qt。
    """
    # Qt 基础类型与控件都在函数内导入，保证“导入本模块”不等于“加载 Qt”。
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (
        QComboBox,
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QPushButton,
        QScrollArea,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    # 同包内的控件：只需要 pixmap_from_file 来加载图表缩略图。
    from .. import widgets

    class ResultsPage(QWidget):
        """实验结果页：某个 run 目录的只读视图。

        参数:
            main_window: 主窗口；本页通过它取配置里的 ``output_root`` 与状态栏。

        副作用:
            构造时扫一次 ``outputs/*`` 填下拉框，但不自动载入任何 run。
        """

        def __init__(self, main_window: Any, parent: QWidget | None = None):
            """建界面并先刷新一次实验列表。

            参数:
                main_window: 主窗口引用（本页只使用、不拥有）。
                parent: Qt 父控件。

            副作用:
                读 ``outputs/`` 目录列表（只读）；不写盘、不起线程。
            """
            super().__init__(parent)
            self.main_window = main_window
            self.summary: dict[str, Any] = {}  # 最近一次载入的 run 摘要
            self._figure_paths: list[Path] = []  # 当前展示的图表文件路径（测试用）
            self.setObjectName("page")  # 供 QSS 选中整页背景
            self._build_ui()
            self.refresh_runs()  # 启动时先列出已有实验，方便直接选

        # -- 构建 --------------------------------------------------------------
        def _build_ui(self) -> None:
            """搭建页面控件树：工具栏 + 左信息栏 / 右图表栏 + 底部状态行。"""
            root = QVBoxLayout(self)
            root.setContentsMargins(16, 12, 16, 12)  # 页面四周留白
            root.setSpacing(10)  # 各卡片之间统一间距

            # ---- 顶部工具栏：实验下拉 + 路径 + 浏览 / 刷新 / 载入 ----
            toolbar = QWidget()
            toolbar.setObjectName("card")
            bar = QHBoxLayout(toolbar)
            bar.setContentsMargins(12, 10, 12, 10)
            bar.setSpacing(8)

            self.run_combo = QComboBox()
            self.run_combo.setMinimumWidth(220)  # 太窄时 run 名会被截断
            # 选中下拉项即载入该 run（内部会用 blockSignals 防止填充时误触发）
            self.run_combo.currentIndexChanged.connect(self._on_combo_changed)
            bar.addWidget(QLabel(tr('实验')))
            bar.addWidget(self.run_combo)

            self.run_path_edit = QLineEdit()
            self.run_path_edit.setPlaceholderText(tr('outputs/<run_id> 目录…'))
            # 在路径框里回车等同点【载入】
            self.run_path_edit.returnPressed.connect(self.load_run)
            bar.addWidget(self.run_path_edit, 1)  # 路径框吃满剩余宽度

            self.browse_button = QPushButton(tr('浏览…'))
            self.browse_button.setProperty("kind", "ghost")
            self.browse_button.clicked.connect(self._choose_dir)  # 点击 → 选 run 目录
            bar.addWidget(self.browse_button)

            self.refresh_button = QPushButton(tr('刷新'))
            self.refresh_button.setProperty("kind", "primary")
            self.refresh_button.clicked.connect(self._refresh_clicked)  # 重扫 outputs/*
            bar.addWidget(self.refresh_button)

            self.load_button = QPushButton(tr('载入'))
            self.load_button.setProperty("kind", "primary")
            self.load_button.clicked.connect(self.load_run)  # 读目录并刷新界面
            bar.addWidget(self.load_button)
            root.addWidget(toolbar)

            # 主体：左信息栏（3 份宽） / 右图表栏（2 份宽）
            content = QWidget()
            content_layout = QHBoxLayout(content)
            content_layout.setContentsMargins(0, 0, 0, 0)
            content_layout.setSpacing(10)

            # ---- 左栏（信息）：run 身份 + 阶段表 + 指标 + 提示 ----
            left = QWidget()
            left.setObjectName("card")
            left_layout = QVBoxLayout(left)
            left_layout.setContentsMargins(12, 10, 12, 10)
            left_layout.setSpacing(8)

            # 身份行：run id 大字 + scope 徽标 + 完成度徽标
            header_row = QHBoxLayout()
            header_row.setSpacing(8)
            self.run_id_label = QLabel(tr('未选择实验'))
            self.run_id_label.setObjectName("metric_value")
            header_row.addWidget(self.run_id_label)
            self.scope_badge = QLabel("scope ?")  # 载入成功后显示 formal / smoke
            self.scope_badge.setProperty("badge", "unknown")
            header_row.addWidget(self.scope_badge)
            self.state_badge = QLabel(tr('状态未知'))  # 五阶段完成 / 存在未完成阶段
            self.state_badge.setProperty("badge", "unknown")
            header_row.addWidget(self.state_badge)
            header_row.addStretch()  # 徽标靠左，不撑满整行
            left_layout.addLayout(header_row)

            self.timestamp_label = QLabel("")  # 创建 / 更新时间，载入后填
            self.timestamp_label.setObjectName("hint_line")
            left_layout.addWidget(self.timestamp_label)

            # 阶段状态表：固定 5 行（对应 STAGE_NAMES）× 5 列
            stages_title = QLabel(tr('阶段状态（来自 manifest.json）'))
            stages_title.setObjectName("card_title")
            left_layout.addWidget(stages_title)
            self.stage_table = QTableWidget(len(STAGE_NAMES), 5)
            self.stage_table.setHorizontalHeaderLabels(
                [tr('阶段'), tr('状态'), tr('尝试'), tr('结束时间'), tr('错误')])
            self.stage_table.verticalHeader().setVisible(False)  # 藏掉行号列
            self.stage_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            self.stage_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
            self.stage_table.setAlternatingRowColors(True)  # 隔行底色，便于横向读
            self.stage_table.setShowGrid(False)  # 用底色分层，不画网格线
            for column in range(5):
                item = self.stage_table.horizontalHeaderItem(column)
                if item is not None:
                    # 表头文字左对齐、垂直居中，与单元格对齐方式一致
                    item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            stage_header = self.stage_table.horizontalHeader()
            stage_header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)  # 默认均分
            # 前两列（阶段 / 状态）按内容自适应，避免中文被截断
            stage_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            stage_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            self.stage_table.setMinimumHeight(170)  # 至少露出五行，否则要滚动
            left_layout.addWidget(self.stage_table)

            # 验证指标四联：文件里是 0-1，显示时统一 ×100（只发生在 format_percent）
            metrics_title = QLabel(tr('验证指标（metrics.json 原值 ×100，仅显示层换算）'))
            metrics_title.setObjectName("card_title")
            left_layout.addWidget(metrics_title)

            metrics_card = QWidget()
            metrics_card.setObjectName("card")
            grid = QGridLayout(metrics_card)
            grid.setContentsMargins(8, 4, 8, 4)
            grid.setHorizontalSpacing(18)
            grid.setVerticalSpacing(2)
            self.metric_labels: dict[str, QLabel] = {}  # 指标键 → 数值标签
            entries = (
                ("map50", "mAP50"), ("map50_95", "mAP50-95"),
                ("precision", "Precision"), ("recall", "Recall"),
            )
            for index, (key, label) in enumerate(entries):
                value_label = QLabel("N/A")  # 未载入 / 缺指标时显示 N/A，而不是 0
                value_label.setObjectName("metric_value")
                caption = QLabel(label)  # 指标名，保持英文缩写不翻译
                caption.setObjectName("metric_label")
                grid.addWidget(value_label, 0, index * 2)  # 上排：数值
                grid.addWidget(caption, 1, index * 2)  # 下排：指标名
                self.metric_labels[key] = value_label
            left_layout.addWidget(metrics_card)

            # 附加指标：评价划分、图片数、评价器、测速摘要等（拼成一行）
            self.extra_metrics_label = QLabel("")
            self.extra_metrics_label.setObjectName("hint_line")
            self.extra_metrics_label.setWordWrap(True)
            left_layout.addWidget(self.extra_metrics_label)

            # 缺失 / 告警提示（有内容才显示）
            self.notice_label = QLabel("")
            self.notice_label.setObjectName("warning_line")
            self.notice_label.setWordWrap(True)
            self.notice_label.setVisible(False)
            left_layout.addWidget(self.notice_label)

            # “产物齐全”提示：与 notice_label 互斥显示
            self.ok_label = QLabel(tr('产物齐全：本 run 的审计 / 训练 / 评价 / 测速产物都存在'))
            self.ok_label.setObjectName("ok_line")
            self.ok_label.setWordWrap(True)
            self.ok_label.setVisible(False)
            left_layout.addWidget(self.ok_label)
            left_layout.addStretch()  # 内容靠上排列
            content_layout.addWidget(left, 3)

            # ---- 右栏：可滚动的图表列表 ----
            right = QWidget()
            right.setObjectName("card")
            right_layout = QVBoxLayout(right)
            right_layout.setContentsMargins(12, 10, 12, 10)
            right_layout.setSpacing(8)
            figures_title = QLabel(tr('已保存图表（figures/<tag>/*.png）'))
            figures_title.setObjectName("card_title")
            right_layout.addWidget(figures_title)

            self.figure_scroll = QScrollArea()
            self.figure_scroll.setWidgetResizable(True)  # 容器随滚动区宽度自适应
            self.figure_container = QWidget()
            self.figure_layout = QVBoxLayout(self.figure_container)
            self.figure_layout.setContentsMargins(4, 4, 4, 4)
            self.figure_layout.setSpacing(8)
            # 最后放一个 stretch 当“尾巴”：清空时保留它，新卡片插在它前面
            self.figure_layout.addStretch()
            self.figure_scroll.setWidget(self.figure_container)
            right_layout.addWidget(self.figure_scroll, 1)  # 滚动区吃满剩余高度

            self.figure_summary = QLabel(tr('尚未载入实验'))  # “共 N 张 PNG，标签：…”
            self.figure_summary.setObjectName("hint_line")
            self.figure_summary.setWordWrap(True)
            right_layout.addWidget(self.figure_summary)
            content_layout.addWidget(right, 2)

            root.addWidget(content, 1)

            # 底部状态行：一句话说明 + 自动换行，错误时由 _set_status 变色
            self.status = QLabel(tr('选择 outputs/<run_id> 目录后点击【载入】'))
            self.status.setObjectName("status_line")
            self.status.setWordWrap(True)
            root.addWidget(self.status)

        # -- 辅助 --------------------------------------------------------------
        def _set_status(self, text: str, error: bool = False) -> None:
            """在页面底部与主窗口状态栏同时显示一句话。

            参数:
                text: 要显示的文本（调用方已 ``tr()`` 翻译）。
                error: True 时给 QSS 打上错误色的标记。

            副作用:
                改完属性必须 unpolish/polish 一次，Qt 才会按新属性重算样式。
            """
            self.status.setText(str(text))
            self.status.setProperty("error", "true" if error else "false")
            style = self.status.style()
            style.unpolish(self.status)  # 先摘掉旧样式
            style.polish(self.status)  # 再按新属性重算
            self.main_window.set_status(str(text), error=error)  # 同步到主窗口状态栏

        def _set_badge(self, label: QLabel, text: str, kind: str) -> None:
            """给徽标换文字与配色（配色由 QSS 的 ``badge`` 属性决定）。

            参数:
                label: 目标徽标标签。
                text: 新文字（调用方已翻译）。
                kind: ``unknown`` / ``formal`` / ``smoke`` / ``complete`` / ``incomplete``。

            副作用:
                改属性后 unpolish/polish，让 Qt 立刻按新的 badge 属性重算样式。
            """
            label.setText(text)
            label.setProperty("badge", kind)
            style = label.style()
            style.unpolish(label)  # 先摘掉旧样式
            style.polish(label)  # 再按新属性重算

        def output_root(self) -> Path:
            """读配置里的 ``project.output_root``；缺配置时退回 ``./outputs``。"""
            config = getattr(self.main_window, "config", {}) or {}
            root = (config.get("project") or {}).get("output_root")
            return Path(root) if root else Path.cwd() / "outputs"

        def refresh_runs(self) -> list[Path]:
            """重新扫描 ``outputs/*`` 并重填实验下拉框（不自动载入任何 run）。

            返回:
                本次发现的 run 目录列表（按 CLI 给出的顺序，通常是最新在前）。

            副作用:
                读写下拉框；填充期间 ``blockSignals(True)``，避免每 addItem 一次就
                触发 ``currentIndexChanged`` 把界面载入到半成品状态。
                目录不可读时只在状态行提示，不抛异常。
            """
            from ...artifacts import list_runs

            self.run_combo.blockSignals(True)  # 填充期间屏蔽选中信号
            self.run_combo.clear()
            self.run_combo.addItem(tr('（选择实验目录）'), "")  # 占位项，data 为空
            directories: list[Path] = []
            try:
                for record in list_runs(self.output_root()):
                    run_dir = Path(str(record.get("run_dir")))
                    directories.append(run_dir)
                    stages = record.get("stages") or {}
                    # “3/5 阶段完成”用来一眼看出这个 run 走到哪一步
                    done = sum(1 for value in stages.values() if value == "complete")
                    scope = record.get("scope") or "?"
                    self.run_combo.addItem(
                        tr('{0} · {1} · {2}/{3} 阶段完成').format(record.get('run_id'), scope, done, len(stages) or len(STAGE_NAMES)),
                        str(run_dir),
                    )
            except OSError as exc:
                self._set_status(tr('无法读取输出目录 {0}: {1}').format(self.output_root(), exc), error=True)
            self.run_combo.blockSignals(False)  # 恢复信号
            if not directories:
                self._set_status(tr('{0} 下还没有实验目录（先运行 CLI 训练/验证）').format(self.output_root()))
            return directories

        def _refresh_clicked(self) -> None:
            """【刷新】按钮：重扫目录并在状态行报告数量。"""
            directories = self.refresh_runs()
            self._set_status(tr('已刷新：发现 {0} 个实验目录').format(len(directories)))

        def _on_combo_changed(self, index: int) -> None:
            """下拉框选中项变化：把该 run 的路径写进输入框并载入。

            参数:
                index: 新选中项的下标；占位项（data 为空）时什么也不做。
            """
            data = self.run_combo.itemData(index)
            if data:
                self.run_path_edit.setText(str(data))
                self.load_run(str(data))

        def _choose_dir(self) -> None:
            """弹目录选择框选一个 run 目录，选中后直接载入。"""
            start = self.run_path_edit.text().strip() or str(self.output_root())
            path = QFileDialog.getExistingDirectory(self, tr('选择实验目录'), start)
            if path:  # 取消时返回空串
                self.run_path_edit.setText(path)
                self.load_run(path)

        # -- 载入 --------------------------------------------------------------
        def capture_state(self) -> dict[str, Any]:
            """收集“切换语言重建界面”时需要带走的状态（只读）。

            返回:
                ``{"run_dir": 输入框里的路径, "loaded": 是否已载入过 run}``；
                只记路径，重建后再读一遍目录，避免跨语言复用旧 dict。
            """
            return {"run_dir": self.run_path_edit.text(), "loaded": bool(self.summary)}

        def restore_state(self, state: Mapping[str, Any]) -> None:
            """把 :meth:`capture_state` 收集的状态灌回重建后的页面。

            参数:
                state: ``capture_state`` 的返回值；没有路径时直接返回。

            副作用:
                会重新读 run 目录（只读）；目录已被删时由 ``read_run_summary``
                转成缺失提示显示。
            """
            run_dir = str(state.get("run_dir") or "").strip()
            if not run_dir:
                return
            self.run_path_edit.setText(run_dir)
            if state.get("loaded"):
                self.load_run(run_dir)  # 之前载入过才重新载入，否则只回填路径

        def load_run(self, run_dir: str | Path | None = None) -> dict[str, Any]:
            """读取 ``run_dir``（缺省用输入框内容）并刷新全部控件。

            参数:
                run_dir: 要载入的目录；``None`` 表示用路径输入框里的文字。

            返回:
                :func:`read_run_summary` 的结果（供测试 / 自动化直接取数）。

            副作用:
                只读文件；会改写路径输入框、阶段表、指标、图表与提示。
            """
            target = run_dir if run_dir is not None else self.run_path_edit.text().strip()
            if not target:
                self._set_status(tr('请先选择或填写实验目录'), error=True)
                return {}
            base = Path(str(target)).expanduser()  # 允许 ~/... 形式的路径
            self.run_path_edit.setText(str(base))  # 规范化后回填，方便用户看清实际路径
            summary = read_run_summary(base)
            self.summary = summary
            self._apply_summary(summary)
            return summary

        def _apply_summary(self, summary: dict[str, Any]) -> None:
            """把一份 run 摘要铺到界面上（徽标 → 阶段表 → 指标 → 图表 → 提示）。

            参数:
                summary: :func:`read_run_summary` 的返回值。

            副作用:
                重建阶段表单元格、改徽标配色、清空并重建图表列表；不写盘。
            """
            # ---- 读不出来（目录不存在 / 没有 manifest）：整体回到空状态 ----
            if not summary.get("ok"):
                self.run_id_label.setText(tr('无法读取实验'))
                self._set_badge(self.scope_badge, "scope ?", "unknown")
                self._set_badge(self.state_badge, tr('状态未知'), "unknown")
                self.timestamp_label.setText("")
                self.stage_table.clearContents()
                for label in self.metric_labels.values():
                    label.setText("N/A")
                self.extra_metrics_label.setText("")
                self._clear_figures()
                # notes 与 missing 合并成一份提示：用户只需要看“哪里不对”
                notices = list(summary.get("notes") or []) + list(summary.get("missing") or [])
                self._show_notices(notices)
                self.ok_label.setVisible(False)
                self.figure_summary.setText(tr('未载入图表'))
                message = notices[0] if notices else tr('无法读取实验目录')
                self._set_status(message, error=True)
                return

            # ---- 身份：run id、scope 徽标、完成度徽标、时间戳 ----
            scope = summary.get("scope", "unknown")
            self.run_id_label.setText(str(summary.get("run_id")))
            # 已知 scope 用中文徽标；未知 scope 兜底显示原文并标成 unknown 配色
            self._set_badge(self.scope_badge, tr(SCOPE_LABELS.get(scope, f"scope {scope}")),
                            scope if scope in SCOPE_LABELS else "unknown")
            if summary.get("complete"):
                self._set_badge(self.state_badge, tr('五阶段完成'), "complete")
            else:
                self._set_badge(self.state_badge, tr('存在未完成阶段'), "incomplete")
            self.timestamp_label.setText(
                tr('创建：{0}    更新：{1}').format(summary.get('created_at') or 'N/A', summary.get('updated_at') or 'N/A')
            )

            # ---- 阶段状态表：每个阶段一行，状态列按状态上色 ----
            rows = list(summary.get("stages") or [])
            self.stage_table.setRowCount(len(rows))
            for row_index, row in enumerate(rows):
                values = (row.get("label", row.get("name")), row.get("status"),
                          str(row.get("attempts", 0)), row.get("finished_at") or "—",
                          row.get("error") or "")
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))  # 表格只显示字符串
                    item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                    status = str(row.get("status"))
                    if column == 1:  # 只给“状态”列上色
                        if status == "complete":
                            item.setForeground(Qt.GlobalColor.green)
                        elif status in ("failed", "interrupted"):
                            item.setForeground(Qt.GlobalColor.red)
                        elif status == "skipped":
                            item.setForeground(Qt.GlobalColor.yellow)
                    self.stage_table.setItem(row_index, column, item)

            # ---- 四个指标：原值 0-1 → 百分比（缺值显示 N/A）----
            metrics = dict(summary.get("metrics") or {})
            for key in ("map50", "map50_95", "precision", "recall"):
                self.metric_labels[key].setText(format_percent(metrics.get(key)))
            extra_bits = []
            if metrics:
                # 有指标：把评价口径一起显示出来，读者才知道数字是怎么来的
                extra_bits.append(tr('评价划分：{0}').format(metrics.get('split') or 'N/A'))
                extra_bits.append(tr('图片数：{0}').format(format_count(metrics.get('num_images'))))
                extra_bits.append(tr('实例数：{0}').format(format_count(metrics.get('num_instances'))))
                extra_bits.append(tr('评价器：{0} {1}').format(metrics.get('evaluator_name') or 'N/A', metrics.get('evaluator_version') or '').strip())
                extra_bits.append(tr('状态：{0}').format(metrics.get('status') or 'N/A'))
                # 推理参数（imgsz / conf / iou / max_det）用英文键名直出，便于对照 JSON
                extra_bits.append(f"imgsz {metrics.get('imgsz', 'N/A')} · "
                                  f"conf {metrics.get('conf', 'N/A')} · "
                                  f"iou {metrics.get('iou_nms', 'N/A')} · "
                                  f"max_det {metrics.get('max_det', 'N/A')}")
                warnings = metrics.get("warnings") or []
                if warnings:
                    extra_bits.append("warnings：" + "；".join(str(w) for w in warnings))
            else:
                # 没有 metrics.json：明确说“显示 N/A，不是 0”，避免被误读成 0 精度
                extra_bits.append(tr('该 run 没有 evaluation/metrics.json，指标显示 N/A（不是 0）'))
            benchmark = dict(summary.get("benchmark") or {})
            if benchmark:
                extra_bits.append(
                    tr('测速：mean {0} ms · p95 {1} ms · FPS {2} · device {3}').format(_format_float(benchmark.get('mean_ms')), _format_float(benchmark.get('p95_ms')), _format_float(benchmark.get('fps')), benchmark.get('effective_device', 'N/A'))
                )
            self.extra_metrics_label.setText("    ".join(extra_bits))  # 四空格分隔片段

            # ---- 提示与图表 ----
            notices = list(summary.get("notes") or []) + list(summary.get("missing") or [])
            self._show_notices(notices)
            self._populate_figures(summary)
            tags = summary.get("figure_tags") or []
            figures = summary.get("figures") or []
            if figures:
                self.figure_summary.setText(
                    tr('共 {0} 张 PNG，标签：{1}').format(len(figures), ', '.join(tags) or tr('无')))
                self._set_status(tr('已载入 {0}：{1} 张图表，{2} 条缺失提示').format(summary.get('run_id'), len(figures), len(notices)))
            else:
                # 有 run 但没有图：说明图表阶段还没跑，并指引看缺失提示
                self.figure_summary.setText(tr('没有已保存的 PNG 图表'))
                self._set_status(tr('已载入 {0}：图表尚未生成').format(summary.get('run_id'))
                                 + (tr('（见下方缺失提示）') if notices else ""))

        def _show_notices(self, notices: list[str]) -> None:
            """显示缺失 / 告警列表；没有提示时改为显示“产物齐全”。

            参数:
                notices: 逐条说明；空列表表示这次没有任何缺失。

            副作用:
                两条提示控件互斥显示，避免同时出现“齐全”和“缺失”自相矛盾。
            """
            text = "\n".join(f"• {item}" for item in notices)  # 每条一行，前面加圆点
            self.notice_label.setText(text)
            self.notice_label.setVisible(bool(notices))
            self.ok_label.setVisible(not notices)  # 没提示才显示“产物齐全”

        # -- 图表 --------------------------------------------------------------
        def _clear_figures(self) -> None:
            """清空图表区：删掉所有卡片，但保留末尾那个 stretch 当尾巴。

            副作用:
                用 ``deleteLater`` 交给事件循环回收控件，避免立即析构。
            """
            self._figure_paths = []
            while self.figure_layout.count() > 1:  # 留最后一项（stretch）
                item = self.figure_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()

        def _populate_figures(self, summary: dict[str, Any]) -> None:
            """按摘要里的图表记录重建右栏卡片列表。

            参数:
                summary: run 摘要；``figures`` 里每条带 ``tag / name / path``。

            副作用:
                先清空旧卡片，再为每张能读到的 PNG 建一个“缩略图 + 说明”卡片；
                读不出来的图静默跳过（缺失提示已经在别处给出）。
            """
            self._clear_figures()
            for record in summary.get("figures") or []:
                path = Path(str(record.get("path")))
                pixmap = widgets.pixmap_from_file(path)
                if pixmap is None:
                    continue  # 图片读不出来（损坏/被删）：跳过，不画半个卡片
                card = QWidget()
                card.setObjectName("figure_card")
                layout = QVBoxLayout(card)
                layout.setContentsMargins(6, 6, 6, 4)
                layout.setSpacing(4)
                image_label = QLabel()
                # 缩放规则：按滚动区宽度留出内边距算目标宽，最大 520 像素；
                # 用 SmoothTransformation 保持可读性，等比缩到目标宽度。
                width = max(220, self.figure_scroll.width() - 40)
                scaled = pixmap.scaledToWidth(min(width, 520),
                                              Qt.TransformationMode.SmoothTransformation)
                image_label.setPixmap(scaled)
                image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                layout.addWidget(image_label)
                caption = QLabel(f"{record.get('tag')} / {record.get('name')}")  # 标签/文件名
                caption.setObjectName("figure_caption")
                layout.addWidget(caption)
                # 插到 stretch 之前：保证卡片总是从顶部往下排
                self.figure_layout.insertWidget(self.figure_layout.count() - 1, card)
                self._figure_paths.append(path)

        # -- 测试 / 自动化接口 --------------------------------------------------
        def missing_notices(self) -> list[str]:
            """返回当前 run 的全部“缺失/告警”提示（note 在前、missing 在后）。"""
            summary = self.summary or {}
            return list(summary.get("notes") or []) + list(summary.get("missing") or [])

        def figure_paths(self) -> list[Path]:
            """返回当前展示的图表文件路径（按界面顺序）。"""
            return list(self._figure_paths)

        def notice_text(self) -> str:
            """返回提示控件的完整文字（供测试断言用）。"""
            return self.notice_label.text()

        # -- 生命周期 ----------------------------------------------------------
        def on_busy_changed(self, busy: bool) -> None:
            """主窗口忙闲变化的对外回调：本页是只读页，按钮始终保持可用。

            参数:
                busy: 主窗口是否正在跑后台任务；本页不据此禁用任何控件。
            """
            for widget in (self.refresh_button, self.load_button, self.browse_button):
                widget.setEnabled(True)

        def on_shutdown(self) -> None:
            """关闭 / 重建界面前调用：只读页面，无需释放资源。"""
            return None

    return {"ResultsPage": ResultsPage}
