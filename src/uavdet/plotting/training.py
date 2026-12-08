"""Training-process report figures (F04-F06).

All three read this run's own ``train/results.csv`` (the Ultralytics epoch log
with the optional leading index column stripped). Nothing here loads a model:
the numbers are exactly the values the training loop recorded.

* F04 ``loss_curves``            — box / cls / dfl panels, train solid, val dashed.
* F05 ``map_curves``             — mAP@0.5 and mAP@0.5:0.95, displayed in percent.
* F06 ``precision_recall_epochs``— Precision and Recall in percent, explicitly
  marked as the native training-log definitions.

The three losses are never summed or compared on one shared axis: each panel has
its own y scale. ``results.csv`` keeps 0-1 metrics; ``to_percent`` is applied
exactly once, at draw time, and ``source_data`` keeps the stored 0-1 values.
"""

# ---------------------------------------------------------------------------
# 中文导读：训练过程三张图（F04 损失曲线 / F05 mAP 曲线 / F06 P-R 曲线）
#
# 三张图都只读本次 run 自己的 train/results.csv（Ultralytics 每 epoch 一行
# 的训练日志），不加载模型、不重新推理，画出来的就是训练循环当时记下的数。
#
# 关键约定：
#   * 三个损失项（box/cls/dfl）互不可比，所以画成 1×3 三个子图，各自一根 y 轴；
#     绝不相加、也不放在同一根轴上比较量级。
#   * results.csv 里的指标是 0-1 小数；展示时用 to_percent 乘 100，而且只乘
#     一次；落盘的 source_data 仍保留 0-1 原值。
#   * 输入文件缺失、缺列、整表无有效行时，返回 data_status="missing" 的记录，
#     写明原因，绝不画一张空白占位图。
# ---------------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ..types import RunContext
from .dataset import finish_figure, figure_settings, missing, prepare_render
from .style import (
    LOSS_COLORS,
    METRIC_COLORS,
    REPORT_COLORS,
    add_panel_label,
    style_axes,
    to_percent,
)

__all__ = ["render"]

# 脚注/次要文字统一用 muted 灰，避免与数据争夺注意力。
_MUTED = REPORT_COLORS["muted"]

# 三张训练过程图（F04-F06）的映射：图号 -> (输出文件名主干, 标题, 论文章节)。
# 这张表是 uavdet.report.FIGURE_META 的副本（那边才是权威定义），复制一份是
# 为了避免循环导入；tests/test_figures.py 会校验两张表始终一致。
#: figure id -> (output basename, title, manuscript section); mirrors
#: ``uavdet.report.FIGURE_META`` without importing it (see plotting.dataset).
FIGURE_META: dict[str, tuple[str, str, str]] = {
    "F04": ("loss_curves", "Training and validation losses", "Training analysis"),
    "F05": ("map_curves", "mAP during training", "Training analysis"),
    "F06": ("precision_recall_epochs", "Precision and recall during training",
            "Training analysis"),
}

# Ultralytics 训练日志的固定文件名：三张图都只读它。
_RESULTS_FILE = "results.csv"

# 每个损失项的三元组：(内部短键, 图例/标题文字, CSV 里 train 的列名)。
# val 列名不写死，按 "val/<短键>_loss" 的规则现场拼出来。
_LOSS_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("box", "Box loss", "train/box_loss"),
    ("cls", "Cls loss", "train/cls_loss"),
    ("dfl", "DFL loss", "train/dfl_loss"),
)

# 指标短键 -> results.csv 里的原始列名（(B) 表示"检测框 box"口径）。
_METRIC_COLUMNS: dict[str, str] = {
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
}


# ---------------------------------------------------------------------------
# results.csv
# ---------------------------------------------------------------------------
def _load_results(path: Path) -> tuple[Any, list[str]]:
    """Read ``results.csv``, normalise the header and drop empty metric rows."""
    import pandas as pd

    frame = pd.read_csv(path)
    # 去掉列名两侧空白：不同版本导出的 CSV 表头可能带额外空格。
    frame.columns = [str(column).strip() for column in frame.columns]
    # 丢掉 pandas 写文件时留下的空索引列（Unnamed: 0），它不是任何指标。
    frame = frame.loc[:, [column for column in frame.columns
                          if not column.lower().startswith("unnamed")]]
    warnings: list[str] = []
    if "epoch" not in frame.columns:
        # 没有 epoch 就没有横轴，这份日志不可用，直接抛错交给调用方降级。
        raise ValueError("results.csv has no 'epoch' column")
    # 非数字一律转成 NaN（errors="coerce"，不抛错），留给后面统一剔除。
    frame["epoch"] = pd.to_numeric(frame["epoch"], errors="coerce")
    numeric = [column for column in frame.columns if column != "epoch"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    # 只要某行有一个指标缺失/非数字，就整行不画：不允许半个 epoch 落一个点。
    incomplete = frame[numeric].isna().any(axis=1)
    if bool(incomplete.any()):
        dropped = frame.loc[incomplete, "epoch"].tolist()
        # 把被丢弃的 epoch 编号记进 warnings，随图记录一起落盘保证可追溯。
        warnings.append(
            f"{len(dropped)} epoch row(s) with missing or non-numeric values were not "
            f"plotted (epochs {dropped[:5]}{'…' if len(dropped) > 5 else ''})"
        )
        frame = frame.loc[~incomplete]
    # 按 epoch 升序排列（mergesort 稳定），保证折线按时间顺序连线。
    frame = frame.dropna(subset=["epoch"]).sort_values("epoch", kind="mergesort")
    if frame.empty:
        raise ValueError("results.csv has no complete epoch rows to plot")
    # 重置索引：后续 to_numpy() 取到的就是排序后连续的序列。
    return frame.reset_index(drop=True), warnings


def _columns_present(frame: Any, columns: Sequence[str]) -> list[str]:
    # 只保留 frame 里真实存在的列，顺序沿用调用方给的顺序。
    return [column for column in columns if column in frame.columns]


def _missing_columns(run: RunContext, out_dir: Path, figure_id: str,
                     path: Path, columns: Sequence[str]) -> dict[str, Any]:
    # 缺列时统一走 missing()，生成 data_status="missing" 的记录并写明缺哪几列。
    return missing(
        run, out_dir, figure_id, FIGURE_META[figure_id],
        reason=(f"{_RESULTS_FILE} does not contain the required column(s): "
                f"{', '.join(columns)}"),
        required=[path],
    )


# ---------------------------------------------------------------------------
# F04 — loss curves
# ---------------------------------------------------------------------------
def _loss_curves(run: RunContext, out_dir: Path) -> dict[str, Any]:
    figure_id = "F04"
    path = run.train_dir / _RESULTS_FILE
    if not path.is_file():
        # 没有训练日志：记录缺失原因，绝不凭记忆合成一条假曲线。
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="this run has no train/results.csv, so no loss curve can be "
                              "drawn (a figure is never synthesised from memory)",
                       required=[path])
    try:
        frame, warnings = _load_results(path)
    except (ValueError, OSError) as exc:
        # 文件损坏或读不了：同样降级为 missing，把异常信息写进 reason。
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"train/results.csv is unusable: {exc}", required=[path])

    required = [train for _key, _label, train in _LOSS_COLUMNS]
    required += [f"val/{key}_loss" for key, _label, _train in _LOSS_COLUMNS]
    # 逐个核对 train 与 val 两套 loss 列是否齐全。
    absent = [column for column in required if column not in frame.columns]
    if absent:
        # 缺列就不画半张图，直接返回"缺列"记录。
        return _missing_columns(run, out_dir, figure_id, path, absent)

    settings = figure_settings(run)
    import matplotlib.pyplot as plt

    width = settings["width"]
    # 1×3 子图；高度按宽度比例算（0.36×宽），保证整图比例稳定、不随配置跑形。
    fig, axes = plt.subplots(1, 3, figsize=(width, width * 0.36), layout="constrained")
    epochs = frame["epoch"].to_numpy(dtype=float)
    for ax, tag, (key, label, train_column) in zip(axes, "abc", _LOSS_COLUMNS):
        colour = LOSS_COLORS[key]
        # 训练损失：同色实线；验证损失：同色虚线 —— 靠线型而不仅靠颜色区分。
        ax.plot(epochs, frame[train_column].to_numpy(dtype=float), color=colour,
                linestyle="-", linewidth=1.8, label="train")
        ax.plot(epochs, frame[f"val/{key}_loss"].to_numpy(dtype=float), color=colour,
                linestyle="--", linewidth=1.8, label="val")
        # 统一坐标轴外观：横轴 Epoch、纵轴 Loss、标题用该损失项名字。
        style_axes(ax, xlabel="Epoch", ylabel="Loss", title=label)
        # 图例去边框、放右上角；加长句柄，让实线/虚线的差别一眼看得出。
        ax.legend(fontsize=8, frameon=False, loc="upper right", handlelength=2.6)
        # 子图编号 (a)/(b)/(c) 钉在轴左上方固定位置。
        add_panel_label(ax, tag, x=-0.20, y=1.04)
    # 整图脚注：说明三个面板各用各的 y 轴，不能把三个 loss 相加或横向比大小。
    fig.supxlabel(
        "Each panel keeps its own y scale: the three losses are different quantities and "
        "are neither summed nor compared on a shared axis.",
        fontsize=8, color=_MUTED,
    )

    # 溯源数组：npz 里同时存 epoch 与 train/val 六个序列，便于复算或二次画图。
    arrays: dict[str, Any] = {"epoch": epochs}
    for key, _label, train_column in _LOSS_COLUMNS:
        arrays[f"train_{key}_loss"] = frame[train_column].to_numpy(dtype=float)
        arrays[f"val_{key}_loss"] = frame[f"val/{key}_loss"].to_numpy(dtype=float)
    # 同样的数字再转成 Python list，写成人类可读的 CSV。
    columns = {"epoch": epochs.tolist()}
    for key, _label, train_column in _LOSS_COLUMNS:
        columns[f"train_{key}_loss"] = frame[train_column].tolist()
        columns[f"val_{key}_loss"] = frame[f"val/{key}_loss"].tolist()

    # 图注：向读者交代数据来源与"分面板"的原因。
    notes = (
        "Training (solid) and validation (dashed) box, classification and DFL losses "
        "recorded once per epoch in this run's results.csv. Box, cls and DFL are "
        "different loss terms, so they are shown in separate panels with separate scales."
    )
    # finish_figure 负责存图 + 写 source_data + 返回 ok 记录（失败会抛异常）。
    return finish_figure(
        fig, run, out_dir, figure_id, FIGURE_META[figure_id],
        input_paths=[path],
        source_data={
            "arrays": arrays,
            "columns": columns,
            "meta": {
                # 单位、线型约定、颜色、是否做过数值变换，全部写进 meta 供核对。
                "units": {"epoch": "epoch index (1-based as logged)", "loss": "native loss value"},
                "reference_lines": {"train": "solid", "val": "dashed"},
                "loss_colors": {key: LOSS_COLORS[key] for key, _l, _c in _LOSS_COLUMNS},
                "transform": "none (raw logged loss values)",
            },
        },
        variables=["epoch", "train_box_loss", "val_box_loss", "train_cls_loss",
                   "val_cls_loss", "train_dfl_loss", "val_dfl_loss"],
        units={"epoch": "epoch index", "loss": "native loss value"},
        filters=["rows with non-numeric values dropped (reported in warnings)"],
        transforms=["none"],
        normalization=["none (raw logged losses)"],
        sample_count={"epochs": int(epochs.size),
                      "train_series": int(len(_LOSS_COLUMNS)),
                      "val_series": int(len(_LOSS_COLUMNS))},
        notes=notes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# F05 — mAP curves
# ---------------------------------------------------------------------------
def _map_curves(run: RunContext, out_dir: Path) -> dict[str, Any]:
    figure_id = "F05"
    path = run.train_dir / _RESULTS_FILE
    if not path.is_file():
        # 没有训练日志：给出缺失原因，mAP 曲线无法凭空生成。
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="this run has no train/results.csv, so no mAP curve can be drawn",
                       required=[path])
    try:
        frame, warnings = _load_results(path)
    except (ValueError, OSError) as exc:
        # 日志不可用：降级为 missing，并带上具体异常文本。
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"train/results.csv is unusable: {exc}", required=[path])

    # 两条 mAP 曲线：(短键, CSV 列名, 图例文字)。
    series = (("map50", _METRIC_COLUMNS["map50"], "mAP@0.5"),
              ("map50_95", _METRIC_COLUMNS["map50_95"], "mAP@0.5:0.95"))
    # 两列缺任何一列都不画：单条曲线容易被误读成"完整对比"。
    absent = [column for _key, column, _label in series if column not in frame.columns]
    if absent:
        return _missing_columns(run, out_dir, figure_id, path, absent)

    settings = figure_settings(run)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    width = settings["width"]
    # 单面板：高度 = 0.55×宽，横宽纵矮，适合展示随时间变化的曲线。
    fig, ax = plt.subplots(figsize=(width, width * 0.55), layout="constrained")
    epochs = frame["epoch"].to_numpy(dtype=float)
    arrays: dict[str, Any] = {"epoch": epochs}
    columns: dict[str, Any] = {"epoch": epochs.tolist()}
    for key, column, label in series:
        stored = frame[column].to_numpy(dtype=float)
        # 0-1 原值与乘 100 后的展示值都存进 source_data，读者可逐列对照。
        arrays[f"{key}_0to1"] = stored
        arrays[f"{key}_percent"] = to_percent(stored)
        columns[f"{key}_0to1"] = stored.tolist()
        columns[f"{key}_percent"] = to_percent(stored).tolist()
        # 只在这里乘一次 100：绘图用百分比，落盘仍保留 0-1（见 to_percent 注释）。
        ax.plot(epochs, to_percent(stored), color=METRIC_COLORS[key], linewidth=1.8,
                linestyle="-", label=label)
    # 纵轴写 "mAP (%)"，与乘 100 后的刻度值保持一致。
    style_axes(ax, xlabel="Epoch", ylabel="mAP (%)", title="mAP during training")
    # y 轴从 0 起：mAP 是比例量，截断纵轴会夸大提升幅度。
    ax.set_ylim(bottom=0.0)
    # 横轴只标整数 epoch，最多约 6 个刻度，避免出现 2.5 epoch 这种无意义刻度。
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    # 图例去边框、放右下角（曲线通常从下往上走，右下角最空）。
    ax.legend(fontsize=8, frameon=False, loc="lower right", handlelength=2.6)
    # 脚注说明"显示值 = 存储值×100 只做一次"，并说明源数据两种都存。
    fig.supxlabel(
        "Stored mAP values are fractions (0-1) and are multiplied by 100 once for "
        "display; the source data keeps both the stored and the displayed values.",
        fontsize=8, color=_MUTED,
    )

    # 图注：强调这是本次训练日志里的验证测量值，结论不外推到其它 run。
    notes = (
        "Per-epoch mAP@0.5 and mAP@0.5:0.95 from this run's own training log, shown in "
        "percent. The curve describes the validation measurements taken during that "
        "training run and nothing beyond it."
    )
    return finish_figure(
        fig, run, out_dir, figure_id, FIGURE_META[figure_id],
        input_paths=[path],
        source_data={
            "arrays": arrays,
            "columns": columns,
            "meta": {
                # 单位表里同时登记 0-1 与 % 两种量纲，避免读者混淆列的含义。
                "units": {"epoch": "epoch index", "map50_0to1": "fraction 0-1",
                          "map50_percent": "percent (0-100)",
                          "map50_95_0to1": "fraction 0-1",
                          "map50_95_percent": "percent (0-100)"},
                "display_transform": "percent = stored_fraction * 100, applied once at draw time",
                "metric_colors": {"map50": METRIC_COLORS["map50"],
                                  "map50_95": METRIC_COLORS["map50_95"]},
            },
        },
        variables=["epoch", "map50", "map50_95"],
        units={"epoch": "epoch index", "map": "percent (0-100) for display; stored 0-1"},
        filters=["rows with non-numeric values dropped (reported in warnings)"],
        transforms=["percent = fraction * 100 (once, display only)"],
        normalization=["none"],
        sample_count={"epochs": int(epochs.size)},
        notes=notes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# F06 — precision / recall per epoch
# ---------------------------------------------------------------------------
def _precision_recall_epochs(run: RunContext, out_dir: Path) -> dict[str, Any]:
    figure_id = "F06"
    path = run.train_dir / _RESULTS_FILE
    if not path.is_file():
        # 没有训练日志：P/R 曲线同样无法生成，返回缺失记录。
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="this run has no train/results.csv, so no precision/recall "
                              "curve can be drawn",
                       required=[path])
    try:
        frame, warnings = _load_results(path)
    except (ValueError, OSError) as exc:
        # 日志不可用：降级为 missing，reason 里保留原始异常信息。
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"train/results.csv is unusable: {exc}", required=[path])

    # 两条曲线：(短键, CSV 列名, 图例文字)。
    series = (("precision", _METRIC_COLUMNS["precision"], "Precision"),
              ("recall", _METRIC_COLUMNS["recall"], "Recall"))
    # Precision 与 Recall 必须成对出现，缺一列就不画（单条会失去参照意义）。
    absent = [column for _key, column, _label in series if column not in frame.columns]
    if absent:
        return _missing_columns(run, out_dir, figure_id, path, absent)

    settings = figure_settings(run)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    width = settings["width"]
    # 单面板，比例与 F05 一致，保证同一章节里两张图高度相同。
    fig, ax = plt.subplots(figsize=(width, width * 0.55), layout="constrained")
    epochs = frame["epoch"].to_numpy(dtype=float)
    arrays: dict[str, Any] = {"epoch": epochs}
    columns: dict[str, Any] = {"epoch": epochs.tolist()}
    for key, column, label in series:
        stored = frame[column].to_numpy(dtype=float)
        # 0-1 原值与 % 展示值都进 source_data，便于核对"只乘了一次 100"。
        arrays[f"{key}_0to1"] = stored
        arrays[f"{key}_percent"] = to_percent(stored)
        columns[f"{key}_0to1"] = stored.tolist()
        columns[f"{key}_percent"] = to_percent(stored).tolist()
        # 绘图用百分比；颜色由 METRIC_COLORS 决定（Precision 橙、Recall 朱红）。
        ax.plot(epochs, to_percent(stored), color=METRIC_COLORS[key], linewidth=1.8,
                linestyle="-", label=label)
    # 纵轴只写 "(%)"：两条曲线共用百分比量纲，标题已经说明是 P/R。
    style_axes(ax, xlabel="Epoch", ylabel="(%)", title="Precision and recall during training")
    # y 轴从 0 起，避免截断放大波动。
    ax.set_ylim(bottom=0.0)
    # 横轴只标整数 epoch，与 F05 的刻度策略保持一致。
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.legend(fontsize=8, frameon=False, loc="lower right", handlelength=2.6)
    # 脚注交代指标定义（原生训练日志口径）与百分比换算只做一次。
    fig.supxlabel(
        "Native Ultralytics training-log definitions (metrics/precision(B) and "
        "metrics/recall(B) at the validator's operating point); percent = stored "
        "fraction * 100, applied once.",
        fontsize=8, color=_MUTED,
    )

    # 图注：明确这是训练期验证器给出的口径，不是对已存预测重算的结果。
    notes = (
        "Per-epoch Precision and Recall exactly as recorded in this run's training log, "
        "in percent. These are the native training-time validator definitions, not a "
        "fixed-confidence re-matching of the saved predictions."
    )
    return finish_figure(
        fig, run, out_dir, figure_id, FIGURE_META[figure_id],
        input_paths=[path],
        source_data={
            "arrays": arrays,
            "columns": columns,
            "meta": {
                # 量纲、换算方式、指标定义来源、颜色，全部登记，方便他人复现这张图。
                "units": {"epoch": "epoch index", "precision_0to1": "fraction 0-1",
                          "precision_percent": "percent (0-100)",
                          "recall_0to1": "fraction 0-1",
                          "recall_percent": "percent (0-100)"},
                "display_transform": "percent = stored_fraction * 100, applied once at draw time",
                "definition": "native training-log metrics/precision(B) and metrics/recall(B)",
                "metric_colors": {"precision": METRIC_COLORS["precision"],
                                  "recall": METRIC_COLORS["recall"]},
            },
        },
        variables=["epoch", "precision", "recall"],
        units={"epoch": "epoch index", "precision": "percent (0-100)",
               "recall": "percent (0-100)"},
        filters=["rows with non-numeric values dropped (reported in warnings)"],
        transforms=["percent = fraction * 100 (once, display only)"],
        normalization=["none"],
        sample_count={"epochs": int(epochs.size)},
        notes=notes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def render(run: RunContext, out_dir: str | Path) -> list[dict]:
    """Render F04-F06 into ``out_dir`` and return one record per figure."""
    # prepare_render 先套用报告样式并建好输出目录，返回 (设置, 目标目录)。
    _, target = prepare_render(run, out_dir)
    # 按固定顺序生成三张图；每张各自返回一条记录（ok 或 missing）。
    return [
        _loss_curves(run, target),
        _map_curves(run, target),
        _precision_recall_epochs(run, target),
    ]
