"""Evaluation report figures (F07-F10).

Inputs are the saved evaluation products of *this* run:

* ``evaluation/per_class.csv`` — per-class AP (F07).
* ``evaluation/confusion_matrix.npz`` + ``confusion_meta.json`` — F08.
* ``evaluation/curves.npz`` + ``curves_meta.json`` — PR and F1-confidence (F09/F10).

Nothing is inferred: AP values are never reconstructed from the confusion matrix,
and PR/F1 curves are only ever the stored native arrays. Classes without ground
truth are drawn as an explicit ``N/A`` marker, never as a zero bar. Percent
conversion happens once, at draw time, with
:func:`uavdet.plotting.style.to_percent`; ``source_data`` keeps the 0-1 values.
"""

# 模块职责（中文导读）——评测报告四张图：
#   * F07 per_class_ap     — 每类 AP@0.5 与 AP@0.5:0.95（读 evaluation/per_class.csv）
#   * F08 confusion_matrix — 原始计数 + 按 GT 行归一化（读 confusion_matrix.npz）
#   * F09 pr_curve         — 每类 PR 曲线与均值行（读 curves.npz 的原生数组）
#   * F10 f1_confidence    — F1 随置信度阈值变化（同一份 curves.npz）
# 原则：AP 绝不从混淆矩阵反推，曲线绝不插值或平滑；无 GT 的类别显式标 N/A，而非画 0 柱。
# 百分比只在绘图时换算一次，source_data 里始终保留 0-1 原始值。
# 中文只写在 # 注释里；模块 docstring 与所有字符串保持英文（有测试检查）。
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..artifacts import read_json
from ..types import CLASS_NAMES, NUM_CLASSES, RunContext
from .dataset import finish_figure, figure_settings, missing, prepare_render
from .style import (
    CLASS_COLORS,
    LINE_STYLES,
    METRIC_COLORS,
    REPORT_COLORS,
    add_panel_label,
    style_axes,
    to_percent,
)

__all__ = ["render"]

_MUTED = REPORT_COLORS["muted"]
_TEXT = REPORT_COLORS["text"]

#: figure id -> (output basename, title, manuscript section); mirrors
#: ``uavdet.report.FIGURE_META`` without importing it (see plotting.dataset).
FIGURE_META: dict[str, tuple[str, str, str]] = {
    "F07": ("per_class_ap", "Per-class AP@0.5 and AP@0.5:0.95", "Results"),
    "F08": ("confusion_matrix", "Confusion matrix (counts and GT-normalised)", "Results"),
    "F09": ("pr_curve", "Precision-recall curves", "Results"),
    "F10": ("f1_confidence", "F1 versus confidence", "Results"),
}

_PER_CLASS_FILE = "per_class.csv"
_CURVES_FILE = "curves.npz"
_CURVES_META_FILE = "curves_meta.json"
_CONFUSION_FILE = "confusion_matrix.npz"
_CONFUSION_META_FILE = "confusion_meta.json"

_NA_TOKENS = {"", "n/a", "na", "nan", "none", "null", "-"}


# ---------------------------------------------------------------------------
# small parsing helpers
# ---------------------------------------------------------------------------
def _optional_float(text: Any) -> float | None:
    """Parse a CSV cell that may legitimately be ``N/A`` (returns ``None``)."""
    # 空单元格直接当缺失
    if text is None:
        return None
    # 先去首尾空白，避免 N/A 后面带空格这类写法漏判
    value = str(text).strip()
    # 命中 N/A 词表（大小写不敏感）即视为缺失
    if value.lower() in _NA_TOKENS:
        return None
    # 解析失败一律返回 None，绝不把脏单元格当 0
    try:
        parsed = float(value)
    except ValueError:
        return None
    # 非有限值（nan/inf）同样视为缺失
    return parsed if np.isfinite(parsed) else None


def _numerical_column(frame: Any, column: str) -> np.ndarray:
    # 整列转 float：缺失单元格变成 NaN，交给后面的 valid 掩码处理
    return np.asarray([_optional_float(v) for v in frame[column].tolist()], dtype=float)


# ---------------------------------------------------------------------------
# F07 — per-class AP
# ---------------------------------------------------------------------------
def _per_class_ap(run: RunContext, out_dir: Path) -> dict[str, Any]:
    figure_id = "F07"
    # F07 的唯一输入是 per_class.csv；文件缺失就直接写缺失记录
    path = run.evaluation_dir / _PER_CLASS_FILE
    if not path.is_file():
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="no evaluation/per_class.csv, so per-class AP is not available "
                              "(AP is never inferred from other products)",
                       required=[path])
    # pandas 延迟导入：环境里没有 pandas 时其它图仍可渲染
    import pandas as pd

    try:
        # keep_default_na=False + dtype=str：保留 N/A 等原始文本，缺失判定由本模块负责
        frame = pd.read_csv(path, keep_default_na=False, dtype=str)
        # 列名去掉首尾空白，容忍手工编辑过的 CSV
        frame.columns = [str(column).strip() for column in frame.columns]
    except (OSError, ValueError) as exc:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"evaluation/per_class.csv is unreadable: {exc}", required=[path])
    # 画图最少需要这些列
    needed = ["class_id", "class_name", "num_gt", "ap50", "ap50_95"]
    # 缺列就退化为缺失记录，不做任何猜测性补列
    absent = [column for column in needed if column not in frame.columns]
    if absent:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"per_class.csv lacks the column(s): {', '.join(absent)}",
                       required=[path])

    # class_id -> 该类的解析结果；按固定类序保证 0-9 都有一行
    rows: dict[int, dict[str, Any]] = {}
    warnings: list[str] = []
    # 逐行解析：解析不了的行只记警告并跳过，不影响其它类
    for _index, row in frame.iterrows():
        raw_id = _optional_float(row["class_id"])
        if raw_id is None or int(raw_id) != raw_id:
            warnings.append(f"row with an unparsable class_id skipped: {dict(row)}")
            continue
        # 把 class_id 转成 int（上一行已确认它是整数值）
        class_id = int(raw_id)
        # 类号必须落在固定的 0-9 类序内，否则无法对应到任何类别
        if not 0 <= class_id < NUM_CLASSES:
            warnings.append(f"class_id {class_id} outside the fixed 0-9 order skipped")
            continue
        # AP 与 GT 数都按“可能缺失”解析
        ap50 = _optional_float(row["ap50"])
        ap50_95 = _optional_float(row["ap50_95"])
        num_gt = _optional_float(row["num_gt"])
        # 类名缺失时用固定类名表兜底
        name = str(row["class_name"]).strip() or CLASS_NAMES[class_id]
        # 只有两个 AP 都解析成功才算有效行
        valid = ap50 is not None and ap50_95 is not None
        # num_gt=0 却有数值 AP，说明产物自相矛盾：按无 GT 处理，展示为 N/A
        if num_gt is not None and int(num_gt) == 0 and valid:
            # a class with no ground truth has no computable AP: never plot a bar
            warnings.append(
                f"class {class_id} ({name}) has num_gt=0 but numeric AP values; shown as N/A")
            valid = False
        # 记录该类的展示数据（无效类的 AP 只是占位值）
        rows[class_id] = {
            "class_name": name,
            "num_gt": int(num_gt) if num_gt is not None else 0,
            "ap50": ap50,
            "ap50_95": ap50_95,
            "valid": valid,
        }
    if not rows:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="per_class.csv has no usable class rows", required=[path])
    # CSV 里缺席的类别补成 N/A 行：类序完整、位置不错位，也不静默删类
    for class_id in range(NUM_CLASSES):
        if class_id not in rows:
            rows[class_id] = {"class_name": CLASS_NAMES[class_id], "num_gt": 0,
                              "ap50": None, "ap50_95": None, "valid": False}
            warnings.append(f"class {class_id} is absent from per_class.csv; shown as N/A")

    # 统一成按固定类序排列的数组，画图只按数组索引取值
    class_ids = np.arange(NUM_CLASSES, dtype=np.int64)
    names = [rows[class_id]["class_name"] for class_id in class_ids]
    # valid 是“有 GT 且有 AP”的掩码，数值数组必须与它一起读
    valid = np.asarray([bool(rows[class_id]["valid"]) for class_id in class_ids], dtype=bool)
    num_gt = np.asarray([int(rows[class_id]["num_gt"]) for class_id in class_ids], dtype=np.int64)
    # 无效类的 AP 填 0.0 只是占位，靠 valid 掩码区分，不能单独使用
    ap50 = np.asarray([rows[class_id]["ap50"] if valid[i] else 0.0
                       for i, class_id in enumerate(class_ids)], dtype=float)
    ap50_95 = np.asarray([rows[class_id]["ap50_95"] if valid[i] else 0.0
                          for i, class_id in enumerate(class_ids)], dtype=float)

    settings = figure_settings(run)
    import matplotlib.pyplot as plt

    width = settings["width"]
    # 横向条形图：每个类一行，自上而下按固定类序
    fig, ax = plt.subplots(figsize=(width, width * 0.60), layout="constrained")
    positions = np.arange(NUM_CLASSES, dtype=float)
    # 每类两根柱的高度
    height = 0.38
    # 逐类画：无 GT 的类不画柱，只在右侧写 N/A
    for index, class_id in enumerate(class_ids):
        if not valid[index]:
            # N/A 文字放在 x=1 处，避免压住 y 轴标签
            ax.text(1.0, positions[index], "N/A", fontsize=8, color=_MUTED,
                    va="center", ha="left")
            continue
        # AP@0.5 画在该行上半部
        ax.barh(positions[index] + height / 2, to_percent(ap50[index]), height=height,
                color=METRIC_COLORS["map50"])
        # AP@0.5:0.95 画在该行下半部
        ax.barh(positions[index] - height / 2, to_percent(ap50_95[index]), height=height,
                color=METRIC_COLORS["map50_95"])
        # 真正的 0% AP 是有效数据：柱长为 0 看不见，用文字 0 标出来
        if ap50[index] == 0.0 and ap50_95[index] == 0.0:
            # a real 0 % AP is data, not a missing value: mark it instead of hiding it
            ax.text(1.0, positions[index], "0", fontsize=8, color=_MUTED,
                    va="center", ha="left")
    # y 轴刻度位置与标签都用类名
    ax.set_yticks(positions)
    ax.set_yticklabels([f"{name}" for name in names])
    # 翻转 y 轴，让 0 类排在最上面（符合表格阅读习惯）
    ax.invert_yaxis()
    # x 轴固定 0-100%，不自动缩放，避免视觉夸大差异
    ax.set_xlim(0.0, 100.0)
    style_axes(ax, xlabel="Average precision (%)",
               title="Per-class AP@0.5 and AP@0.5:0.95")
    # 图例手工列出四种含义：两种 AP 色块 + N/A 与 0% 两个文字标记
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=METRIC_COLORS["map50"], label="AP@0.5"),
        plt.Rectangle((0, 0), 1, 1, color=METRIC_COLORS["map50_95"], label="AP@0.5:0.95"),
        plt.Line2D([], [], linestyle="none", marker="$N/A$", color=_MUTED,
                   markersize=8, label="no ground truth (N/A)"),
        plt.Line2D([], [], linestyle="none", marker="$0$", color=_MUTED,
                   markersize=8, label="AP is 0 %"),
    ]
    # 图例放右下角，避开条形
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="lower right",
              handlelength=1.8, labelspacing=0.4)
    # 脚注：无 GT 标 N/A 而非 0 柱；AP 存 0-1、显示为百分比
    fig.supxlabel(
        "Classes without ground truth are marked N/A and are not drawn as zero bars; "
        "AP values are stored 0-1 and shown as percent.",
        fontsize=8, color=_MUTED,
    )

    na_classes = [names[i] for i in range(NUM_CLASSES) if not valid[i]]
    notes = (
        f"Per-class AP@0.5 and AP@0.5:0.95 for the {int(valid.sum())} classes that have "
        f"ground truth in this validation set; classes whose AP is exactly 0 % are marked 0"
        + (f"; {', '.join(na_classes)} has/have no GT and is marked N/A." if na_classes else ".")
    )
    return finish_figure(
        fig, run, out_dir, figure_id, FIGURE_META[figure_id],
        input_paths=[path],
        source_data={
            "arrays": {
                "class_id": class_ids,
                "num_gt": num_gt,
                "ap50_0to1": ap50,
                "ap50_95_0to1": ap50_95,
                "valid_mask": valid,
                "ap50_percent": to_percent(ap50),
                "ap50_95_percent": to_percent(ap50_95),
            },
            "columns": {
                "class_id": class_ids.tolist(),
                "class_name": names,
                "num_gt": num_gt.tolist(),
                "ap50_0to1": [("N/A" if not valid[i] else float(ap50[i]))
                              for i in range(NUM_CLASSES)],
                "ap50_95_0to1": [("N/A" if not valid[i] else float(ap50_95[i]))
                                 for i in range(NUM_CLASSES)],
                "valid": [bool(value) for value in valid],
            },
            "meta": {
                "units": {"ap": "fraction 0-1 (displayed percent)", "num_gt": "count"},
                "na_handling": "classes without GT are masked in valid_mask and written as "
                               "'N/A' in the CSV; the numeric arrays are 0-filled placeholders "
                               "and must always be read together with valid_mask",
                "na_classes": na_classes,
                "class_order": names,
                "display_transform": "percent = stored_fraction * 100, applied once",
            },
        },
        variables=["class_id", "class_name", "num_gt", "ap50", "ap50_95"],
        units={"ap50": "fraction 0-1 (percent on the axis)", "ap50_95": "fraction 0-1",
               "num_gt": "count"},
        filters=["class_id ordered 0-9 (fixed VisDrone DET order)",
                 "classes without GT kept as N/A rows, not dropped and not zeroed"],
        transforms=["percent = fraction * 100 (once, display only)"],
        normalization=["none (AP values as stored by the evaluator)"],
        sample_count={
            "classes": NUM_CLASSES,
            "classes_with_gt": int(valid.sum()),
            "classes_without_gt": int(NUM_CLASSES - valid.sum()),
        },
        notes=notes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# F08 — confusion matrix
# ---------------------------------------------------------------------------
def _confusion_labels(meta: Mapping[str, Any], size: int) -> tuple[list[str], int | None]:
    # 类名顺序优先取 meta.class_order，缺失时用固定 10 类
    order = [str(name) for name in (meta.get("class_order") or CLASS_NAMES)]
    # 背景索引：混淆矩阵比类别多一行一列，用来吸收漏检与误检
    background = meta.get("background_index")
    background_index = int(background) if isinstance(background, (int, float)) else None
    labels: list[str] = []
    # 逐索引给标签：背景位、类别位、越界兜底
    for index in range(size):
        if background_index is not None and index == background_index:
            labels.append("background")
        elif index < len(order):
            labels.append(order[index])
        # 索引超出名单时只写 class i，绝不编造类名
        else:  # defensive: never invent a class name
            labels.append(f"class {index}")
    return labels, background_index


def _confusion_matrix(run: RunContext, out_dir: Path) -> dict[str, Any]:
    figure_id = "F08"
    matrix_path = run.evaluation_dir / _CONFUSION_FILE
    meta_path = run.evaluation_dir / _CONFUSION_META_FILE
    # 原始矩阵与 meta 都必须存在，缺一个就无法确定坐标轴约定
    absent = [path for path in (matrix_path, meta_path) if not path.is_file()]
    if absent:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="the evaluator did not save the raw confusion matrix, so no "
                              "confusion figure can be drawn",
                       required=absent)
    try:
        # 矩阵存在 npz 的 matrix 键下，读成普通 ndarray
        with np.load(matrix_path) as loaded:
            matrix = np.asarray(loaded["matrix"])
        meta = read_json(meta_path)
    except (OSError, KeyError, ValueError) as exc:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"the saved confusion matrix is unusable: {exc}",
                       required=[matrix_path, meta_path])
    # 必须是二维方阵：行 = 真实类，列 = 预测类
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"confusion matrix has shape {matrix.shape}, expected a square "
                              f"(num_classes+1) matrix",
                       required=[matrix_path, meta_path])
    # 尺寸必须是 (类别数+1)^2，多出的一行一列是背景
    if matrix.shape[0] != NUM_CLASSES + 1:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"confusion matrix is {matrix.shape[0]}x{matrix.shape[1]}, "
                              f"expected {NUM_CLASSES + 1}x{NUM_CLASSES + 1}",
                       required=[matrix_path, meta_path])
    # 只接受 meta 声明的 row=GT / column=pred；别的约定不猜，直接缺项
    if str(meta.get("true_axis", "row")) != "row" or str(meta.get("pred_axis", "column")) != "column":
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="confusion_meta.json declares an axis convention other than "
                              "row=ground truth / column=prediction, which this renderer "
                              "does not guess about",
                       required=[matrix_path, meta_path])

    # 计数用 int64，避免大矩阵求和出现浮点误差或溢出
    counts = matrix.astype(np.int64)
    labels, background_index = _confusion_labels(meta, counts.shape[0])
    # 行和 = 每个真实类的匹配对总数，也是行归一化的分母
    row_sums = counts.sum(axis=1)
    # 只有行和 >0（该类确有 GT）的行才能归一化
    valid_rows = row_sums > 0
    normalised = np.zeros(counts.shape, dtype=float)
    # row-wise: every ground-truth row is divided by its own total
    # 行归一化：每行除以本行总和 = 该类被判成各预测类的占比
    normalised[valid_rows] = counts[valid_rows] / row_sums[valid_rows][:, None]
    # 无 GT 的行整行掩掉，画成灰色 N/A，而不是伪装成 0
    masked = np.ma.masked_where(~np.broadcast_to(valid_rows[:, None], counts.shape), normalised)

    warnings: list[str] = []
    # 把因为没有 GT 而被掩掉的行记成警告
    if not bool(valid_rows.all()):
        empty_rows = [labels[i] for i in range(len(labels)) if not valid_rows[i]]
        warnings.append(f"row(s) with no ground truth are N/A in the normalised panel: "
                        f"{', '.join(empty_rows)}")

    settings = figure_settings(run)
    import matplotlib.pyplot as plt

    width = settings["width"]
    fig, axes = plt.subplots(2, 1, figsize=(width, width * 1.05), layout="constrained")
    # Blues 色图复制一份（copy 之后才能安全改被掩掉格子的颜色）
    cmap = plt.get_cmap("Blues").copy()
    # 被掩掉的格子用浅灰，与真实的 0 区分开
    cmap.set_bad(color="#E6E6E6")

    raw_ax, norm_ax = axes
    # 面板 (a)：原始匹配对数
    image_raw = raw_ax.imshow(counts, cmap=cmap, aspect="auto")
    # 逐格写数字：默认字号太小看不清，只标非零格子
    for row in range(counts.shape[0]):
        for column in range(counts.shape[1]):
            value = int(counts[row, column])
            # 0 格不写字，保持画面干净
            if value == 0:
                continue
            # 深色格子用白字、浅色格子用深色字，保证对比度
            dark = value > counts.max() * 0.55
            raw_ax.text(column, row, f"{value}", ha="center", va="center", fontsize=8,
                        color="white" if dark else _TEXT)
    # 坐标轴含义：行是真实类、列是预测类
    style_axes(raw_ax, xlabel="Predicted class", ylabel="Ground-truth class",
               title="Raw counts")
    raw_ax.set_xticks(np.arange(counts.shape[1]))
    raw_ax.set_yticks(np.arange(counts.shape[0]))
    raw_ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    raw_ax.set_yticklabels(labels)
    add_panel_label(raw_ax, "a", x=-0.22, y=1.02)
    # 色条标注单位：匹配对数
    fig.colorbar(image_raw, ax=raw_ax, fraction=0.035, pad=0.015, shrink=0.9,
                 label="matched pairs (count)")

    # 面板 (b)：行归一化后的占比，值域固定 0-1
    image_norm = norm_ax.imshow(masked, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
    # 无 GT 的行直接跳过，不写任何数字
    for row in range(counts.shape[0]):
        if not valid_rows[row]:
            continue
        for column in range(counts.shape[1]):
            # 占比为 0 的格子留空
            share = normalised[row, column]
            if share <= 0.0:
                continue
            # 写成百分比字样，与色条刻度一致
            norm_ax.text(column, row, f"{share * 100.0:.1f}", ha="center", va="center",
                         fontsize=8, color="white" if share > 0.55 else _TEXT)
    # 面板 (b) 的轴标题点明是“按 GT 行归一化”
    style_axes(norm_ax, xlabel="Predicted class", ylabel="Ground-truth class",
               title="GT-normalised row shares (%)")
    norm_ax.set_xticks(np.arange(counts.shape[1]))
    norm_ax.set_yticks(np.arange(counts.shape[0]))
    norm_ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    norm_ax.set_yticklabels(labels)
    add_panel_label(norm_ax, "b", x=-0.22, y=1.02)
    from matplotlib.ticker import PercentFormatter

    # 色条用百分号格式，0-1 的占比直接显示成 0-100%
    fig.colorbar(image_norm, ax=norm_ax, fraction=0.035, pad=0.015, shrink=0.9,
                 label="share of ground-truth row (%)",
                 format=PercentFormatter(xmax=1.0, decimals=0))

    conf = meta.get("conf")
    iou = meta.get("iou")
    # 脚注交代 conf/IoU 以及背景行列的来历（不是第 11 个训练类）
    fig.supxlabel(
        f"Confusion matrix from confusion_meta.json: conf={conf}, IoU={iou}. Rows are ground "
        f"truth, columns are predictions; 'background' is the evaluator's extra row/column, "
        f"not an 11th trained class.",
        fontsize=8, color=_MUTED,
    )

    notes = (
        f"Confusion matrix at conf={conf} and IoU={iou}: panel (a) shows raw matched-pair "
        f"counts, panel (b) divides each ground-truth row by its own total. The 'background' "
        f"row and column are the evaluator's background handling, not an extra trained class."
    )
    return finish_figure(
        fig, run, out_dir, figure_id, FIGURE_META[figure_id],
        input_paths=[matrix_path, meta_path],
        source_data={
            "arrays": {
                "counts": counts,
                "row_sums": row_sums,
                "normalised": normalised,
                "row_valid_mask": valid_rows,
            },
            "columns": {
                "label": labels,
                "row_index": list(range(counts.shape[0])),
            },
            "meta": {
                "true_axis": "row",
                "pred_axis": "column",
                "background_index": background_index,
                "labels": labels,
                "conf": conf,
                "iou": iou,
                "normalization": "panel (a): raw integer counts; panel (b): cell / row sum "
                                 "(ground-truth-normalised), rows without GT are N/A",
                "units": {"counts": "matched pairs (count)",
                          "normalised": "share of ground-truth row (0-1)"},
                "source_version": meta.get("source_version"),
            },
        },
        variables=["counts", "row_sums", "normalised", "background_index"],
        units={"counts": "matched pairs (count)", "normalised": "share of GT row (0-1)"},
        filters=["axes as declared by confusion_meta.json (true=row, pred=column)"],
        transforms=["row share = cell / ground-truth row sum; rows with no GT are masked"],
        normalization=["panel (a) raw counts; panel (b) GT-normalised (0-1)"],
        sample_count={
            "classes": NUM_CLASSES,
            "rows": int(counts.shape[0]),
            "total_pairs": int(counts.sum()),
            "rows_with_gt": int(valid_rows.sum()),
            "rows_without_gt": int((~valid_rows).sum()),
        },
        notes=notes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# curves.npz
# ---------------------------------------------------------------------------
def _load_curves(run: RunContext) -> tuple[dict[str, np.ndarray], dict[str, Any], list[str]]:
    # 曲线数组与 meta 都必须存在
    arrays_path = run.evaluation_dir / _CURVES_FILE
    meta_path = run.evaluation_dir / _CURVES_META_FILE
    absent = [path for path in (arrays_path, meta_path) if not path.is_file()]
    if absent:
        raise FileNotFoundError(", ".join(str(path) for path in absent))
    # np.load 把所有键读成 numpy 数组；meta 给出均值行索引等约定
    with np.load(arrays_path) as loaded:
        arrays = {key: np.asarray(loaded[key]) for key in loaded.files}
    meta = read_json(meta_path)
    return arrays, meta, [arrays_path, meta_path]


def _valid_mask(arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> np.ndarray:
    # 优先用 npz 里的 valid_classes，其次 meta 里的，最后全 True
    mask = arrays.get("valid_classes")
    if mask is None:
        raw = meta.get("valid_classes")
        mask = np.asarray(raw if raw is not None else [True] * NUM_CLASSES, dtype=bool)
    # 统一展平成一维 bool，长度与类别数对应
    return np.asarray(mask, dtype=bool).reshape(-1)


def _mean_row(meta: Mapping[str, Any], rows: int) -> int:
    index = meta.get("mean_row_index", NUM_CLASSES)
    # 索引统一转成 int；非数值时退回默认值（均值行紧跟 10 个类行之后）
    index = int(index) if isinstance(index, (int, float)) else NUM_CLASSES
    # 越界说明 meta 与数组不一致，交由调用方转成缺失记录
    if not 0 <= index < rows:
        raise ValueError(f"mean_row_index {index} is outside the array with {rows} rows")
    return index


def _class_name(meta: Mapping[str, Any], class_id: int) -> str:
    # 类名按 meta.class_order 取，越界时回退固定类名表
    order = [str(name) for name in (meta.get("class_order") or CLASS_NAMES)]
    return order[class_id] if 0 <= class_id < len(order) else CLASS_NAMES[class_id]



# ---------------------------------------------------------------------------
# curve panel layout (legend outside the axes, never over the curves)
# ---------------------------------------------------------------------------
def _curve_axes(width_in: float, legend_entries: int) -> tuple[Any, Any, float]:
    """Figure + axes with room below for the x label and an out-of-axes legend.

    Returns ``(fig, ax, legend_anchor)`` where ``legend_anchor`` is the figure
    fraction the legend's *top* edge hangs from (above the caption, below the
    x label), so a ten-class legend never covers a curve or an axis label.
    """
    import matplotlib.pyplot as plt

    # 图例按 4 列排布，估算需要几行
    legend_rows = max(1, (legend_entries + 3) // 4)
    # 图例区高度随行数增长
    legend_height = 0.155 * legend_rows + 0.05
    # 脚注、x 轴标签、标题各留固定高度（英寸）
    caption_height = 0.36
    xlabel_height = 0.42
    title_height = 0.30
    # 坐标区高度按图宽等比换算，保证曲线不被压扁
    axes_height = width_in * 0.70
    total = title_height + axes_height + xlabel_height + legend_height + caption_height
    # 手工排版：先给图例与轴标签预留空间，再建 figure
    fig = plt.figure(figsize=(width_in, total))
    # 坐标区底边从脚注+轴标签+图例之上起算；左边距 0.085（图宽比例），总宽少 0.16 英寸
    ax = fig.add_axes([0.085, (legend_height + xlabel_height + caption_height) / total,
                       (width_in - 0.16) / width_in, axes_height / total])
    # 图例锚点 = 脚注+图例区高度占全图的比例（图例顶边挂在这里）
    return fig, ax, (caption_height + legend_height) / total


def _outside_legend(fig, ax, anchor: float, *, columns: int = 4) -> None:
    # 从坐标区取回句柄与标签
    handles, labels = ax.get_legend_handles_labels()
    # 没有任何曲线时不画空图例
    if not handles:
        return
    # 图例挂在坐标区下方（图内空白处），不覆盖曲线与刻度
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, anchor),
               ncol=columns, fontsize=8, frameon=False, handlelength=1.8,
               labelspacing=0.25, columnspacing=1.4)


def _figure_caption(fig, text: str, width_in: float) -> None:
    import textwrap

    # 脚注按图宽换算字符数折行，居中贴在整图底部
    fig.text(0.5, 0.006, textwrap.fill(text, width=max(50, int(width_in * 17))),
             fontsize=8, color=_MUTED, ha="center", va="bottom")


# ---------------------------------------------------------------------------
# F09 — precision-recall curves
# ---------------------------------------------------------------------------
def _pr_curve(run: RunContext, out_dir: Path) -> dict[str, Any]:
    figure_id = "F09"
    # curves.npz 或 curves_meta.json 缺失时转为缺失记录
    try:
        arrays, meta, inputs = _load_curves(run)
    except FileNotFoundError:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="the evaluator saved no native PR curves for this run, so the "
                              "curve cannot be drawn (it is never interpolated from summary "
                              "P/R numbers)",
                       required=[run.evaluation_dir / _CURVES_FILE,
                                 run.evaluation_dir / _CURVES_META_FILE])
    # 只认原生数组：缺 recall/pr_precision 就不画，绝不从汇总数补算
    if "recall" not in arrays or "pr_precision" not in arrays:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="curves.npz does not contain the 'recall' / 'pr_precision' arrays",
                       required=inputs)
    # recall 是一维横轴；pr_precision 是“类别 × 召回点”的二维矩阵
    recall = np.asarray(arrays["recall"], dtype=float).reshape(-1)
    pr = np.asarray(arrays["pr_precision"], dtype=float)
    # 列数必须等于召回点数，否则数组对不上，报缺失
    if pr.ndim != 2 or pr.shape[1] != recall.size:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"pr_precision has shape {pr.shape}, which does not match the "
                              f"{recall.size}-point recall axis",
                       required=inputs)
    try:
        # 均值行索引由 meta 指定（默认第 10 行）
        mean_index = _mean_row(meta, pr.shape[0])
    except ValueError as exc:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"curves_meta.json is inconsistent: {exc}", required=inputs)

    # valid_classes 掩码：只有真正有 GT 的类才画曲线
    mask = _valid_mask(arrays, meta)
    # 类行数不超过类别数，并扣掉最后一行均值
    class_rows = min(mask.size, NUM_CLASSES, pr.shape[0] - 1)
    settings = figure_settings(run)

    width = settings["width"]
    # 将要画出的类（有 GT 的那些类）
    visible = [index for index in range(class_rows) if bool(mask[index])]
    # 图例条目 = 可见类数 + 1 条均值曲线
    fig, ax, legend_anchor = _curve_axes(width, len(visible) + 1)
    drawn: list[int] = []
    # 逐类画细线
    for class_id in range(class_rows):
        if not bool(mask[class_id]):
            continue
        # 颜色与线型都按类号轮换：色觉障碍读者也能靠线型区分
        ax.plot(recall, pr[class_id], color=CLASS_COLORS[class_id % len(CLASS_COLORS)],
                linestyle=LINE_STYLES[class_id % len(LINE_STYLES)], linewidth=0.9,
                alpha=0.9, label=_class_name(meta, class_id))
        drawn.append(class_id)
    # 均值行加粗深色，作为整张图的参照
    ax.plot(recall, pr[mean_index], color=_TEXT, linewidth=2.4, linestyle="-",
            label=f"mean of {len(drawn)} classes")
    style_axes(ax, xlabel="Recall", ylabel="Precision", title="Precision-recall curves")
    # 概率范围固定 0-1，不自动缩放
    ax.set_xlim(0.0, 1.0)
    # y 轴顶端留一点余量，顶部曲线不贴边
    ax.set_ylim(0.0, 1.02)
    _outside_legend(fig, ax, legend_anchor)
    _figure_caption(
        fig,
        "Thin lines are the per-class native curves, the thick line is the stored mean row "
        f"(row {mean_index} of curves.npz); no smoothing or interpolation was applied.",
        width,
    )

    # 无 GT（被掩掉）的类名，写进 notes 说明为什么少了几条线
    na_classes = [_class_name(meta, i) for i in range(class_rows) if not bool(mask[i])]
    notes = (
        f"Precision-recall curves from the evaluator's stored arrays: {len(drawn)} per-class "
        f"curves plus the mean row. The mean is the evaluator's own macro mean over classes "
        f"with ground truth."
        + (f" Classes without GT ({', '.join(na_classes)}) are omitted." if na_classes else "")
    )
    return finish_figure(
        fig, run, out_dir, figure_id, FIGURE_META[figure_id],
        input_paths=inputs,
        source_data={
            "arrays": {
                "recall": recall,
                "per_class_precision": pr[:class_rows],
                "mean_precision": pr[mean_index],
                "valid_mask": mask[:class_rows],
            },
            "columns": {
                "recall": recall.tolist(),
                "mean_precision": pr[mean_index].tolist(),
            },
            "meta": {
                "units": {"recall": "fraction 0-1", "precision": "fraction 0-1"},
                "mean_row_index": mean_index,
                "mean_definition": "stored mean row from curves.npz (evaluator macro mean)",
                "class_order": [_class_name(meta, index) for index in range(class_rows)],
                "drawn_classes": drawn,
                "classes_without_gt": na_classes,
                "smoothing": meta.get("smoothing"),
                "source": meta.get("source"),
                "transform": "none (native curves)",
            },
        },
        variables=["recall", "precision", "valid_classes"],
        units={"recall": "fraction 0-1", "precision": "fraction 0-1"},
        filters=["only classes flagged in valid_classes (they have GT) are drawn"],
        transforms=["none"],
        normalization=["none (native per-class and mean curves)"],
        sample_count={
            "classes_with_gt": int(mask[:class_rows].sum()),
            "classes_without_gt": int(class_rows - mask[:class_rows].sum()),
            "curve_points": int(recall.size),
        },
        notes=notes,
        warnings=[],
    )


# ---------------------------------------------------------------------------
# F10 — F1 versus confidence
# ---------------------------------------------------------------------------
def _f1_confidence(run: RunContext, out_dir: Path) -> dict[str, Any]:
    figure_id = "F10"
    # 与 F09 共用同一份 curves.npz
    try:
        arrays, meta, inputs = _load_curves(run)
    except FileNotFoundError:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="the evaluator saved no native confidence curves for this run, so "
                              "F1 versus confidence cannot be drawn",
                       required=[run.evaluation_dir / _CURVES_FILE,
                                 run.evaluation_dir / _CURVES_META_FILE])
    # 缺 conf/f1 数组就写缺失记录，绝不重算 F1
    if "conf" not in arrays or "f1" not in arrays:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason="curves.npz does not contain the 'conf' / 'f1' arrays",
                       required=inputs)
    # conf 是一维阈值轴；f1 是“类别 × 阈值”的二维矩阵
    conf = np.asarray(arrays["conf"], dtype=float).reshape(-1)
    f1 = np.asarray(arrays["f1"], dtype=float)
    # 列数必须等于阈值点数，否则数组对不上
    if f1.ndim != 2 or f1.shape[1] != conf.size:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"f1 has shape {f1.shape}, which does not match the "
                              f"{conf.size}-point confidence axis",
                       required=inputs)
    try:
        mean_index = _mean_row(meta, f1.shape[0])
    except ValueError as exc:
        return missing(run, out_dir, figure_id, FIGURE_META[figure_id],
                       reason=f"curves_meta.json is inconsistent: {exc}", required=inputs)

    # valid_classes 掩码与 F09 同一约定
    mask = _valid_mask(arrays, meta)
    class_rows = min(mask.size, NUM_CLASSES, f1.shape[0] - 1)
    settings = figure_settings(run)

    width = settings["width"]
    # 可见类列表，用于估算图例条目数
    visible = [index for index in range(class_rows) if bool(mask[index])]
    fig, ax, legend_anchor = _curve_axes(width, len(visible) + 1)
    drawn: list[int] = []
    # 逐类画细线
    for class_id in range(class_rows):
        if not bool(mask[class_id]):
            continue
        ax.plot(conf, f1[class_id], color=CLASS_COLORS[class_id % len(CLASS_COLORS)],
                linestyle=LINE_STYLES[class_id % len(LINE_STYLES)], linewidth=0.9,
                alpha=0.9, label=_class_name(meta, class_id))
        drawn.append(class_id)
    # 取出均值曲线，用来找最佳工作点
    mean_curve = f1[mean_index]
    # 均值行加粗深色
    ax.plot(conf, mean_curve, color=_TEXT, linewidth=2.4, linestyle="-",
            label=f"mean of {len(drawn)} classes")
    # 峰值索引 = 均值 F1 最高的那个阈值点
    peak_index = int(np.argmax(mean_curve)) if mean_curve.size else 0
    if mean_curve.size:
        peak_conf = float(conf[peak_index])
        peak_f1 = float(mean_curve[peak_index])
        # 在峰值处画一个圆点标记
        ax.plot([peak_conf], [peak_f1], marker="o", markersize=4.5, color=_TEXT,
                linestyle="none", zorder=5)
        # 标注峰值的 conf 与 F1，并注明只适用于本验证集
        ax.annotate(
            f"mean peak F1={peak_f1:.3f} at conf={peak_conf:.2f}\n(this validation set only)",
            xy=(peak_conf, peak_f1), xytext=(0.02, 0.90), textcoords="axes fraction",
            fontsize=8, color=_TEXT, va="top", ha="left",
            arrowprops={"arrowstyle": "-", "linewidth": 0.8, "color": _TEXT,
                        "shrinkA": 2, "shrinkB": 3},
        )
    style_axes(ax, xlabel="Confidence threshold", ylabel="F1",
               title="F1 versus confidence")
    # 坐标范围固定 0-1，不自动缩放
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    _outside_legend(fig, ax, legend_anchor)
    # 脚注强调峰值不是通用的置信度阈值
    _figure_caption(
        fig,
        "Curves are the evaluator's stored F1-versus-confidence arrays; the marked peak "
        "describes this validation set only and is not a universal operating threshold.",
        width,
    )

    notes = (
        f"F1 against the confidence threshold for {len(drawn)} classes and their stored mean "
        f"row, computed on this run's validation set. The marked maximum is the highest F1 "
        f"observed on this data only and is not a threshold that generalises to other data."
    )
    return finish_figure(
        fig, run, out_dir, figure_id, FIGURE_META[figure_id],
        input_paths=inputs,
        source_data={
            "arrays": {
                "conf": conf,
                "per_class_f1": f1[:class_rows],
                "mean_f1": mean_curve,
                "valid_mask": mask[:class_rows],
                "mean_peak_index": np.array([peak_index], dtype=np.int64),
            },
            "columns": {
                "conf": conf.tolist(),
                "mean_f1": mean_curve.tolist(),
            },
            "meta": {
                "units": {"conf": "confidence threshold (0-1)", "f1": "F1 score (0-1)"},
                "mean_row_index": mean_index,
                "mean_definition": "stored mean row from curves.npz (evaluator macro mean)",
                "class_order": [_class_name(meta, index) for index in range(class_rows)],
                "drawn_classes": drawn,
                "mean_peak": {"conf": float(conf[peak_index]) if mean_curve.size else None,
                              "f1": float(mean_curve[peak_index]) if mean_curve.size else None,
                              "scope": "this validation set only, not a universal threshold"},
                "smoothing": meta.get("smoothing"),
                "source": meta.get("source"),
                "transform": "none (native curves)",
            },
        },
        variables=["conf", "f1", "valid_classes"],
        units={"conf": "confidence threshold (0-1)", "f1": "F1 score (0-1)"},
        filters=["only classes flagged in valid_classes (they have GT) are drawn"],
        transforms=["none"],
        normalization=["none (native per-class and mean curves)"],
        sample_count={
            "classes_with_gt": int(mask[:class_rows].sum()),
            "curve_points": int(conf.size),
        },
        notes=notes,
        warnings=[],
    )


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def render(run: RunContext, out_dir: str | Path) -> list[dict]:
    """Render F07-F10 into ``out_dir`` and return one record per figure."""
    # 先统一套用样式并准备输出目录，四张图共用一个 target
    _, target = prepare_render(run, out_dir)
    return [
        _per_class_ap(run, target),
        _confusion_matrix(run, target),
        _pr_curve(run, target),
        _f1_confidence(run, target),
    ]
