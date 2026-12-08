"""Qualitative detection-case figures (F11/F12).

Both figures read the recorded evaluation products only — never a new inference:

* ``evaluation/predictions.jsonl`` / ``ground_truth.jsonl`` for the boxes,
* ``evaluation/cases.json`` for which images were selected and why,
* ``evaluation/metrics.json`` for ``data_view_root`` (image fallback path).

The image is resolved from the recorded absolute ``source`` when it still
exists, otherwise from ``<data_view_root>/<source_rel>``.

One row per case, four panels:

``(a) crop context`` — the full frame with the crop rectangle,
``(b) original``     — the same crop, no annotations,
``(c) ground truth`` — boxes on the crop,
``(d) prediction``   — detections at the displayed confidence threshold on the crop.

Every panel of a case uses the identical crop rectangle. The crop is a
deterministic "densest window": at most 30 % of each frame dimension, centred
on the location that contains the most GT/prediction boxes, so a VisDrone-scale
object stays a handful of pixels wide at the final figure width. Boxes are drawn
with class colours only — no per-box text, which would turn a 40-90 object scene
into an unreadable mass; the class-to-colour key is a small figure legend.

Photographs stay raster; only boxes, the crop rectangle and text are vector
overlays. If no case satisfies the selection rules, a ``missing`` record
explains it instead of inventing a story, and reasons written by the selector
are marked as *possible* because they are not verified here.
"""

# 模块职责（中文导读）——定性检出案例图 F11（成功案例）/ F12（失败案例）：
# 每个案例一行、四栏：(a) 全图+裁剪框上下文，(b) 原图裁剪，(c) GT 框，(d) 预测框。
# 同一案例的四栏共用完全相同的裁剪矩形；窗口取“框中心最密集”的一块，尺寸为各边 30%。
# 框只按类别着色、不写每框文字，否则 40-90 个目标的全景图会糊成一团；类别色对照放图例。
# 图像解析顺序：记录里的绝对 source（若仍存在）-> <data_view_root>/<source_rel>。
# 没有案例满足选择规则时写一条 missing 记录说明，绝不为了填满面板而编造内容。
# 中文只写在 # 注释里；模块 docstring 与所有字符串保持英文（有测试检查）。
from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..artifacts import read_json, read_jsonl
from ..types import CLASS_NAMES, RunContext
from .dataset import finish_figure, figure_settings, missing, prepare_render
from .style import CLASS_COLORS, REPORT_COLORS

__all__ = ["render"]

_MUTED = REPORT_COLORS["muted"]
_TEXT = REPORT_COLORS["text"]

#: figure id -> (output basename, title, manuscript section); mirrors
#: ``uavdet.report.FIGURE_META`` without importing it (see plotting.dataset).
FIGURE_META: dict[str, tuple[str, str, str]] = {
    "F11": ("successful_cases", "Successful detections at conf=0.25",
            "Qualitative results"),
    "F12": ("failure_cases", "Missed, false and crowded detections at conf=0.25",
            "Qualitative results"),
}

#: at most this many cases per figure (matches the selector's default cap)
_MAX_CASES = 6
_DEFAULT_CONF = 0.25
#: crop = a window of this fraction of each frame dimension (the densest one)
_CROP_SHARE = 0.30
_MIN_CROP_SHARE = 0.12
_BOX_LINEWIDTH = 0.7
_LEGEND_COLUMNS = 6


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def _case_inputs(run: RunContext) -> dict[str, Any]:
    # 本次 run 的评测目录，下面四个产物都从这里读
    evaluation = run.evaluation_dir
    predictions_path = evaluation / "predictions.jsonl"
    ground_truth_path = evaluation / "ground_truth.jsonl"
    cases_path = evaluation / "cases.json"
    metrics_path = evaluation / "metrics.json"

    # 三个“必需”产物是否存在，用来决定是否直接写缺失记录
    present = [p for p in (predictions_path, ground_truth_path, cases_path) if p.is_file()]
    # payload 同时携带路径、缺失清单与读到的内容，调用方不用再拼一遍
    payload: dict[str, Any] = {
        "paths": {
            "predictions": predictions_path,
            "ground_truth": ground_truth_path,
            "cases": cases_path,
            "metrics": metrics_path,
        },
        # 把缺失的必需文件记成清单，写进 missing 记录的 required 字段
        "missing": [p for p in (predictions_path, ground_truth_path, cases_path)
                    if not p.is_file()],
        "predictions": {},
        "ground_truth": {},
        "cases": {},
        "metrics": {},
    }
    # 三个必需文件一个都没有：不做任何读取，直接返回空 payload
    if not present:
        return payload
    # cases.json 记录选中了哪些图像、命中哪条规则、以及（可能的）原因
    if cases_path.is_file():
        payload["cases"] = read_json(cases_path)
    # 预测与 GT 都以 image_id 为键建索引，后面按案例取行
    for row in read_jsonl(predictions_path):
        image_id = str(row.get("image_id") or "")
        # 没有 image_id 的行无法对齐，直接忽略
        if image_id:
            payload["predictions"][image_id] = row
    for row in read_jsonl(ground_truth_path):
        image_id = str(row.get("image_id") or "")
        if image_id:
            payload["ground_truth"][image_id] = row
    # metrics.json 只在需要回退图像路径时才用（data_view_root）
    if metrics_path.is_file():
        payload["metrics"] = read_json(metrics_path)
    return payload


def _data_view_root(ctx: Mapping[str, Any]) -> Path | None:
    # metrics 里记录的图像根目录（评测时数据视图的绝对路径）
    metrics = ctx.get("metrics") or {}
    root = metrics.get("data_view_root")
    # 只有当它确实还是目录时才采用，否则视作不可用并返回 None
    if root and Path(str(root)).is_dir():
        return Path(str(root))
    return None


def _resolve_image(entry: Mapping[str, Any], record: Mapping[str, Any] | None,
                   data_view_root: Path | None) -> Path | None:
    """``source`` first (if it still exists), then ``data_view_root/source_rel``."""
    # 先试记录里的绝对 source 是否仍存在（同机评测时可命中）
    for candidate in ((record or {}).get("source"), entry.get("source")):
        if candidate and Path(str(candidate)).is_file():
            return Path(str(candidate))
    # 再试 source_rel：拼到 data_view_root 下作为回退路径
    source_rel = (record or {}).get("source_rel") or entry.get("source_rel")
    if source_rel and data_view_root is not None:
        candidate = data_view_root / str(source_rel)
        # 两处都找不到就返回 None，由调用方跳过该案例并记警告
        if candidate.is_file():
            return candidate
    return None


def _display_threshold(ctx: Mapping[str, Any], run: RunContext) -> float:
    # 显示阈值取值优先级：cases.json 的 conf -> metrics.cases.conf -> 配置项
    metrics_cases = (ctx.get("metrics") or {}).get("cases")
    # 逐个候选值检查，第一个合法的就用它
    for value in ((ctx.get("cases") or {}).get("conf"),
                  metrics_cases.get("conf") if isinstance(metrics_cases, Mapping) else None,
                  ((run.config or {}).get("eval") or {}).get("cases_conf")):
        # 只接受 0-1 的数值，其它（None/字符串/越界）跳过
        if isinstance(value, (int, float)) and 0.0 <= float(value) <= 1.0:
            return float(value)
    # 全部不合规则回退 0.25，与案例选择器的默认值一致
    return _DEFAULT_CONF


# ---------------------------------------------------------------------------
# geometry / drawing
# ---------------------------------------------------------------------------
def _boxes(objects: Sequence[Mapping[str, Any]]) -> list[tuple[int, str, float, list[float]]]:
    # 输出元素：(class_id, 类名, 置信度, [x1, y1, x2, y2])
    drawn: list[tuple[int, str, float, list[float]]] = []
    # 逐目标解析，任何一项不合法就跳过该框
    for obj in objects or ():
        # 框坐标必须正好四个数
        xyxy = obj.get("xyxy")
        if not xyxy or len(xyxy) != 4:
            continue
        try:
            # class_id 缺失时记 -1；坐标统一转成 float
            class_id = int(obj.get("class_id", -1))
            coords = [float(value) for value in xyxy]
        except (TypeError, ValueError):
            continue
        # 过滤退化框：非有限值、宽或高 <=0 的框画出来没有意义
        if not all(np.isfinite(coords)) or coords[2] <= coords[0] or coords[3] <= coords[1]:
            continue
        # 类名优先用记录里的，其次查固定类表，最后写 class <id>
        name = str(obj.get("class_name") or
                   (CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else f"class {class_id}"))
        # 置信度缺省 0.0（GT 框通常没有这个字段）
        confidence = float(obj.get("confidence", 0.0) or 0.0)
        drawn.append((class_id, name, confidence, coords))
    return drawn


def _colour(class_id: int) -> str:
    # 类别色按类号取模轮换：类别数多于配色数时自动回绕
    return CLASS_COLORS[class_id % len(CLASS_COLORS)]


def _focus_window(boxes: Sequence[Sequence[float]], width: int,
                  height: int) -> tuple[float, float, float, float]:
    """Densest crop window: fixed share of the frame, most boxes inside.

    Deterministic: candidates are the box centres plus the frame centre; the
    window with the most box centres inside wins, ties go to the window closest
    to the frame centre and then to the smallest top-left coordinate.
    """
    # 没有框可参考时，裁剪窗口就是整个画面
    frame = (0.0, 0.0, float(width), float(height))
    if not boxes:
        return frame
    # 窗口占比夹到 [_MIN_CROP_SHARE, 1.0]，保证不裁得比画面还大
    share = min(max(_CROP_SHARE, _MIN_CROP_SHARE), 1.0)
    # 窗口宽高 = 画面各边 30%，最小 8 像素，避免退化成零尺寸
    window_w = max(float(width) * share, 8.0)
    window_h = max(float(height) * share, 8.0)
    # 再夹一次上限，防止画面本身比窗口还小
    window_w = min(window_w, float(width))
    window_h = min(window_h, float(height))
    # 每个框的中心点，作为候选窗口中心的来源
    centres = np.asarray(
        [[(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0] for box in boxes], dtype=float)
    # 候选取所有框中心再加画面中心，作为额外的稳妥候选
    candidates = np.vstack([centres, [[width / 2.0, height / 2.0]]])
    best: tuple[float, float, float, float] | None = None
    best_key: tuple[float, ...] | None = None
    for centre_x, centre_y in candidates:
        # 窗口中心对准候选点，再夹到画面内（不让窗口越界）
        x1 = min(max(centre_x - window_w / 2.0, 0.0), max(float(width) - window_w, 0.0))
        y1 = min(max(centre_y - window_h / 2.0, 0.0), max(float(height) - window_h, 0.0))
        # 由左上角与窗口宽高算出右下角
        x2, y2 = x1 + window_w, y1 + window_h
        # 统计落在窗口内的框中心个数
        inside = ((centres[:, 0] >= x1) & (centres[:, 0] <= x2)
                  & (centres[:, 1] >= y1) & (centres[:, 1] <= y2))
        # 排序键：-框数（越多越好）、离画面中心的距离、x1、y1
        key = (
            -float(inside.sum()),
            # 距离用欧氏距离：框数相同时偏向更靠画面中心的窗口
            math.hypot((x1 + x2) / 2.0 - width / 2.0, (y1 + y2) / 2.0 - height / 2.0),
            x1,
            y1,
        )
        # key 更小即更优；并列时按 x1/y1 决出唯一解，保证结果确定
        if best_key is None or key < best_key:
            best_key = key
            best = (x1, y1, x2, y2)
    # 有框就一定有 best；兜底返回整幅画面
    return best or frame


def _draw_boxes(ax, boxes: Sequence[tuple[int, str, float, list[float]]]) -> None:
    """Class-coloured boxes, no text: a 40-90 object scene must stay readable."""
    from matplotlib.patches import Rectangle

    # 逐框画无填充矩形：颜色表示类别，不写任何文字
    for class_id, _name, _confidence, (x1, y1, x2, y2) in boxes:
        # zorder=3 保证框压在图像之上；alpha 略降以免遮住目标本身
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor=_colour(class_id), linewidth=_BOX_LINEWIDTH,
                               alpha=0.95, zorder=3))


def _panel(ax, image: np.ndarray, *, crop: tuple[float, float, float, float],
           boxes: Sequence[tuple[int, str, float, list[float]]] = (),
           title: str | None = None,
           context_box: tuple[float, float, float, float] | None = None) -> None:
    from matplotlib.patches import Rectangle

    # 图像尺寸（像素）用于建立坐标映射
    height, width = image.shape[:2]
    # extent 把像素索引映射到数据坐标，并把 y 轴翻成向下增长
    ax.imshow(image, extent=(0.0, float(width), float(height), 0.0),
              interpolation="antialiased")
    # set_xlim/set_ylim 就是“裁剪”：只显示 crop 矩形内的区域
    x1, y1, x2, y2 = crop
    ax.set_xlim(x1, x2)
    # y 轴上下界反过来给，图像才不会上下颠倒
    ax.set_ylim(y2, y1)
    # 等比例显示，像素不会被拉伸
    ax.set_aspect("equal")
    # 隐藏刻度标签与刻度线：定性图不需要坐标值
    ax.set_xticks([])
    ax.set_yticks([])
    # 隐藏坐标轴的边框（set_visible(False) 之后线宽/颜色设置不再被绘制）
    for spine in ax.spines.values():
        spine.set_visible(False)
        spine.set_linewidth(0.6)
        spine.set_color("#333333")
    # 面板底色设为报告背景色（白色），图像以外的区域保持干净
    ax.set_facecolor(REPORT_COLORS["bg"])
    # context_box：只在 (a) 栏出现，用方框标出本案例裁剪的位置
    if context_box is not None:
        cx1, cy1, cx2, cy2 = context_box
        # 白色实线 + 深色虚线双层描边，深浅背景下都能看清
        ax.add_patch(Rectangle((cx1, cy1), cx2 - cx1, cy2 - cy1, fill=False,
                               edgecolor="white", linewidth=2.0, zorder=4))
        ax.add_patch(Rectangle((cx1, cy1), cx2 - cx1, cy2 - cy1, fill=False,
                               edgecolor=_TEXT, linewidth=0.8, linestyle="--", zorder=5))
    # 最后画框，保证框压在图像与上下文框之上
    _draw_boxes(ax, boxes)
    # 标题只在首行给出 (a)(b)(c)(d)，后续行不重复
    if title:
        ax.set_title(title, loc="left", fontsize=9, color=_TEXT, pad=3)


def _case_note(entry: Mapping[str, Any]) -> str:
    counts = []
    # 统计字段按 TP/FP/FN/GT 顺序拼接，缺哪个就不写哪个
    for key in ("tp", "fp", "fn", "num_gt"):
        if isinstance(entry.get(key), (int, float)):
            counts.append(f"{key.upper()}={int(entry[key])}")
    # 选择器给出的原因文字（可能成因，不是已证实的结论）
    reason = str(entry.get("reason") or "").strip()
    parts = []
    if counts:
        parts.append(", ".join(counts))
    if reason:
        parts.append(f"possible reason: {reason}")
    # 失败类型标签，例如 miss / false positive / crowded
    kinds = entry.get("failure_kinds") or []
    if kinds:
        parts.append("kinds: " + ", ".join(str(kind) for kind in kinds))
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# shared renderer
# ---------------------------------------------------------------------------
def _render_cases(run: RunContext, out_dir: Path, figure_id: str, *,
                  cases_key: str) -> dict[str, Any]:
    # 取图号对应的输出基名、标题与论文章节
    meta = FIGURE_META[figure_id]
    # 一次读入所有需要的产物（含缺失清单）
    ctx = _case_inputs(run)
    paths = ctx["paths"]
    # 必需产物缺失：写缺失记录并列出缺了哪些文件，不画半张图
    if ctx["missing"]:
        return missing(run, out_dir, figure_id, meta,
                       reason="the evaluation products needed for the case panels are "
                              "missing (predictions, ground truth or cases.json)",
                       required=ctx["missing"])
    # cases.json 里对应成功/失败的那份案例列表
    cases_path = paths["cases"]
    cases_payload = ctx["cases"]
    # 只保留带 image_id 的映射条目，其余脏数据忽略
    entries = [entry for entry in (cases_payload.get(cases_key) or [])
               if isinstance(entry, Mapping) and entry.get("image_id")]
    if not entries:
        # cases.json exists -- the file is not missing, it simply has no qualifying
        # case, so this is not reported as a missing input path.
        # 文件存在但没有合格案例：记 missing 说明，不当作“文件缺失”
        return missing(run, out_dir, figure_id, meta,
                       reason=(f"no image meets the '{cases_key}' selection rules of "
                               f"{cases_path.name} ({run.rel(cases_path)}); nothing is "
                               f"fabricated to fill the panel"))

    # 图像回退根目录（记录里的绝对路径失效时用它拼相对路径）
    data_view_root = _data_view_root(ctx)
    # 本次显示所用的置信度阈值，会写进脚注与源数据
    threshold = _display_threshold(ctx, run)
    warnings: list[str] = []
    # 超过每图上限时只取前 N 个，保留选择器给出的确定性顺序
    if len(entries) > _MAX_CASES:
        warnings.append(f"{len(entries)} cases available; the first {_MAX_CASES} are shown "
                        f"(the selector's deterministic order is preserved)")
        entries = entries[:_MAX_CASES]

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # 预解析结果：每个案例的图像数组、框、裁剪窗口、说明文字
    prepared: list[dict[str, Any]] = []
    # 逐案例解析：任何一步失败只跳过该案例并记警告，绝不编造
    for entry in entries:
        # 预测与 GT 都按 image_id 取整行记录
        image_id = str(entry["image_id"])
        prediction = ctx["predictions"].get(image_id)
        ground_truth = ctx["ground_truth"].get(image_id)
        # 该案例的记录不全：跳过并说明
        if prediction is None or ground_truth is None:
            warnings.append(f"case {image_id} has no recorded predictions/ground truth; skipped")
            continue
        # 解析图像文件路径（绝对 source -> data_view_root/source_rel）
        image_path = _resolve_image(entry, prediction, data_view_root)
        if image_path is None:
            warnings.append(f"case {image_id}: the recorded image file could not be resolved")
            continue
        # 解码图像：转成 RGB 数组，四栏面板后面都从这里取样
        try:
            from PIL import Image

            with Image.open(image_path) as handle:
                image = np.asarray(handle.convert("RGB"))
        # 解码失败（损坏/权限/格式）只跳过该案例
        except (OSError, ValueError) as exc:
            warnings.append(f"case {image_id}: image could not be decoded ({exc})")
            continue
        # 图像实际像素尺寸
        height, width = image.shape[:2]
        # 记录里声明的尺寸（框坐标是按它算的）
        recorded = (prediction.get("width"), prediction.get("height"))
        # 尺寸不一致时框位置会整体偏移，必须告警而不是静默换算
        if recorded[0] and recorded[1] and (int(recorded[0]), int(recorded[1])) != (width, height):
            warnings.append(
                f"case {image_id}: image file is {width}x{height} but the recorded boxes "
                f"assume {recorded[0]}x{recorded[1]}; box positions may be offset"
            )
        # GT 框：全部保留，不做置信度过滤
        gt_boxes = _boxes(ground_truth.get("objects") or [])
        # 预测框只保留 conf >= 阈值的，与图面声明一致
        det_boxes = [box for box in _boxes(prediction.get("detections") or [])
                     if box[2] >= threshold]
        prepared.append({
            "image_id": image_id,
            "entry": entry,
            "image": image,
            "image_path": image_path,
            "gt_boxes": gt_boxes,
            "det_boxes": det_boxes,
            # 裁剪窗口 = GT 与显示中的预测框中心最密集的 30% 窗口
            "crop": _focus_window([box[3] for box in gt_boxes + det_boxes], width, height),
            "width": width,
            "height": height,
            "note": _case_note(entry),
        })
    # 一个案例都没渲染成功：写 missing 记录，不生成空面板
    if not prepared:
        return missing(run, out_dir, figure_id, meta,
                       reason="none of the selected cases could be rendered (unresolvable or "
                              "undecodable image files); no panel is invented")

    # 图宽等导出设置（英寸、DPI、格式）
    settings = figure_settings(run)
    width_in = settings["width"]
    # 四栏标题；首行会加上 (a)(b)(c)(d) 前缀
    column_titles = ("Crop context", "Original (crop)", "Ground truth", "Prediction")
    ncols = len(column_titles)

    # Manual layout: every panel keeps the frame's aspect ratio (the crop uses
    # the same share of both dimensions), so the raster is never stretched.
    # 手工排版参数：左右页边距 0.05/0.03 英寸，栏间距 0.07 英寸
    margin_left, margin_right, gap = 0.05, 0.03, 0.07
    # 每栏等宽：总宽减去边距与栏间距后均分
    panel_width = (width_in - margin_left - margin_right - gap * (ncols - 1)) / ncols
    # 案例说明的折行宽度（字符数），按图宽换算
    note_width_chars = max(40, int((width_in - margin_left - margin_right) * 17))
    # 脚注：说明配色与阈值约定，避免读者误读
    footer_text = (
        f"Class colours identify classes; per-box text is omitted so crowded scenes stay "
        f"readable. Only detections with conf >= {threshold:g} are drawn"
        + (f" (matching IoU {float(cases_payload['iou']):g})."
           if isinstance(cases_payload.get("iou"), (int, float)) else ".")
        + " Each case uses one identical crop rectangle for panels (b)-(d); reason text "
          "is the selector's explanation, marked 'possible' because it is not verified here."
    )
    # 脚注按图宽折行，行数用于预留高度
    footer_text = textwrap.fill(footer_text, width=max(50, int(width_in * 17)))
    footer_lines = footer_text.count("\n") + 1

    # 图里出现的类别 = GT 与显示中的预测框的类别并集
    present_classes = sorted({box[0] for case in prepared
                              for box in case["gt_boxes"] + case["det_boxes"]})
    # 图例行数：每行最多 6 个类别
    legend_rows = max(1, math.ceil(len(present_classes) / _LEGEND_COLUMNS)) if present_classes else 0

    rows: list[dict[str, Any]] = []
    # 逐案例算行高：行高 = 面板宽 × 图像宽高比，图像不会被拉伸
    for case in prepared:
        aspect = case["height"] / float(case["width"])
        row_height = panel_width * aspect
        # 案例说明文字 = 序号 + image_id + 选择器给出的说明
        caption = textwrap.fill(
            f"case {len(rows) + 1}: {case['image_id']}"
            + (f" — {case['note']}" if case["note"] else ""),
            width=note_width_chars,
        )
        # reserve exactly the height the wrapped caption needs (never overlaps)
        # 按折行后的实际行数预留说明文字高度，避免与下一行重叠
        note_height = 0.145 * (caption.count("\n") + 1) + 0.10
        rows.append({"case": case, "height": row_height, "note": caption,
                     "note_height": note_height})

    # 各区块高度（英寸）：页眉、图例、脚注，加上每行面板与说明
    header_height = 0.26
    legend_height = 0.16 * legend_rows + 0.05 if legend_rows else 0.0
    footer_height = 0.145 * footer_lines + 0.10
    # 总高 = 各区块高度之和，figure 尺寸由此确定
    total_height = (header_height + footer_height + legend_height
                    + sum(row["height"] + row["note_height"] for row in rows))
    # 建一张纵向长图，宽度沿用报告设置
    fig = plt.figure(figsize=(width_in, total_height))

    # 自上而下的排版游标（单位英寸，从图顶往下累计）
    y_cursor = header_height
    for index, row in enumerate(rows):
        case = row["case"]
        crop = case["crop"]
        # 本行面板的底边位置
        row_bottom = y_cursor + row["height"]
        for column in range(ncols):
            # 每栏左边位置 = 左边距 + 第几栏 ×（栏宽 + 栏间距）
            left = margin_left + column * (panel_width + gap)
            # add_axes 用 [左, 底, 宽, 高] 且底边从图底算起，故用 1- 换算
            box = [left / width_in,
                   1.0 - (row_bottom / total_height),
                   panel_width / width_in,
                   row["height"] / total_height]
            # 新建这一栏的坐标区
            ax = fig.add_axes(box)
            # 标题只在第一行写，避免每行重复四遍
            title = f"({chr(97 + column)}) {column_titles[column]}" if index == 0 else None
            if column == 0:
                # (a) 栏：显示整幅图像，并用方框标出本案例的裁剪窗口
                _panel(ax, case["image"], crop=(0.0, 0.0, float(case["width"]),
                                                float(case["height"])),
                       title=title, context_box=crop)
            elif column == 1:
                # (b) 栏：同一裁剪窗口的原图，不加任何标注
                _panel(ax, case["image"], crop=crop, title=title)
            elif column == 2:
                # (c) 栏：同一窗口上的 GT 框
                _panel(ax, case["image"], crop=crop, title=title, boxes=case["gt_boxes"])
            else:
                # (d) 栏：同一窗口上达到阈值的预测框
                _panel(ax, case["image"], crop=crop, title=title, boxes=case["det_boxes"])
        # 案例说明贴在该行面板下方（同样用 1- 换算成图坐标）
        fig.text(margin_left / width_in,
                 1.0 - (row_bottom + 0.04) / total_height,
                 row["note"], fontsize=8, color=_MUTED, va="top", ha="left")
        # 游标下移到“面板 + 说明文字”之后，开始下一行
        y_cursor = row_bottom + row["note_height"]

    if present_classes:
        # 图例句柄：每个出现过的类别一个色块，标签用固定类名
        handles = [Patch(facecolor=_colour(class_id), edgecolor="none",
                         label=CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES)
                         else f"class {class_id}")
                   for class_id in present_classes]
        # 图例横排在图底部、脚注之上，独立成行不压面板
        fig.legend(handles=handles, loc="lower center",
                   bbox_to_anchor=(0.5, footer_height / total_height),
                   ncol=min(_LEGEND_COLUMNS, max(1, len(handles))), fontsize=8,
                   frameon=False, handlelength=1.1, handleheight=1.1,
                   labelspacing=0.3, columnspacing=1.4)
    # 脚注居中贴在整图最底部
    fig.text(0.5, 0.006, footer_text, fontsize=8, color=_MUTED, ha="center", va="bottom")

    # 清单登记的输入：案例清单 + 预测 + GT，再加上每个案例的图像文件
    inputs = [paths["cases"], paths["predictions"], paths["ground_truth"]]
    inputs += [case["image_path"] for case in prepared]
    # metrics.json 存在时也记成输入（它是回退图像路径的来源）
    if paths["metrics"].is_file():
        inputs.append(paths["metrics"])
    # 成功与失败案例用不同措辞：失败原因只是“可能成因”
    if cases_key == "failure":
        notes = (
            f"{len(prepared)} cases selected by the evaluation's failure rules at conf="
            f"{threshold:g}: a full-frame crop context plus identical cropped views of the "
            f"original image, the ground truth and the displayed predictions. Reasons are "
            f"the selector's possible explanations, not verified causes."
        )
    else:
        notes = (
            f"{len(prepared)} cases selected by the evaluation's success rules at conf="
            f"{threshold:g}: a full-frame crop context plus identical cropped views of the "
            f"original image, the ground truth and the displayed predictions. Detection "
            f"quality is judged from the panels, not from the number of boxes."
        )
    # 写文件并返回清单记录；source_data 里留下每案一行的可复核表格
    return finish_figure(
        fig, run, out_dir, figure_id, meta,
        input_paths=inputs,
        source_data={
            "arrays": {"case_index": np.arange(len(prepared), dtype=np.int64)},
            "columns": {
                "case_index": list(range(1, len(prepared) + 1)),
                "image_id": [case["image_id"] for case in prepared],
                "image_path": [case["image_path"].name for case in prepared],
                "width": [case["width"] for case in prepared],
                "height": [case["height"] for case in prepared],
                "crop_x1": [round(case["crop"][0], 3) for case in prepared],
                "crop_y1": [round(case["crop"][1], 3) for case in prepared],
                "crop_x2": [round(case["crop"][2], 3) for case in prepared],
                "crop_y2": [round(case["crop"][3], 3) for case in prepared],
                "num_gt": [len(case["gt_boxes"]) for case in prepared],
                "num_displayed_detections": [len(case["det_boxes"]) for case in prepared],
                "reason": [str(case["entry"].get("reason") or "") for case in prepared],
            },
            "meta": {
                "units": {"xyxy": "original-image pixels (x1, y1, x2, y2)",
                          "confidence": "fraction 0-1"},
                "display_threshold": threshold,
                "matching_iou": cases_payload.get("iou"),
                "crop_rule": (f"densest window of {_CROP_SHARE:.0%} of each frame dimension "
                              f"(candidates: GT and displayed detection centres plus the frame "
                              f"centre), clipped to the frame; identical for panels (b)-(d)"),
                "labels": "class-colour boxes only; no per-box text so crowded scenes stay "
                          "readable",
                "class_colors": list(CLASS_COLORS),
                "classes_in_figure": present_classes,
                "reason_status": "selector explanation, marked 'possible'; not verified here",
                "raster_note": "photo panels are embedded raster images; only boxes, the crop "
                               "rectangle and text are vector",
                "selection_rules": cases_payload.get("selection_rules"),
            },
        },
        variables=["image_id", "crop_rect", "gt_boxes", "detections", "confidence"],
        units={"xyxy": "original-image pixels", "confidence": "fraction 0-1"},
        filters=[f"detections drawn only at conf >= {threshold:g}",
                 f"cases come from evaluation/cases.json '{cases_key}' list"],
        transforms=[f"crop = densest window of {_CROP_SHARE:.0%} of each frame dimension, "
                    f"identical for every panel of a case",
                    "class-coloured boxes without per-box labels"],
        normalization=["none (original pixel coordinates)"],
        sample_count={"cases_rendered": len(prepared), "cases_listed": len(entries)},
        notes=notes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def render(run: RunContext, out_dir: str | Path) -> list[dict]:
    """Render F11 and F12 into ``out_dir`` and return one record per figure."""
    # 先统一套用样式并准备输出目录，两张图共用一个 target
    _, target = prepare_render(run, out_dir)
    # F11 取 successful 列表、F12 取 failure 列表，渲染逻辑完全相同
    return [
        _render_cases(run, target, "F11", cases_key="successful"),
        _render_cases(run, target, "F12", cases_key="failure"),
    ]
