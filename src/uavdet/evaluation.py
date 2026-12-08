"""评估训练好的 10 类检查点，并导出全部证据。

职责
----
``evaluate_model`` 是 ``<run>/evaluation`` 目录唯一的写入者：跑一次原生验证，把证据
写成文件（对应 docs 内部接口约定 §1 的 schema）：

``metrics.json``、``per_class.csv``、``curves.npz`` + ``curves_meta.json``、
``confusion_matrix.npz`` + ``confusion_meta.json``、``predictions.jsonl``、
``ground_truth.jsonl``、``cases.json``（同内容另存 ``case_selection.json``）、
``evaluation.log``。

输入输出
--------
* 输入：``config``（``eval`` 段决定冻结的评估协议）、``run``（run 目录与 manifest）、
  ``weights``（要评估的权重）、``split``（通常是 ``val``），以及可选的 ``data_yaml``
  与 ``adapter`` 覆盖。
* 输出：上述文件 + 一个只含关键数字的摘要 dict（给 CLI 打印）。

两套绝不能混用的口径（产物里也写明了）
--------------------------------------
* **原生 mAP**（``map50``、``map50_95``、原生 P/R）直接来自那一次 Ultralytics 验证；
* **固定阈值案例分析**（:func:`match_detections`：``conf >= 0.25``、同类
  ``IoU >= 0.5``、贪心一对一）是另一次独立计算，只用来挑成功/失败样例。它不是 mAP，
  也永远不替代 mAP。

metrics.json 主要字段（本模块最终写出的 payload）
--------------------------------------------------
* ``run_id`` / ``scope`` / ``split``：结果归属（哪个 run、正式还是冒烟、哪个 split）；
* ``num_images`` / ``num_instances``：评估图片数与 GT 实例总数；
* ``weights_sha256`` / ``dataset_manifest_sha256`` / ``image_ids_digest``：这份结果
  对应哪份权重、哪份数据清单、哪批图片（可复现、可对账）；
* ``evaluator_name`` / ``evaluator_version``：出数的评估器与 ultralytics 版本；
* ``imgsz`` / ``conf`` / ``iou_nms`` / ``max_det`` / ``precision_mode``：冻结的评估
  协议与实际精度模式（FP32/FP16）；
* ``map50`` / ``map50_95`` / ``precision`` / ``recall``：原生指标，0-1；取不到就写
  ``null``（绝不写 0）；
* ``pr_definition``：原生 P/R 的文字定义（来自 adapter）；
* ``status``：``ok`` / ``partial`` / ``failed``（失败路径写 ``failed``）；
* ``warnings``：全部非致命问题；``cases``：固定阈值案例分析的总计（同样不是 mAP）；
* ``speed_ms``：preprocess/inference/postprocess 耗时；
* 本模块追加：``expected_images``、``complete``、``weights_path``、
  ``zero_area_detections``、``max_det_hits``、``max_det_hit_images``。

告警逻辑（数据诚实，绝不编造）
------------------------------
* 某类没有 GT → 该类指标是 ``N/A``（不是 0）；
* Ultralytics 不提供曲线/混淆矩阵 → 对应文件干脆不写，``status`` 变 ``partial``；
* ``zero_area_detections``：被裁剪成零面积（宽或高 <= 0）的检测数——这种框永远匹配
  不上 GT，保留只为如实反映验证器输出；
* ``max_det_hits``：检测数达到 ``max_det`` 的图片数——它们的检测被截断，可能压低召回
  （密场景、``conf=0.001`` 时尤其明显），所以只报事实、不假设它无关紧要；
* 图片集合与数据视图不一致、或数量少于配置期望 → 直接报错，或标 ``partial``。

与其他模块的关系
----------------
``training.resolve_data_yaml`` 负责找 data.yaml；``ultralytics_adapter`` 跑原生验证并
抽出指标/曲线/混淆矩阵；``artifacts`` 提供原子写与哈希；绘图与报告模块只读这里的
文件，绝不会为了画图重跑一次模型。
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import ultralytics_adapter
from .artifacts import (
    now_iso,
    read_json,
    sha256_file,
    sha256_text,
    write_json_atomic,
    write_text_atomic,
)
from .training import resolve_data_yaml
from .types import (
    CLASS_NAMES,
    NUM_CLASSES,
    EvaluationError,
    RunContext,
    UAVDetError,
    WeightError,
    bbox_iou,
)

__all__ = [
    "evaluate_model",
    "default_adapter",
    "match_detections",
    "select_cases",
]

#: 本模块负责、也是失败路径要写的产物清单（测试用它判断哪些文件该存在）。
EVALUATION_FILES: tuple[str, ...] = (
    "metrics.json",
    "per_class.csv",
    "predictions.jsonl",
    "ground_truth.jsonl",
    "cases.json",
    "evaluation.log",
    "case_selection.json",
)

# 案例分析口径的完整定义：会原样写进 cases.json 与 metrics.json，读者不必猜阈值从哪来。
MATCH_DEFINITION = (
    "fixed-threshold case analysis (separate from the native mAP): detections with "
    "confidence >= conf are visited in descending confidence order and greedily claim the "
    "best unclaimed ground-truth box of the SAME class with IoU >= iou (one-to-one). "
    "tp/fp/fn below are counts of this matching only; they are not precision/recall of the "
    "native PR curve and not a substitute for mAP."
)


# ---------------------------------------------------------------------------
# adapter wiring
# 适配器接线：默认走真实 Ultralytics，也允许注入替身（测试/旧版本）
# ---------------------------------------------------------------------------
def default_adapter(
    config: Mapping[str, Any],
    weights: Path,
    data_yaml: Path,
    split: str = "val",
    *,
    record: bool = True,
    save_dir: str | Path | None = None,
) -> ultralytics_adapter.ValidationOutcome:
    """真正调用 Ultralytics 验证的适配器入口（重依赖由 adapter 内部惰性 import）。

    参数：
        config: 已解析配置（``eval`` 段决定 imgsz/conf/iou/max_det/batch 等协议）。
        weights: 要评估的权重文件。
        data_yaml: 数据视图的 data.yaml。
        split: 评估哪个 split，默认 ``val``。
        record: 是否同时导出逐图预测/真值（评估阶段总是 True）。
        save_dir: 原生验证器允许写自己产物的目录。

    返回：
        ``ultralytics_adapter.ValidationOutcome``。

    副作用：
        ``save_dir`` 传 ``<run>/evaluation``，原生 validator 的产物就落在
        ``<run>/evaluation/ultralytics/`` 里，而不是 cwd 或某个 runs/ 树。
    """
    return ultralytics_adapter.run_native_validation(
        config, Path(weights), Path(data_yaml), split, record=record, save_dir=save_dir
    )


def _call_default_adapter(
    config: Mapping[str, Any],
    weights: Path,
    data_yaml: Path,
    split: str,
    run: RunContext,
) -> Any:
    """调用 :func:`default_adapter`，只在它真的声明了 ``save_dir`` 时才传 run 目录。

    参数：
        config/weights/data_yaml/split: 原样转交给适配器。
        run: 本次 run 的 RunContext（提供 ``evaluation_dir``）。

    返回：
        适配器的返回值（``ValidationOutcome``）。

    说明：
        改用 5 参数签名的替身适配器（测试或旧版本）仍能工作：先检查
        ``default_adapter`` 的签名里有没有 ``save_dir``，没有就按 5 参数调用。
    """
    # 函数内 import：只在需要反射签名时付这点开销（避免模块级导入噪音）。
    import inspect  # noqa: PLC0415 - trivial, kept local to the call site

    # 反射签名失败（某些包装对象）时按“不支持 save_dir”处理，走保守分支。
    accepts_save_dir = False
    try:
        accepts_save_dir = "save_dir" in inspect.signature(default_adapter).parameters
    except (TypeError, ValueError):
        accepts_save_dir = False
    # 支持就传 run 的 evaluation 目录；不支持则用 5 参数形式兼容旧适配器。
    if accepts_save_dir:
        return default_adapter(
            config, weights, data_yaml, split, record=True, save_dir=run.evaluation_dir
        )
    return default_adapter(config, weights, data_yaml, split, record=True)


# ---------------------------------------------------------------------------
# small helpers
# 小工具：类名/类数读取、日志与 JSONL 写出、坐标校验、数据视图定位
# ---------------------------------------------------------------------------
def _native_class_names(metrics: Any) -> list[str]:
    """从原生 metrics 对象读出类名列表（dict 或 list 两种形态）。

    参数：
        metrics: 原生 DetMetrics 对象（有 ``names`` 属性即可）。

    返回：
        按 class id 顺序排列的类名列表；读不出来（None、类型不认识、dict 的键不是
        0..n-1）时返回空列表——空列表表示“无法确认”，不是“没有类别”。
    """
    raw = getattr(metrics, "names", None)
    # dict 形态：键必须是 0..n-1 的连续整数，否则顺序不可信（返回空列表）。
    if isinstance(raw, Mapping) and raw:
        try:
            ordered = sorted((int(key), str(value)) for key, value in raw.items())
        except (TypeError, ValueError):
            return []
        if [index for index, _ in ordered] == list(range(len(ordered))):
            return [name for _, name in ordered]
        return []
    if isinstance(raw, (list, tuple)) and raw:
        return [str(name) for name in raw]
    return []


def _native_class_count(metrics: Any) -> int | None:
    """推断原生指标里有几个类别（读不出时返回 None，而不是 0）。

    参数：
        metrics: 原生 DetMetrics 对象。

    返回：
        类别数；优先用 ``nt_per_class`` 的长度（每类 GT 数），其次用 ``box.p`` /
        ``box.r`` / ``box.all_ap`` 数组的行数；都拿不到则 None。
    """
    raw = getattr(metrics, "nt_per_class", None)
    if raw is not None:
        try:
            size = int(np.asarray(raw).reshape(-1).size)
        except (TypeError, ValueError):
            size = 0
        if size:
            return size
    # 退路：box 分支上任一按类数组的行数也等于类别数。
    branch = getattr(metrics, "box", None)
    for attribute in ("p", "r", "all_ap"):
        value = getattr(branch, attribute, None) if branch is not None else None
        if value is None:
            continue
        try:
            array = np.asarray(value)
        except (TypeError, ValueError):
            continue
        if array.size:
            return int(array.shape[0])
    return None


def _write_log(lines: Sequence[str], run: RunContext) -> Path:
    """把若干行追加到 ``evaluation/evaluation.log``（绝不截断历史）。

    参数：
        lines: 要写的行；本函数给每行加 ISO 时间戳。
        run: 提供 ``evaluation_dir``。

    返回：
        日志文件路径。

    副作用：
        以追加模式写文件（重跑时历史仍在），目录不存在时创建。
    """
    target = run.evaluation_dir / "evaluation.log"
    run.evaluation_dir.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(f"{now_iso()} {line}\n")
    return target


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """写 JSONL：一行一个 JSON 对象。

    参数：
        path: 目标文件。
        rows: 逐行对象序列。

    返回：
        写入后的路径（原子写，失败时不会留下半个文件）。

    异常：
        ``allow_nan=False``：出现 NaN/inf 时 json 序列化直接抛 ValueError——这种值
        写进去也不是合法 JSON，宁可在写之前报错。
    """
    payload = "".join(
        json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    )
    return write_text_atomic(path, payload)


def _require_finite(values: Sequence[float], where: str) -> None:
    """确认一串数值全是有限值，否则抛 :class:`~uavdet.types.EvaluationError`。

    参数：
        values: 要检查的数值（坐标、置信度等）。
        where: 出错时用于定位的说明（例如 "prediction <image_id>"）。

    异常：
        任一值为 NaN/inf → EvaluationError（不静默修补坐标）。
    """
    for value in values:
        if not np.isfinite(float(value)):
            raise EvaluationError(f"{where} contains a non-finite coordinate: {value!r}")


def _view_split_ids(data_yaml: Path, split: str) -> list[str] | None:
    """数据视图里 ``split`` 的图片 id 列表（拿不到时返回 None）。

    参数：
        data_yaml: 视图的 data.yaml（``view_manifest.json`` 就在它旁边）。
        split: split 名字。

    返回：
        该 split 的 image_id 列表；视图没有 manifest、或没有这个 split 的记录时
        返回 None（表示“无法做集合比对”，不表示“0 张图”）。
    """
    from .data import load_view_manifest  # noqa: PLC0415 - avoid an import cycle

    # 手写的 data.yaml 旁边没有 view_manifest.json；这种情况只降级，不报错。
    try:
        manifest = load_view_manifest(data_yaml)
    except Exception:  # noqa: BLE001 - a hand-written data.yaml has no view manifest
        return None
    entries = ((manifest.get("splits") or {}).get(split) or {}).get("entries") or []
    if not entries:
        # 视图里没有这个 split 的记录（例如外部测试集），无法比对图片集合。
        return None
    return [str(entry["image_id"]) for entry in entries]


def _view_root(data_yaml: Path) -> Path:
    """数据视图根目录：data.yaml 所在目录（预测行里的 ``source_rel`` 相对它）。"""
    return Path(data_yaml).resolve().parent


def _dataset_manifest_sha256(run: RunContext, data_yaml: Path) -> str | None:
    """数据集清单的摘要：优先视图 manifest，其次 audit 副本，都没有则 None。

    参数：
        run: 本次 run（用于找 ``audit/data_manifest.json``）。
        data_yaml: 视图 data.yaml（旁边有 view_manifest.json）。

    返回：
        sha256 字符串或 None（读不到就如实返回 None，不编造摘要）。
    """
    from .data import load_view_manifest  # noqa: PLC0415 - avoid an import cycle

    # 视图 manifest 读不到就退回 audit 里的副本；两者都不是致命错误。
    try:
        manifest = load_view_manifest(data_yaml)
    except Exception:  # noqa: BLE001 - fall through to the audit copy
        manifest = {}
    # 首选视图里记录的源清单摘要（生成视图时写入，对应审计所依据的数据清单）。
    digest = manifest.get("source_manifest_digest")
    if digest:
        return str(digest)
    # 退路：audit 目录里保存的清单副本。
    audit_path = run.audit_dir / "data_manifest.json"
    if audit_path.exists():
        try:
            return str(read_json(audit_path).get("manifest_digest") or "")
        except Exception:  # noqa: BLE001 - an unreadable audit is not fatal here
            return None
    return None


# ---------------------------------------------------------------------------
# fixed-threshold matching (separate from native mAP)
# 固定阈值匹配：与原生 mAP 完全分开的案例分析口径（只用来挑样例）
# ---------------------------------------------------------------------------
def match_detections(
    predictions: Sequence[Mapping[str, Any]],
    ground_truth: Sequence[Mapping[str, Any]],
    *,
    conf: float = 0.25,
    iou: float = 0.5,
) -> dict[str, Any]:
    """固定阈值下的贪心一对一、同类匹配（案例分析口径，不是 mAP）。

    参数：
        predictions: 逐图预测行（含 ``detections``）。
        ground_truth: 逐图真值行（含 ``objects``）。
        conf: 检测被纳入匹配的最低置信度（默认 0.25，远高于原生 mAP 的 0.001）。
        iou: 同类框算匹配所需的最小 IoU（默认 0.5）。

    返回：
        ``{"conf","iou","definition","totals","images"}``：totals 是 tp/fp/fn/
        num_gt/num_detections/precision/recall；images 是逐图的计数、匹配明细与
        失败索引。

    异常：
        ``conf`` 不在 [0, 1]、``iou`` 不在 (0, 1]、预测与 GT 的图片集合不一致、或
        image_id 重复时，抛 :class:`~uavdet.types.EvaluationError`（绝不静默丢图）。

    副作用：无（只读入参，不写文件）。
    """
    # 先把阈值固定成局部 float，后面所有比较都用这两个值（口径不会中途漂移）。
    conf = float(conf)
    iou = float(iou)
    # 阈值本身先做合法性检查：越界配置是配置错误，不是数据问题。
    if not (0.0 <= conf <= 1.0):
        raise EvaluationError(f"case conf must be within [0, 1], got {conf}")
    if not (0.0 < iou <= 1.0):
        raise EvaluationError(f"case IoU must be within (0, 1], got {iou}")

    # 以 image_id 为键建索引，后面的匹配都以“同一张图”为单位进行。
    gt_by_id = {str(row["image_id"]): row for row in ground_truth}
    pred_by_id = {str(row["image_id"]): row for row in predictions}
    # 两张表必须覆盖完全相同的图片；差异只报前 5 个，便于快速定位。
    if set(gt_by_id) != set(pred_by_id):
        only_gt = sorted(set(gt_by_id) - set(pred_by_id))[:5]
        only_pred = sorted(set(pred_by_id) - set(gt_by_id))[:5]
        raise EvaluationError(
            "predictions and ground truth do not cover the same images "
            f"(only in GT: {only_gt}, only in predictions: {only_pred})"
        )
    # 建索引后条数没变，说明没有重复 image_id（重复会让“一对一”失去意义）。
    if len(gt_by_id) != len(ground_truth) or len(pred_by_id) != len(predictions):
        raise EvaluationError("duplicate image_id in predictions/ground truth")

    # 全量累计量：tp/fp/fn 以及 GT 总数、检测总数（分母用）。
    totals = {"tp": 0, "fp": 0, "fn": 0, "num_gt": 0, "num_detections": 0}
    images: list[dict[str, Any]] = []
    # 按 image_id 排序遍历：输出顺序稳定，cases.json 才可复现。
    for image_id in sorted(gt_by_id):
        gt_row = gt_by_id[image_id]
        pred_row = pred_by_id[image_id]
        gts = list(gt_row.get("objects") or [])
        dets = list(pred_row.get("detections") or [])

        # 先按 conf 过滤：低于阈值的检测根本不算候选（既不 TP 也不算 FP）。
        candidates = [
            {"index": index, "class_id": int(det["class_id"]),
             "confidence": float(det["confidence"]), "xyxy": [float(v) for v in det["xyxy"]]}
            for index, det in enumerate(dets)
            if float(det["confidence"]) >= conf
        ]
        # 按置信度降序；置信度相同时用原始下标做稳定排序，保证结果可复现。
        candidates.sort(key=lambda item: (-item["confidence"], item["index"]))
        # claimed[i] 表示第 i 个 GT 框已经被占用（保证一对一，不重复匹配）。
        claimed = [False] * len(gts)
        matches: list[dict[str, Any]] = []
        false_positive_indices: list[int] = []
        # 贪心匹配：每个检测只能认领一个尚未被占用的同类 GT（取 IoU 最大者）。
        for candidate in candidates:
            best_value = -1.0
            best_index: int | None = None
            for gt_index, gt in enumerate(gts):
                # 已被更高置信度的检测占用 → 跳过（一对一约束）。
                if claimed[gt_index]:
                    continue
                # 类别必须相同：同类才算匹配（跨类即使框重合也算 FP + FN）。
                if int(gt["class_id"]) != candidate["class_id"]:
                    continue
                # IoU 达到阈值才可能是候选项，并在候选里保留 IoU 最大的那个。
                value = bbox_iou(candidate["xyxy"], [float(v) for v in gt["xyxy"]])
                if value >= iou and value > best_value:
                    best_value = value
                    best_index = gt_index
            # 一个可认领的 GT 都没有 → 这个检测是误检（FP），记下它的原始下标。
            if best_index is None:
                false_positive_indices.append(candidate["index"])
                continue
            # 认领成功：占用该 GT，并记一条匹配（含置信度与实际 IoU）。
            claimed[best_index] = True
            matches.append(
                {
                    "det_index": candidate["index"],
                    "gt_index": best_index,
                    "class_id": candidate["class_id"],
                    "confidence": candidate["confidence"],
                    "iou": float(best_value),
                }
            )
        # 没被认领的 GT 就是漏检（FN）；TP/FP/FN 都只统计这个固定阈值口径。
        false_negative_indices = [index for index, flag in enumerate(claimed) if not flag]
        true_positives = len(matches)
        false_positives = len(false_positive_indices)
        false_negatives = len(false_negative_indices)
        num_gt = len(gts)
        # 逐图最高置信度是给样例排序用的特征，不参与 tp/fp/fn 计算。
        confidences = [float(det["confidence"]) for det in dets]
        totals["tp"] += true_positives
        totals["fp"] += false_positives
        totals["fn"] += false_negatives
        totals["num_gt"] += num_gt
        totals["num_detections"] += len(dets)
        # 样例挑选特征：类别集合 + GT 框的相对面积（按图像宽高归一化）。
        class_names = sorted({str(obj.get("class_name") or obj.get("class_id"))
                              for obj in gts})
        width = float(gt_row.get("width") or 0) or 0.0
        height = float(gt_row.get("height") or 0) or 0.0
        # 相对面积 = (框宽/图像宽) * (框高/图像高)，用来描述该图的物体尺度。
        areas: list[float] = []
        if width > 0 and height > 0:
            for obj in gts:
                x1, y1, x2, y2 = (float(v) for v in obj.get("xyxy", [0, 0, 0, 0]))
                areas.append(max(0.0, (x2 - x1) / width) * max(0.0, (y2 - y1) / height))
        # 排序后取中位数（偶数个时取偏大的那个，够用且无歧义；无 GT 则 None）。
        areas.sort()
        median_area = areas[len(areas) // 2] if areas else None
        # 逐图记录：计数、匹配明细与失败索引，供 cases.json 与报告图使用。
        images.append(
            {
                "image_id": image_id,
                "num_gt": num_gt,
                "num_detections": len(dets),
                "num_candidates": len(candidates),
                "classes": class_names,
                "gt_median_rel_area": median_area,
                "tp": true_positives,
                "fp": false_positives,
                "fn": false_negatives,
                "max_conf": max(confidences) if confidences else None,
                "matches": matches,
                "false_positive_indices": false_positive_indices,
                "false_negative_indices": false_negative_indices,
            }
        )

    # 汇总 P/R：分母为 0 时写 None（不可计算），绝不写成 0。
    precision = (totals["tp"] / (totals["tp"] + totals["fp"])
                 if (totals["tp"] + totals["fp"]) else None)
    recall = (totals["tp"] / (totals["tp"] + totals["fn"])
              if (totals["tp"] + totals["fn"]) else None)
    totals["precision"] = precision
    totals["recall"] = recall
    # definition 原样带上口径说明，让读产物的人知道这不是 mAP。
    return {
        "conf": conf,
        "iou": iou,
        "definition": MATCH_DEFINITION,
        "totals": totals,
        "images": images,
    }


def _case_features(image: Mapping[str, Any]) -> dict[str, Any]:
    """一条案例的轻量特征，随案例记录一起写出（可复现地解释“为什么挑它”）。

    参数：
        image: :func:`match_detections` 输出里的单图记录。

    返回：
        dict：``classes``（类别名排序列表）、``gt_median_rel_area``、``num_gt``、
        ``num_candidates``；缺失值给 None/0，不做推断。
    """
    classes = sorted({str(name) for name in image.get("classes") or []})
    area = image.get("gt_median_rel_area")
    return {
        "classes": classes,
        "gt_median_rel_area": None if area is None else float(area),
        "num_gt": int(image.get("num_gt") or 0),
        "num_candidates": int(image.get("num_candidates") or 0),
    }


def select_cases(match: Mapping[str, Any], *, max_cases: int = 6,
                 explicit_ids: Sequence[str] = ()) -> dict[str, Any]:
    """确定性地挑出成功/失败样例（供 cases.json 与报告图 F11/F12 使用）。

    参数：
        match: :func:`match_detections` 的返回值。
        max_cases: 每个面板最多几张图。
        explicit_ids: 配置 ``eval.case_images`` 里点名的图片 id（永远优先）。

    规则：
        成功 = 该图无 FN 也无 FP（严格口径）；严格口径一张都挑不出时，退到
        “tp>=3、precision>=0.8 且 tp/num_gt>=0.4”的宽松口径，并把 criterion 写进
        每条记录。失败 = 至少有一个 FN 或 FP。点名图片标 ``user_selected``，避免
        被误当成自动排序的结果。

    返回：
        ``{"created_at","conf","iou","successful_criterion","explicit_case_images",
        "ignored_case_images","selection_rules","successful","failure"}``。

    副作用：无（只读 match，不写文件）。
    """
    # 每个面板至少 1 张：配置写 0 也不会让 [:limit - len(explicit)] 这类切片变负。
    limit = max(1, int(max_cases))
    # 这两个阈值只用于文字说明：reason 里要写清“在什么阈值下算成功”。
    conf = float(match.get("conf", 0.25))
    iou = float(match.get("iou", 0.5))
    images = list(match.get("images") or [])
    by_id = {str(image["image_id"]): image for image in images}
    # 用户点名的图片只保留确实存在的；不存在的要单独记下来告知调用方。
    explicit = [by_id[str(image_id)] for image_id in explicit_ids if str(image_id) in by_id]
    ignored_explicit = [str(image_id) for image_id in explicit_ids if str(image_id) not in by_id]

    # 严格口径：该图 GT 非空，且没有漏检也没有误检。
    successful = [
        image for image in images
        if int(image["num_gt"]) > 0 and int(image["fn"]) == 0 and int(image["fp"]) == 0
    ]
    criterion = "strict_no_fn_no_fp"
    if not successful:
        # 密场景的文档化降级：VisDrone 单图常有 40-900 个目标，即使模型不错也很难
        # 做到“零漏检零误检”。此时用“tp>=3、precision>=0.8、召回占比>=0.4”的宽松
        # 口径，并且每条记录都带 criterion，图注里必须说明用的是哪一档。
        successful = [
            image for image in images
            if int(image["tp"]) >= 3
            and int(image["tp"]) + int(image["fp"]) > 0
            and int(image["tp"]) / (int(image["tp"]) + int(image["fp"])) >= 0.8
            and int(image["tp"]) / max(1, int(image["num_gt"])) >= 0.4
        ]
        # 只有真的挑到了才改标签，否则保留“严格口径下无候选”的事实。
        if successful:
            criterion = "relaxed_high_precision_partial_recall"
    # 成功样例排序：匹配数多优先 → GT 多 → 最高置信度高 → image_id（保证确定性）。
    successful.sort(
        key=lambda image: (
            -int(image["tp"]),
            -int(image["num_gt"]),
            -(float(image["max_conf"]) if image.get("max_conf") is not None else 0.0),
            str(image["image_id"]),
        )
    )
    # 失败样例：固定阈值下至少有一个漏检或误检的图片。
    failure = [
        image for image in images if int(image["fn"]) > 0 or int(image["fp"]) > 0
    ]
    # 失败样例排序：错误总数多优先 → 漏检多 → GT 多 → image_id（保证确定性）。
    failure.sort(
        key=lambda image: (
            -(int(image["fn"]) + int(image["fp"])),
            -int(image["fn"]),
            -int(image["num_gt"]),
            str(image["image_id"]),
        )
    )

    # 成功记录 = 用户点名的（最多 limit 张）+ 自动挑选的（补足到 limit 张）。
    success_records = [
        {
            "image_id": str(image["image_id"]),
            "criterion": "user_selected",
            "reason": "explicitly requested through eval.case_images (not an automatic ranking)",
            "num_gt": int(image["num_gt"]),
            "tp": int(image["tp"]),
            "fp": int(image["fp"]),
            "fn": int(image["fn"]),
            "max_conf": image.get("max_conf"),
            **_case_features(image),
        }
        for image in explicit[:limit]
    ] + [
        {
            "image_id": str(image["image_id"]),
            "criterion": criterion,
            "reason": (
                f"all {int(image['num_gt'])} ground-truth object(s) matched at "
                f"conf>={conf:g} and IoU>={iou:g}, no false positive"
                if criterion == "strict_no_fn_no_fp"
                else (
                    f"relaxed success: {int(image['tp'])}/{int(image['num_gt'])} ground-truth "
                    f"object(s) matched at conf>={conf:g} and IoU>={iou:g} with "
                    f"{int(image['fp'])} false positive(s); the strict no-FN/no-FP rule had "
                    f"no candidate in this validation set"
                )
            ),
            "num_gt": int(image["num_gt"]),
            "tp": int(image["tp"]),
            "fp": int(image["fp"]),
            "fn": int(image["fn"]),
            "max_conf": image.get("max_conf"),
            **_case_features(image),
        }
        for image in successful[:limit - len(explicit)]
    ]
    # 失败记录：reason 用人类语言说明错在哪，failure_kinds 给机器读的标签。
    failure_records = []
    for image in failure[:limit]:
        kinds: list[str] = []
        if int(image["fn"]) > 0:
            # 漏检：有 GT 没被任何检测认领。
            kinds.append("false_negative")
        if int(image["fp"]) > 0:
            # 误检：有检测没认领到任何同类 GT。
            kinds.append("false_positive")
        if int(image["num_gt"]) > 0 and int(image["num_candidates"]) == 0:
            # 该图有 GT，但没有任何检测超过 conf 阈值（整图漏检）。
            kinds.append("no_detection_above_conf")
        # parts 是给图注直接引用的人话说明。
        parts = []
        if int(image["fn"]) > 0:
            parts.append(f"missed {int(image['fn'])} ground-truth object(s)")
        if int(image["fp"]) > 0:
            parts.append(f"{int(image['fp'])} false positive(s)")
        failure_records.append(
            {
                "image_id": str(image["image_id"]),
                "reason": "; ".join(parts) if parts else "matched nothing",
                "num_gt": int(image["num_gt"]),
                "tp": int(image["tp"]),
                "fp": int(image["fp"]),
                "fn": int(image["fn"]),
                "failure_kinds": kinds,
                **_case_features(image),
            }
        )
    # 返回值本身就是 cases.json 的 payload：规则也一并写出，读者不必翻代码。
    return {
        "created_at": now_iso(),
        "conf": conf,
        "iou": iou,
        "successful_criterion": criterion,
        "explicit_case_images": [str(image["image_id"]) for image in explicit],
        "ignored_case_images": ignored_explicit,
        "selection_rules": {
            "successful": (
                "no false negative and no false positive at the fixed threshold; ranked by "
                "matched objects, then ground-truth count, then highest confidence, then image_id"
            ),
            "successful_relaxed": (
                "only when no strict candidate exists: tp>=3, precision>=0.8 and tp/num_gt>=0.4, "
                "ranked like the strict rule; every record carries its criterion"
            ),
            "failure": (
                "at least one false negative or false positive at the fixed threshold; ranked by "
                "error count, then false negatives, then ground-truth count, then image_id"
            ),
            "threshold_note": MATCH_DEFINITION,
        },
        "successful": success_records,
        "failure": failure_records,
    }


# ---------------------------------------------------------------------------
# the evaluation stage
# 评估主流程：调适配器 → 校验 → 抽指标/曲线/矩阵 → 写全部产物
# ---------------------------------------------------------------------------
def evaluate_model(
    config: Mapping[str, Any],
    run: RunContext,
    weights: Path,
    split: str = "val",
    *,
    data_yaml: Path | None = None,
    adapter: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """本阶段的对外入口：校验权重存在 → 定位 data.yaml → 写全部评估产物。

    参数：
        config: 已解析配置（``eval`` 段是冻结的评估协议）。
        run: 本次 run 的 RunContext。
        weights: 要评估的权重文件。
        split: 评估哪个 split，默认 ``val``。
        data_yaml: 显式覆盖数据清单；None 时走 resolve_data_yaml。
        adapter: 注入的适配器（默认走 ultralytics_adapter）。

    返回：
        摘要 dict（mAP/P/R、图片数、max_det_hits、status、warnings 等）。

    异常：
        权重不是文件 → :class:`~uavdet.types.WeightError`；评估过程中的其它异常
        先写日志与 failed 版 metrics.json，再包装成
        :class:`~uavdet.types.EvaluationError` 上抛（项目自家异常与
        KeyboardInterrupt 之类原样上抛）。

    副作用：
        创建并写入 ``<run>/evaluation``（本目录唯一的写入者）。
    """
    # 先建目录：失败路径也要往里写日志与 failed 版 metrics.json。
    run.evaluation_dir.mkdir(parents=True, exist_ok=True)
    # 权重必须是真实文件：评估不允许“没有权重也出一份结果”。
    weights = Path(weights)
    if not weights.is_file():
        raise WeightError(
            f"weights not found: {weights}; the evaluation must run on the real best.pt "
            f"of this run (or an explicitly passed 10-class checkpoint)"
        )
    # data.yaml 复用训练阶段的定位逻辑（显式参数 → manifest → 审计重建）。
    data_yaml_path = resolve_data_yaml(config, run, data_yaml)
    # 先记下权重指纹：之后所有产物都能对上“评的是哪份权重”。
    weights_sha256 = sha256_file(weights)
    evaluation = dict(config["eval"])
    # 开头几行把这次评估的可追溯信息写进日志（run、split、权重指纹、协议）。
    log_lines: list[str] = [
        f"run={run.run_id} scope={config.get('scope', run.scope)} split={split}",
        f"weights={weights} sha256={weights_sha256}",
        f"data_yaml={data_yaml_path}",
        # conf 是原生 mAP 的扫描下限（0.001，不等于 GUI 的 0.25）；max_det 是每图上限。
        f"protocol: imgsz={evaluation['imgsz']} conf={evaluation['conf']} "
        f"iou_nms={evaluation['iou']} max_det={evaluation['max_det']} batch={evaluation['batch']}",
    ]
    # 真正的评估在 _evaluate 里；这里只负责“成功就返回、失败就留下证据”。
    try:
        return _evaluate(
            config=config,
            run=run,
            weights=weights,
            weights_sha256=weights_sha256,
            data_yaml=data_yaml_path,
            split=split,
            adapter=adapter,
            log_lines=log_lines,
        )
    except BaseException as exc:  # noqa: BLE001 - log, then re-raise
        # 失败也要留痕：写日志 + 写一份 status=failed 的 metrics.json，再上抛。
        _write_log(log_lines + [f"FAILED {type(exc).__name__}: {exc}"], run)
        _write_failure_metrics(run, config, split, weights_sha256, exc)
        # KeyboardInterrupt/SystemExit 与项目自家异常原样上抛；其余包成 EvaluationError。
        if not isinstance(exc, Exception) or isinstance(exc, UAVDetError):
            raise
        raise EvaluationError(f"evaluation failed: {type(exc).__name__}: {exc}") from exc


def _write_failure_metrics(
    run: RunContext,
    config: Mapping[str, Any],
    split: str,
    weights_sha256: str,
    exc: BaseException,
) -> None:
    """评估失败时也要留下一份“明确的失败” metrics.json。

    参数：
        run/config/split/weights_sha256: 归属信息，原样写进 payload。
        exc: 触发失败的异常（只记类型与消息）。

    副作用：
        覆盖写 ``evaluation/metrics.json``：``status="failed"``、``warnings=[异常]``、
        所有指标为 ``null``（取不到 ≠ 0）。写盘失败就放弃（原始异常更重要）。
    """
    payload = {
        "run_id": run.run_id,
        "scope": str(config.get("scope", run.scope)),
        "split": str(split),
        # 没评估成功就是 0 张图 / 0 个实例，绝不沿用上一次的结果。
        "num_images": 0,
        "num_instances": 0,
        "weights_sha256": weights_sha256,
        # 明确标记失败：报告代码据此拒绝把这份文件当成结果。
        "status": "failed",
        "warnings": [f"{type(exc).__name__}: {exc}"],
        # 指标一律 null：没算出来 ≠ 算出来是 0。
        "map50": None,
        "map50_95": None,
        "precision": None,
        "recall": None,
    }
    # 兜底写盘；写不进去也不抛（要保留的是原始异常）。
    try:
        write_json_atomic(run.evaluation_dir / "metrics.json", payload)
    except Exception:  # noqa: BLE001 - the original error is what matters
        return


def _evaluate(
    *,
    config: Mapping[str, Any],
    run: RunContext,
    weights: Path,
    weights_sha256: str,
    data_yaml: Path,
    split: str,
    adapter: Callable[..., Any] | None,
    log_lines: list[str],
) -> dict[str, Any]:
    """真正的评估实现：调适配器 → 校验 → 抽指标/曲线/矩阵 → 写全部文件。

    参数都是 :func:`evaluate_model` 已校验/解析好的值（关键字专用，避免位置传错）：
        config/run/weights/weights_sha256/data_yaml/split、注入的 adapter，以及
        已开始记录的 log_lines（本函数会继续往里追加）。

    返回：
        摘要 dict（原生指标、图片数、cases 总计、status、warnings 等）。

    异常：
        缺预测/GT 证据、图片集合与数据视图不一致、类数或类序不对时，抛
        :class:`~uavdet.types.EvaluationError` / ``WeightError``。

    副作用：
        写 ``<run>/evaluation`` 下的全部产物（JSONL/NPZ/CSV/JSON/日志）。
    """
    # 冻结的评估协议，逐项含义（改任何一项都必须重跑一次正式评估）：
    #   imgsz      验证输入边长（letterbox 后的正方形边长）
    #   conf       原生 mAP 的置信度扫描下限（0.001，为画完整 PR 曲线；非 GUI 的 0.25）
    #   iou        验证/推理时 NMS 的 IoU 阈值（0.70），不是 mAP 匹配用的 IoU
    #   max_det    每图最多保留的检测框数（3000，密场景放宽；见 max_det_hits 告警）
    #   case_conf  固定阈值案例分析用的置信度（0.25）
    #   case_iou   案例分析用的同类匹配 IoU（0.50）
    #   max_cases  成功/失败面板各最多几张图（6）
    evaluation = dict(config["eval"])
    # 适配器：默认走真实 Ultralytics；注入的替身必须保持同样的 5 参数签名。
    if adapter is None:
        outcome = _call_default_adapter(config, weights, data_yaml, split, run)
    else:
        # 注入的适配器必须保持冻结的 5 参数签名（集成测试就是按这个签名注入的）。
        outcome = adapter(config, weights, data_yaml, split, record=True)

    # 适配器自己的告警（设备回退、plots 被强制打开等）先收进来。
    warnings: list[str] = list(getattr(outcome, "warnings", []) or [])
    metrics_object = getattr(outcome, "metrics", None)
    # 没有原生指标对象就没有 mAP 可谈，直接报错而不是写一份空指标。
    if metrics_object is None:
        raise EvaluationError("the adapter returned no native metrics object")

    # 类数与类序硬校验：所有证据都按固定 10 类顺序解释，错序就是错归因。
    names = _native_class_names(metrics_object)
    class_count = len(names) if names else _native_class_count(metrics_object)
    if class_count != NUM_CLASSES:
        raise WeightError(
            f"the evaluated weights do not describe {NUM_CLASSES} classes "
            f"(found {class_count if class_count is not None else 'an unverifiable count'}"
            f"{', names: ' + str(names) if names else ''}); this project evaluates the fixed "
            f"VisDrone class order {list(CLASS_NAMES)} only"
        )
    # 类名必须与固定顺序完全一致（不是集合同，是顺序同）。
    if names and tuple(names) != CLASS_NAMES:
        raise WeightError(
            f"the evaluated weights use the class order {names}, but this project requires "
            f"{list(CLASS_NAMES)}; per-class evidence would be attributed to the wrong class"
        )
    # 连类名都没有时只能校验类数，必须告警说明“只验证了数量”。
    if not names:
        warnings.append(
            "the native metrics object exposed no class names; only the class count could be "
            "verified against the fixed VisDrone order"
        )

    # 逐图证据：预测、真值与 id 列表必须来自同一次验证。
    predictions = [dict(row) for row in getattr(outcome, "predictions", []) or []]
    ground_truth = [dict(row) for row in getattr(outcome, "ground_truth", []) or []]
    image_ids = [str(value) for value in getattr(outcome, "image_ids", []) or []]
    # 没有 GT 就没有评估对象；没有预测就无法逐图追溯——两者都直接报错。
    if not ground_truth:
        raise EvaluationError("the adapter exported no ground truth; nothing was evaluated")
    if not predictions:
        raise EvaluationError(
            "the adapter exported no predictions, so the per-image evidence of this pass is "
            "missing; refusing to write an evaluation that cannot be traced"
        )
    # id 顺序也要一致：否则“第 i 张图”在两个文件里指的不是同一张。
    if image_ids != [str(row["image_id"]) for row in ground_truth]:
        raise EvaluationError(
            "the adapter's image_ids do not match its ground-truth rows; the evaluated id set "
            "is inconsistent"
        )
    # 重复 id 会让逐图证据互相覆盖，不能当作完整评估。
    if len(set(image_ids)) != len(image_ids):
        raise EvaluationError("the adapter exported duplicate image ids")

    # 与数据视图的图片集合对账：不一致说明这次验证不完整，不能当结果发布。
    expected_ids = _view_split_ids(data_yaml, split)
    if expected_ids is not None:
        expected = sorted(expected_ids)
        evaluated = sorted(image_ids)
        if expected != evaluated:
            missing = sorted(set(expected) - set(evaluated))[:5]
            extra = sorted(set(evaluated) - set(expected))[:5]
            raise EvaluationError(
                f"the validation pass evaluated {len(evaluated)} image(s) but the dataset view "
                f"of split '{split}' lists {len(expected)} (missing: {missing}, unexpected: "
                f"{extra}). An incomplete validation is not reported as a result."
            )
    # 正式 run 读不到视图清单时只告警（外部数据视图/手写 data.yaml 很常见）。
    elif run.scope == "formal":
        warnings.append(
            "the dataset view manifest was not readable, so the evaluated image ids could only "
            "be checked for internal consistency"
        )

    # 逐行体检：必备字段、图像尺寸、num_* 一致性、坐标有限性（不静默修补）。
    _validate_rows(predictions, ground_truth)

    num_images = len(image_ids)  # 评估图片数
    num_instances = sum(int(row["num_objects"]) for row in ground_truth)  # GT 实例总数
    # 每类 GT 计数：per-class 的 N/A 判定与告警都靠它。
    gt_counts = [0] * NUM_CLASSES
    for row in ground_truth:
        for obj in row["objects"]:
            class_id = int(obj["class_id"])
            # GT 的类 id 越界 = 数据视图坏了（标签不该出现 0-9 以外的类）。
            if not 0 <= class_id < NUM_CLASSES:
                raise EvaluationError(f"ground truth contains class id {class_id} outside 0-9")
            gt_counts[class_id] += 1
    for row in predictions:
        for det in row["detections"]:
            class_id = int(det["class_id"])
            # 预测里出现 0-9 以外的类 id，说明这份权重不是 10 类 VisDrone 模型。
            if not 0 <= class_id < NUM_CLASSES:
                raise WeightError(
                    f"a prediction carries class id {class_id} outside the 10 VisDrone classes; "
                    f"the checkpoint is not a 10-class VisDrone model"
                )

    # 评估图片 id 的摘要：与数据视图对账，可复现。
    image_ids_digest = sha256_text("\n".join(sorted(image_ids)))
    # 适配器附带的原生协议细节（混淆矩阵阈值、实际精度等）；取不到就是空 dict。
    details = getattr(outcome, "details", {}) or {}

    # ---- 每类指标：按固定类序写 per_class.csv；没有 GT 的类是 N/A ----
    # 每类的 ap50 = AP@IoU 0.5、ap50_95 = AP 在 IoU 0.5:0.95 上的平均（都是 0-1 分数）。
    per_class = ultralytics_adapter.extract_per_class(metrics_object, gt_counts)
    _write_per_class_csv(run.evaluation_dir / "per_class.csv", per_class)
    # 无 GT 的类不是 0 分，而是“不可算”；逐类提醒读者（图里也必须显示 N/A）。
    for row in per_class:
        if row["num_gt"] == 0:
            warnings.append(
                f"class {row['class_id']} ({row['class_name']}) has no ground truth in this "
                f"split: its metrics are N/A, not 0"
            )

    # ---- 原生曲线与混淆矩阵：这个版本不提供就不写文件，status 降为 partial ----
    status = "ok"
    curves = ultralytics_adapter.extract_curves(
        metrics_object, version=getattr(outcome, "evaluator_version", None)
    )
    # 没有原生曲线数组：宁可不写，也不造一组假曲线。
    if curves is None:
        status = "partial"
        warnings.append(
            f"ultralytics {getattr(outcome, 'evaluator_version', '?')} exposed no native curve "
            f"arrays; curves.npz/curves_meta.json were not written instead of being invented"
        )
    # 混淆矩阵阈值取自原生 validator：conf 用它实际跑的值，iou 用 adapter 报的值。
    # 导出形状 (nc+1, nc+1)：行 = 真值、列 = 预测，最后一行/列是背景（bg）。
    confusion = ultralytics_adapter.extract_confusion(
        metrics_object,
        conf=details.get("confusion_conf", evaluation["conf"]),
        iou=details.get("confusion_iou"),
        version=getattr(outcome, "evaluator_version", None),
    )
    # 没有原生混淆矩阵：同样不写文件（不是写一个全 0 矩阵）。
    if confusion is None:
        status = "partial"
        warnings.append(
            f"ultralytics {getattr(outcome, 'evaluator_version', '?')} exposed no native "
            f"confusion matrix; confusion_matrix.npz/confusion_meta.json were not written"
        )
    # 原生矩阵全 0（例如没开 plots）时宁可不写，也不发布一个没填过的矩阵。
    elif num_instances > 0 and int(confusion[0].sum()) == 0:
        status = "partial"
        warnings.append(
            "the native confusion matrix is all zeros even though ground truth was evaluated; "
            "confusion_matrix.npz/confusion_meta.json were not written instead of publishing a "
            "matrix that was never filled"
        )
        confusion = None

    # ---- 固定阈值案例分析（case_conf/case_iou）：只用于挑样例，不是 mAP ----
    match = match_detections(
        predictions,
        ground_truth,
        conf=float(evaluation["case_conf"]),
        iou=float(evaluation["case_iou"]),
    )
    cases = select_cases(
        match,
        max_cases=int(evaluation["max_cases"]),
        explicit_ids=[str(value) for value in (evaluation.get("case_images") or [])],
    )
    write_json_atomic(run.evaluation_dir / "cases.json", cases)
    # 计划 02 §2 里这个产物叫 case_selection.json；两个名字都写（同内容，一份事实来源）。
    write_json_atomic(run.evaluation_dir / "case_selection.json", cases)
    totals = match["totals"]
    # 日志里明确写“这不是 mAP”，防止读者把 tp/fp/fn 当成 mAP 指标。
    log_lines.append(
        f"case analysis (NOT mAP): conf>={match['conf']:g} iou>={match['iou']:g} "
        f"tp={totals['tp']} fp={totals['fp']} fn={totals['fn']} "
        f"precision={totals['precision']} recall={totals['recall']}"
    )

    # ---- 两条数据质量告警：不影响指标计算，但必须让读者知道该怎么解读 ----
    # 被裁剪成零面积的检测：永远匹配不上 GT，只用于解释“为什么有些候选白给了”。
    zero_area = _zero_area_count(predictions)
    if zero_area:
        warnings.append(
            f"{zero_area} exported detection(s) have zero width or height after the "
            f"evaluator clipped them to the image; they cannot match any ground-truth box "
            f"and are kept only because the export mirrors the validator output"
        )
    # 触顶判定：某图导出的检测数 >= max_det 时，结果可能被这个上限截断。
    max_det_hits = _max_det_hit_ids(predictions, int(evaluation["max_det"]))
    if max_det_hits:
        warnings.append(
            f"{len(max_det_hits)}/{len(predictions)} evaluated image(s) reached "
            f"max_det={int(evaluation['max_det'])}; their detections are truncated at that "
            f"limit, which can cap recall on dense scenes. Raise eval.max_det or record why "
            f"this level is acceptable for the formal run."
        )
        # 告警里说清“可以调大 max_det，或者记录为什么这个上限可接受”。
        log_lines.append(
            f"max_det warning: {len(max_det_hits)} image(s) hit max_det={int(evaluation['max_det'])}"
        )

    # ---- 组装 metrics.json ----
    # 下面每个参数都会变成 metrics.json 的一个字段（由 extract_metrics 组装）：
    #   num_images/num_instances   本次评估的图片数与 GT 实例总数
    #   run_id/scope/split         结果归属（哪个 run、正式/冒烟、哪个 split）
    #   weights_sha256             被评估权重的 SHA256（证据可追溯）
    #   dataset_manifest_sha256    数据清单摘要（读不到时 None，不编造）
    #   image_ids_digest           评估图片 id 排序后的 SHA256（与视图对账）
    #   data_view_root             数据视图根目录（source_rel 相对它）
    #   imgsz/conf/iou_nms/max_det 冻结的评估协议（conf=0.001 是 mAP 的扫描下限）
    #   precision_mode             实际精度模式（FP32/FP16，由 quantize 推断）
    #   cases                      固定阈值案例分析的总计（与 mAP 无关）
    #   speed                      预处理/推理/后处理耗时
    metrics = ultralytics_adapter.extract_metrics(
        metrics_object,
        num_images=num_images,
        num_instances=num_instances,
        run_id=run.run_id,
        scope=str(config.get("scope", run.scope)),
        split=str(split),
        weights_sha256=weights_sha256,
        dataset_manifest_sha256=_dataset_manifest_sha256(run, data_yaml),
        image_ids_digest=image_ids_digest,
        data_view_root=str(_view_root(data_yaml)),
        imgsz=int(evaluation["imgsz"]),
        conf=float(evaluation["conf"]),
        iou_nms=float(evaluation["iou"]),
        max_det=int(evaluation["max_det"]),
        precision_mode=_precision_mode(details),
        cases={
            "conf": match["conf"],
            "iou": match["iou"],
            "tp": int(totals["tp"]),
            "fp": int(totals["fp"]),
            "fn": int(totals["fn"]),
        },
        speed=getattr(outcome, "speed", None) or {},
        warnings=[],
        evaluator_name=str(getattr(outcome, "evaluator_name", "ultralytics.DetectionValidator")),
        evaluator_version=getattr(outcome, "evaluator_version", None),
    )
    # extract_metrics 也会报告“某个指标取不到”，一并并入总告警。
    warnings.extend(metrics.get("warnings") or [])
    # 原生指标不完整（例如该版本没有 mAP），整体状态跟着降级。
    if metrics["status"] == "partial":
        status = "partial"
    # 完整性：与配置期望的 split 图片数比对（计划 03 B07/§7：正式验证必须正好覆盖
    # 交付的 548 张，不能是子集）。
    expected_images = _expected_images_for_split(config, split)
    metrics["expected_images"] = expected_images  # 期望张数（None = 无建模）
    metrics["complete"] = bool(expected_images is None or num_images == expected_images)
    if expected_images is None:
        warnings.append(
            f"no configured expected image count for split '{split}'; completeness cannot be "
            f"checked against the audit expectations"
        )
    elif num_images != expected_images:
        warnings.append(
            f"evaluated {num_images} image(s) but the configured expected count for split "
            f"'{split}' is {expected_images}; this validation is incomplete"
        )
        status = "partial"
    # 权重绝对路径也记下来便于人工核对（sha256 仍是主证据）。
    metrics["weights_path"] = str(weights)
    # 零面积框计数：被裁剪成一条线/一个点的框，永远匹配不上 GT。
    metrics["zero_area_detections"] = zero_area
    # 触顶图片数：检测数达到 max_det 的图片，其召回可能被上限截断。
    metrics["max_det_hits"] = len(max_det_hits)
    # 只留前 50 个 id，避免密场景下 metrics.json 无限膨胀。
    metrics["max_det_hit_images"] = max_det_hits[:50]
    # 最终状态：ok / partial；失败路径由 _write_failure_metrics 写成 failed。
    metrics["warnings"] = warnings
    metrics["status"] = status

    # ---- 落盘：JSONL 每次整份重写（不是追加），重跑不会出现重复行 ----
    _write_jsonl(run.evaluation_dir / "predictions.jsonl", predictions)
    _write_jsonl(run.evaluation_dir / "ground_truth.jsonl", ground_truth)
    # 有曲线就写 npz + meta；没有就完全不写（不写空文件）。
    # curves.npz 里是 recall/conf 轴与按“每类 + 均值行”堆叠的 pr/f1/p_conf/r_conf 数组。
    if curves is not None:
        arrays, curves_meta = curves
        np.savez_compressed(run.evaluation_dir / "curves.npz", **arrays)
        write_json_atomic(run.evaluation_dir / "curves_meta.json", curves_meta)
    # 混淆矩阵同理：矩阵 + 元数据一起写。
    if confusion is not None:
        matrix, confusion_meta = confusion
        np.savez_compressed(run.evaluation_dir / "confusion_matrix.npz", matrix=matrix)
        write_json_atomic(run.evaluation_dir / "confusion_meta.json", confusion_meta)
    # metrics.json 最后写：它是对上面所有产物的总结，前面失败就不会留下它。
    write_json_atomic(run.evaluation_dir / "metrics.json", metrics)

    # 收尾日志：图片数、原生指标、最终状态与告警条数。
    log_lines.extend(
        [
            f"images={num_images} instances={num_instances}",
            f"native mAP50={metrics['map50']} mAP50-95={metrics['map50_95']} "
            f"P={metrics['precision']} R={metrics['recall']}",
            f"status={status} warnings={len(warnings)}",
        ]
    )
    _write_log(log_lines, run)

    # 返回摘要：只放 CLI/报告需要的数字与状态，完整证据在各文件里。
    return {
        "map50": metrics["map50"],
        "map50_95": metrics["map50_95"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "num_images": num_images,
        "num_instances": num_instances,
        "expected_images": metrics.get("expected_images"),
        "complete": metrics.get("complete", True),
        "max_det_hits": metrics.get("max_det_hits", 0),
        "status": status,
        "warnings": warnings,
        "weights_sha256": weights_sha256,
        "split": str(split),
        "cases": {"conf": match["conf"], "iou": match["iou"],
                  "tp": int(totals["tp"]), "fp": int(totals["fp"]), "fn": int(totals["fn"])},
    }


def _max_det_hit_ids(predictions: Sequence[Mapping[str, Any]], max_det: int) -> list[str]:
    """检测数达到 ``max_det`` 的图片 id 列表（结果可能被截断）。

    参数：
        predictions: 逐图预测行（读其中的 ``num_detections``）。
        max_det: 本次验证的每图检测上限。

    返回：
        image_id 列表；``max_det <= 0`` 时返回空列表（该配置不限制检测数）。

    说明：
        配置注释承诺过这条告警：密场景下 ``conf=0.001`` 时候选框很容易超过上限，
        从而悄悄压低召回。这里只把事实报出来，不假设它无关紧要。
    """
    limit = int(max_det)
    # 非正上限代表“不限制”，没有可触顶的对象。
    if limit <= 0:
        return []
    # 用 >= 判定：正好等于上限也说明这一图的候选可能还没取完。
    return [
        str(row.get("image_id", "?"))
        for row in predictions
        if int(row.get("num_detections") or 0) >= limit
    ]


def _zero_area_count(predictions: Sequence[Mapping[str, Any]]) -> int:
    """统计被裁剪成零面积（宽或高 <= 0）的导出检测数。

    参数：
        predictions: 逐图预测行（读每条的 ``xyxy``）。

    返回：
        零面积检测的条数。

    说明：
        这种框永远不可能与任何 GT 匹配成功；保留它只是因为导出要如实反映验证器
        的输出，并把这个事实写进 metrics.json 的告警里。
    """
    count = 0
    for row in predictions:
        for det in row.get("detections") or []:
            x1, y1, x2, y2 = (float(value) for value in det.get("xyxy", [0, 0, 0, 0]))
            # 宽或高非正即零面积（先裁剪到图像边界之后才可能出现）。
            if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
                count += 1
    return count


def _expected_images_for_split(config: Mapping[str, Any], split: str) -> int | None:
    """配置里的 ``split`` 期望图片数（没有建模该 split 时返回 None）。

    参数：
        config: 已解析配置（读 ``data`` 段的 *_split 与 expected_*/smoke_* 计数）。
        split: 要查的 split 名。

    返回：
        val/train 各自的期望张数：正式 val=548、train=6471，冒烟则取
        smoke_val_images=10 / smoke_train_images=20。未知 split 返回 None。

    说明：
        ``scope=smoke`` 的 run 本来就只验证冒烟子集，所以它的期望是冒烟计数而不是
        正式的 548——否则一次正确的冒烟 run 会被误判成“不完整”。
    """
    data = dict(config.get("data") or {})
    # 先判断这次是不是冒烟协议：它决定用 expected_* 还是 smoke_* 作为期望值。
    smoke = str(config.get("scope", "formal")) == "smoke"
    if str(split) == str(data.get("val_split", "val")):
        return int(data["smoke_val_images"] if smoke else data["expected_val_images"])
    if str(split) == str(data.get("train_split", "train")):
        return int(data["smoke_train_images"] if smoke else data["expected_train_images"])
    return None


def _precision_mode(details: Mapping[str, Any]) -> str:
    """原生验证实际用的精度模式：``None``/32 → FP32，16 → FP16，8 → INT8。

    参数：
        details: 适配器附带的协议细节（读其中的 ``quantize``）。

    返回：
        ``"FP32"`` / ``"FP16"`` / ``"INT8"`` 之一（写进 metrics.json 的
        ``precision_mode``）。
    """
    quantize = details.get("quantize") if isinstance(details, Mapping) else None
    if quantize == 16:
        return "FP16"
    if quantize == 8:
        return "INT8"
    return "FP32"


def _validate_rows(predictions: Sequence[Mapping[str, Any]],
                   ground_truth: Sequence[Mapping[str, Any]]) -> None:
    """体检预测/真值行，不合格就抛错（绝不静默修补）。

    检查项：
        * 必备字段（预测：image_id/source/width/height/detections；真值：…/objects）；
        * 图像尺寸为正；
        * ``num_detections`` / ``num_objects`` 与实际列表长度一致；
        * 坐标与置信度都是有限值（没有 NaN/inf）。

    异常：
        任一检查失败 → :class:`~uavdet.types.EvaluationError`。
    """
    for row in predictions:
        for key in ("image_id", "source", "width", "height", "detections"):
            if key not in row:
                raise EvaluationError(f"prediction row is missing '{key}': {sorted(row)}")
        # 尺寸非正说明导出时就错了（坐标归一化/缩放也会跟着不可信）。
        width, height = int(row["width"]), int(row["height"])
        if width <= 0 or height <= 0:
            raise EvaluationError(f"prediction row {row['image_id']} has an invalid image size")
        # 计数与实际条数不一致 = 文件被改坏了，不能猜哪个才对。
        if int(row.get("num_detections", len(row["detections"]))) != len(row["detections"]):
            raise EvaluationError(
                f"prediction row {row['image_id']} has an inconsistent num_detections"
            )
        # 坐标与置信度必须有限：NaN 会污染 IoU、排序与 JSON 序列化。
        for det in row["detections"]:
            _require_finite(
                [float(v) for v in det["xyxy"]] + [float(det["confidence"])],
                f"prediction {row['image_id']}",
            )
    for row in ground_truth:
        for key in ("image_id", "source", "width", "height", "objects"):
            if key not in row:
                raise EvaluationError(f"ground-truth row is missing '{key}': {sorted(row)}")
        # 真值同样检查计数一致性（下游 TP/FN 的分母就是它）。
        if int(row.get("num_objects", len(row["objects"]))) != len(row["objects"]):
            raise EvaluationError(
                f"ground-truth row {row['image_id']} has an inconsistent num_objects"
            )
        for obj in row["objects"]:
            _require_finite([float(v) for v in obj["xyxy"]], f"ground truth {row['image_id']}")


def _write_per_class_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """写 ``per_class.csv``：每类一行，算不出来的指标写 ``N/A``（绝不写 0）。

    参数：
        path: 目标 CSV。
        rows: ``extract_per_class`` 产出的每类记录。

    返回：
        写入后的路径。

    说明：
        表头固定 class_id,class_name,num_gt,precision,recall,ap50,ap50_95；指标保留
        6 位小数，仍是 0-1 的分数（不乘 100，乘 100 只在显示层做）。
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    # 列顺序是冻结契约（绘图/报告按它读），不要改。
    writer.writerow(["class_id", "class_name", "num_gt", "precision", "recall", "ap50", "ap50_95"])
    for row in rows:
        values: list[Any] = [int(row["class_id"]), str(row["class_name"])]
        num_gt = row.get("num_gt")
        # num_gt 未知时写 N/A，不写 0。
        values.append("N/A" if num_gt is None else int(num_gt))
        # 四个指标：None（不可算）→ N/A；有值 → 固定 6 位小数。
        for key in ("precision", "recall", "ap50", "ap50_95"):
            value = row.get(key)
            values.append("N/A" if value is None else f"{float(value):.6f}")
        writer.writerow(values)
    return write_text_atomic(path, buffer.getvalue())
