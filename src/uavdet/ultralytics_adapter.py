"""本项目的配置/数据结构 → 已安装 Ultralytics 检测验证器的适配层（版本容忍）。

本模块干什么
------------
把本项目的配置字典（``config``）、权重路径和 ``data.yaml`` 真的喂给已安装的
Ultralytics 原生 ``DetectionValidator``，再把原生对象上的字段翻译成本项目冻结
的数据契约（metrics.json / per_class.csv / curves.npz / confusion_matrix.npz
的字段形状）。全程只做「读原生字段 + 换算坐标」，不重算指标、不补零。

为什么需要这一层
----------------
评估必须是可复现的证据：mAP、原图坐标下的逐图预测、真值、原生曲线和原生混淆
矩阵必须来自**同一次**验证器遍历。另起一个配置不同的 ``predict`` 循环再把结果
当成指标证据，正是本项目明令禁止的失败模式。

关键封装点（对外的几件事）
--------------------------
1. 参数映射：:func:`validation_arguments` 把 ``config["eval"]`` 的
   imgsz/conf/iou/max_det/batch、设备、输出目录显式展开成
   ``model.val(**kwargs)`` 的实参，并强制 ``project``/``name`` 落在本次 run 的
   evaluation 目录内。
2. 同一次遍历取证：:func:`make_recording_validator` 利用公开钩子
   ``model.val(validator=<子类>)`` 换掉验证器类，在子类的 ``update_metrics`` 里
   调用 :func:`capture_batch`，把后 NMS 预测和同批真值一起记下来。
3. 坐标还原：:func:`to_original_boxes` 是 letterbox 变换的逆运算，把补边后的
   imgsz 像素换算回原图像素。
4. 字段翻译：:func:`extract_metrics` / :func:`extract_per_class` /
   :func:`extract_curves` / :func:`extract_confusion` 只读原生字段；字段缺失时
   写 ``None`` 加一条警告（或抛 :class:`AdapterError`），绝不填 0。

已安装版本（8.4.215，读自 ``.venv/lib/python3.11/site-packages/ultralytics``）
--------------------------------------------------------------------------------
* ``models/yolo/detect/val.py`` — ``DetectionValidator.__init__``、
  ``_prepare_batch``（``cls``、letterbox 像素下的 ``bboxes``、``ori_shape``、
  ``imgsz``、``ratio_pad``、``im_file``）、``update_metrics``、``scale_preds``、
  ``init_metrics``（``self.names``、``self.args``）、``self.speed``。
* ``engine/model.py`` — ``Model.val(validator=None, **kwargs)``：kwargs 会被合并
  进 cfg 命名空间，所以 ``data``/``split``/``imgsz``/``conf``/``iou``/
  ``max_det``/``batch``/``device``/``project``/``name``/``exist_ok``/``plots``
  都是真参数。
* ``utils/metrics.py`` — ``DetMetrics``（``box``、``names``、``speed``、
  ``nt_per_class``、``confusion_matrix``）、``Metric``（``p``、``r``、``f1``、
  ``all_ap``、``ap50``、``ap``、``ap_class_index``、``px``、``prec_values``、
  ``p_curve``、``r_curve``、``f1_curve``）、``ConfusionMatrix.matrix``。

两条硬规则
----------
1. ``ap_class_index`` 把指标行映射到**类别 id**。``Metric.p`` / ``r`` /
   ``all_ap`` / 曲线数组只对「有真值」的类别出行；若按类别 id 直接索引，所有
   数字都会悄悄错位到别的类别上。:func:`extract_per_class` 与
   :func:`extract_curves` 一律走这张映射；安装的对象没有映射时，才按「数组即
   类别 id 索引」处理（旧版形状正是如此）。
2. 不造数。已安装版本没有暴露的字段，一律是 ``None`` 加一条警告，或抛带版本号
   的 :class:`~uavdet.types.AdapterError` —— 永远不是 0、空数组或猜出来的曲线。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .devices import resolve_device
from .types import (
    CLASS_NAMES,
    NUM_CLASSES,
    AdapterError,
    UAVDetError,
    WeightError,
)

__all__ = [
    "NATIVE_VAL_DIRNAME",
    "ValidationOutcome",
    "validation_arguments",
    "capture_batch",
    "make_recording_validator",
    "run_native_validation",
    "extract_metrics",
    "extract_per_class",
    "extract_curves",
    "extract_confusion",
]

#: 原生混淆矩阵使用的匹配 IoU。``DetectionValidator.update_metrics`` 调用的是
#: ``confusion_matrix.process_batch(predn, pbatch, conf=self.args.conf)``，
#: 没有传 iou，于是沿用 ``iou_thres`` 的 0.5 默认值——即这张矩阵不是用
#: ``args.iou``（那是 NMS 的 IoU）建的。这里只记录事实，不做猜测。
NATIVE_CONFUSION_IOU = 0.5

#: 原生验证子目录名（``<run>/evaluation/ultralytics/``）：验证器自己画的图、
#: ``predictions.json`` 和标签缓存只能落在 run 目录内，绝不外泄。
NATIVE_VAL_DIRNAME = "ultralytics"

#: 写进 metrics.json 的 PR 定义文案（集中一处，保证日志、JSON、报告口径一致）。
#: 注意：下面这个英文串是落盘内容、属于数据契约，只翻译说明、不改串本身。
PR_DEFINITION = (
    "native Ultralytics detection validator: per-class precision/recall are the "
    "values at the confidence that maximises the class mean F1 on the native P/R "
    "curve (then averaged over classes that have ground truth); mAP50/mAP50-95 "
    "integrate the native per-class PR curves at IoU 0.50:0.95. This is NOT a "
    "fixed-confidence micro average - the fixed-threshold TP/FP/FN analysis in "
    "cases.json is a separate, explicitly defined computation."
)


@dataclass
class ValidationOutcome:
    """一次原生验证遍历产出的全部东西。

    字段说明：
        metrics: 原生 ``DetMetrics`` 对象本体（不拷贝、不改写，上层继续读它的
            ``box``/``confusion_matrix`` 等字段）。
        predictions / ground_truth: 已经换回原图像素、可直接写成 JSONL 的行
            （结构见 ``docs/INTERFACE_CONTRACT.md`` §1）。
        image_ids: 真值行的 image id 列表，顺序与 ``ground_truth`` 保持一致。
        speed: 原生 ``speed`` 映射（preprocess/inference/postprocess/loss，毫秒）。
        evaluator_name / evaluator_version: 取证用，记录是谁跑的、哪个版本。
        warnings: 非致命问题（重复 image id、某批导出失败、没有速度记录……）。
        details: 给产物元数据用的额外事实（实际生效的阈值、设备、保存目录等）。
    """

    metrics: Any
    predictions: list[dict[str, Any]] = field(default_factory=list)
    ground_truth: list[dict[str, Any]] = field(default_factory=list)
    image_ids: list[str] = field(default_factory=list)
    speed: dict[str, float] = field(default_factory=dict)
    evaluator_name: str = "ultralytics.DetectionValidator"
    evaluator_version: str = ""
    warnings: list[str] = field(default_factory=list)
    #: 给产物元数据用的额外事实（实际生效的阈值、设备、输出目录……）。
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 小工具：版本探测、数组/浮点规整、类别名与每类数组的读取
# ---------------------------------------------------------------------------
def _version() -> str:
    """读已安装 ultralytics 的版本号；任何异常都吞掉，返回 ``"unknown"``。

    返回：
        版本字符串（拿不到就是 ``"unknown"``）。

    为什么吞异常：这个值只用于拼警告/报错文案（告诉读者是哪个版本缺字段），
    版本号读不到不应该让整个评估失败，所以这里不做兜底以外的事。
    """
    try:
        # 延迟导入：ultralytics 是可选依赖，导入代价大，只在使用时才拉起来
        import ultralytics  # noqa: PLC0415 - optional dependency

        # 老版本/异常安装可能没有 __version__，统一兜成 "unknown"
        return str(getattr(ultralytics, "__version__", "unknown"))
    except Exception:  # noqa: BLE001 - reporting only
        return "unknown"


def _as_numpy(value: Any) -> np.ndarray:
    """把 torch 张量 / list / ndarray 统一成 numpy 数组（尽量不重复拷贝）。

    参数：
        value: 待转换对象；``None`` 视作「零行」。

    返回：
        ``float64`` 的 numpy 数组；``None`` 时是形状 ``(0,)`` 的空数组，
        这样调用方不必额外判空就能 ``reshape(-1)``。

    副作用：无。torch 张量会 ``detach().cpu()``（脱离计算图、搬到内存），
    已经是 ndarray 的则原样返回（不复制）。
    """
    if value is None:
        return np.zeros((0,), dtype=np.float64)
    if isinstance(value, np.ndarray):
        return value
    # 有 detach 方法 ⇒ 是 torch 张量：先脱离计算图再搬到 CPU 才能转 numpy
    to_numpy = getattr(value, "detach", None)
    if to_numpy is not None:  # torch tensor
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _finite_or_none(value: Any) -> float | None:
    """能转成有限 float 就返回 float，否则返回 ``None``（绝不返回 NaN）。

    为什么不用 0 或 NaN 占位：JSON 里 NaN 不是合法数字，而 0 会把「算不出来」
    伪装成「成绩为 0」，两者都会污染证据。
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    # 非有限值（nan/inf）同样视为「没有这个数」
    return number if np.isfinite(number) else None


def _class_names(metrics: Any, default: Sequence[str] = CLASS_NAMES) -> list[str]:
    """按类别 id 顺序返回原生类别名；原生对象没给可用名字时退回固定顺序。

    参数：
        metrics: 原生指标对象或验证器（只要有 ``names``）。
        default: 兜底类别名表，默认是本项目固定的 ``CLASS_NAMES``。

    返回：
        list[str]，第 i 个元素就是类别 i 的名字。
    """
    raw = getattr(metrics, "names", None)
    if isinstance(raw, Mapping) and raw:
        try:
            # 按整型键排序，保证「第 i 个名字 = 类别 i」而不是字典插入顺序
            ordered = sorted((int(key), str(value)) for key, value in raw.items())
        except (TypeError, ValueError):
            ordered = []
        # 只有键恰好是 0..n-1 连续整数时，才敢把它当类别 id → 名字的映射
        if ordered and [index for index, _ in ordered] == list(range(len(ordered))):
            return [name for _, name in ordered]
    elif isinstance(raw, (list, tuple)) and raw:
        return [str(name) for name in raw]
    return list(default)


def _metric_branch(metrics: Any) -> Any:
    """取任务指标分支对象（检测任务即 ``DetMetrics.box``）。

    Ultralytics 的 ``DetMetrics``/``SegmentMetrics`` 等把每类数组挂在
    ``box``/``seg``/``pose``/``obb`` 之一，这里按顺序取第一个存在的分支。

    返回：
        分支对象；一个都没有时返回 ``None``（由调用方决定报错还是降级）。
    """
    for attribute in ("box", "seg", "pose", "obb"):
        branch = getattr(metrics, attribute, None)
        if branch is not None:
            return branch
    return None


def _array(branch: Any, name: str) -> np.ndarray | None:
    """读原生 numpy 数组属性；字段不存在/不可转/为空时返回 ``None``。

    用 ``None`` 而不是空数组表示「没有」，让调用方能区分「版本不暴露该字段」
    和「字段在但没有数据」，也避免空数组被当成 0 参与统计。

    ``callable(value)`` 的排除：某些版本把同名字段实现成方法而不是数组，
    直接 ``np.asarray`` 会得到函数对象，这里提前挡掉。
    """
    if branch is None:
        return None
    value = getattr(branch, name, None)
    if value is None or callable(value):
        return None
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return array if array.size else None


def _class_positions(branch: Any, count: int) -> dict[int, int] | None:
    """建立「类别 id → 原生每类数组的行号」映射。

    背景：原生 ``Metric.p`` / ``r`` / ``all_ap`` 等数组只对「有真值」的类别出行，
    第 i 行到底属于哪个类别，要看 ``ap_class_index``。

    参数：
        branch: 任务指标分支（如 ``metrics.box``）。
        count: 固定类别数。

    返回：
        ``{class_id: 行号}``：需要重映射时；
        ``None``：表示「数组已按类别 id 索引」——已安装版本在每个类别都有真值
        时就是这种形状，旧版/伪造的指标对象也是这种形状。
    """
    raw = getattr(branch, "ap_class_index", None) if branch is not None else None
    if raw is None:
        return None
    try:
        positions = [int(value) for value in raw]
    except (TypeError, ValueError):
        return None
    if not positions:
        return None
    # ap_class_index 恰好是 0..count-1 ⇒ 行号与类别 id 一一对应，不需要重映射
    if positions == list(range(count)):
        return None
    return {class_id: position for position, class_id in enumerate(positions)}


def _gt_counts(metrics: Any, count: int) -> list[int | None] | None:
    """从原生指标对象读每类真值实例数（``nt_per_class``）。

    这些计数用来区分「该类别没有真值 ⇒ 指标不可计算（N/A）」和「指标确实是 0」。

    返回：
        长度 ``count`` 的列表；字段缺失、转不了或长度不够时返回 ``None``。
    """
    raw = getattr(metrics, "nt_per_class", None)
    if raw is None:
        return None
    try:
        # reshape(-1) 摊平，兼容 (n, 1) 之类的二维形状
        values = [int(value) for value in np.asarray(raw).reshape(-1)]
    except (TypeError, ValueError):
        return None
    if len(values) < count:
        return None
    return values[:count]


# ---------------------------------------------------------------------------
# 原图像素换算（letterbox 变换的逆运算）
# ---------------------------------------------------------------------------
def to_original_boxes(
    boxes: Any,
    imgsz: Sequence[int],
    ori_shape: Sequence[int],
    ratio_pad: Any = None,
) -> np.ndarray:
    """把 letterbox 空间（补边后的 imgsz 像素）的 ``xyxy`` 框还原成原图像素。

    与 ``ultralytics.utils.ops.scale_boxes`` 完全同构：同样的
    ``ratio_pad = ((gain_y, gain_x), (pad_x, pad_y))`` 约定，先减 padding、
    再除增益、最后裁剪到图内。:func:`uavdet.data.label_row_to_xyxy` 是同一变换
    的正方向，所以真值框和预测框在这里换算后坐标口径一致。

    参数：
        boxes: 形如 ``(N, 4)`` 的 xyxy 框（tensor/list/ndarray 都行）。
        imgsz: ``(height, width)``，喂给网络的输入尺寸。
        ori_shape: ``(height, width)``，原图尺寸。
        ratio_pad: 原生 ``_prepare_batch`` 给出的增益与补边；为 ``None`` 时
            按 letterbox 规则自行复算（数值对齐原生实现，含 ``-0.1`` 舍入补偿）。

    返回：
        ``(N, 4)`` 的 float64 数组；输入为空时返回形状 ``(0, 4)`` 的空数组。

    异常：
        :class:`AdapterError`：增益不是正数（无法逆变换，说明上游尺寸信息坏了）。

    副作用：无。结果强制拷贝，不改动传入的数组。
    """
    array = _as_numpy(boxes).astype(np.float64, copy=True).reshape(-1, 4)
    if array.size == 0:
        return array.reshape(0, 4)
    height, width = float(ori_shape[0]), float(ori_shape[1])
    if ratio_pad is None:
        # 自行复算 letterbox：按短边等比缩放 + 居中补边，round 与 -0.1 都照抄原生
        gain = min(float(imgsz[0]) / height, float(imgsz[1]) / width)
        new_height = max(round(height * gain), 1)
        new_width = max(round(width * gain), 1)
        gain_y, gain_x = new_height / height, new_width / width
        pad_x = round((float(imgsz[1]) - new_width) / 2 - 0.1)
        pad_y = round((float(imgsz[0]) - new_height) / 2 - 0.1)
    else:
        # 原生给的 ((gain_y, gain_x), (pad_x, pad_y))，直接用（比自算更可靠）
        gain_y, gain_x = (float(value) for value in ratio_pad[0])
        pad_x, pad_y = (float(value) for value in ratio_pad[1])
    if gain_x <= 0 or gain_y <= 0:
        raise AdapterError(
            f"the validator reported a non-positive letterbox gain "
            f"({gain_x!r}, {gain_y!r}); boxes cannot be mapped back to original pixels"
        )
    # 逆变换：先减补边再除增益；x 用 gain_x/pad_x，y 用 gain_y/pad_y（两者并不相等）
    array[:, [0, 2]] = (array[:, [0, 2]] - pad_x) / gain_x
    array[:, [1, 3]] = (array[:, [1, 3]] - pad_y) / gain_y
    # 裁剪到原图边界：落在补边区域里的框会被推到图外，契约只接受图内坐标
    array[:, [0, 2]] = np.clip(array[:, [0, 2]], 0.0, width)
    array[:, [1, 3]] = np.clip(array[:, [1, 3]], 0.0, height)
    return array


# ---------------------------------------------------------------------------
# 会「顺手记录」的验证器（预测 + 真值同批导出）
# ---------------------------------------------------------------------------
def _source_rel(image_path: str, view_root: Path | None) -> str:
    """算图片相对数据集视图根目录的 posix 路径，让产物能可移植地指认来源。

    参数：
        image_path: 原生验证器给的图片绝对/相对路径。
        view_root: 数据集视图根目录（``data.yaml`` 所在目录）；``None`` 表示未知。

    返回：
        相对 posix 路径；算不出相对关系时退回文件名（宁可只有文件名，也不要
        把宿主机绝对路径写进产物）。
    """
    path = Path(image_path)
    if view_root is not None:
        try:
            # 两侧都 resolve()，避免软链或相对路径让 relative_to 误判
            return path.resolve().relative_to(view_root.resolve()).as_posix()
        except (ValueError, OSError):
            pass
    return path.name


def capture_batch(validator: Any, capture: dict[str, Any], preds: Any, batch: Any) -> None:
    """记录一个验证批次（预测**和**真值）。

    由子类的 ``update_metrics`` 在调用原生更新之前调用，所以记下的行与产出指标
    的正是同一次遍历。只用验证器自己的 API（``_prepare_batch``、``names``、
    ``args``）加纯 numpy，因此可以用桩验证器单独测试。

    参数：
        validator: 原生（或桩）``DetectionValidator`` 实例。
        capture: 累积容器，键有 predictions/ground_truth/warnings/seen_ids/
            view_root（以及 :func:`make_recording_validator` 放的 ``validators``）。
        preds: 本批预测列表（NMS 之后，每项含 ``bboxes``/``conf``/``cls``）。
        batch: 本批 DataLoader 批（原生 ``_prepare_batch`` 需要它）。

    副作用：
        就地追加到 ``capture["predictions"]`` / ``capture["ground_truth"]``；
        重复 image id 记警告（id 会歧义），不抛异常（指标才是主产物，见子类的
        兜底逻辑）。逐图耗时故意留空对象：原生验证器不提供，绝不编时间。
    """
    names = _class_names(validator)  # 类别 id → 可读名字
    view_root = capture.get("view_root")  # 数据集视图根，用来算相对路径
    recorded_ids: set[str] = capture.setdefault("seen_ids", set())  # 本 pass 已出现的 id
    for sample_index, prediction in enumerate(preds):
        # 文档化的私有钩子：同一张图的原生预处理结果（框仍在 letterbox 像素下）
        prepared = validator._prepare_batch(sample_index, batch)  # noqa: SLF001 - documented hook
        ori_shape = tuple(int(value) for value in prepared["ori_shape"])  # 原图 (h, w)
        height, width = ori_shape[0], ori_shape[1]
        imgsz = tuple(int(value) for value in prepared["imgsz"])  # 网络输入尺寸 (h, w)
        ratio_pad = prepared.get("ratio_pad")  # 增益与补边，用于逆变换
        im_file = str(prepared["im_file"])  # 图片路径
        image_id = Path(im_file).stem  # 契约里的 image id 取文件名主干
        if image_id in recorded_ids:
            capture["warnings"].append(
                f"duplicate image id {image_id!r} in the validation pass; ids would be ambiguous"
            )
        recorded_ids.add(image_id)
        rel = _source_rel(im_file, view_root)

        # 真值框从 letterbox 像素逆变换回原图像素（与预测框同一套变换）
        gt_boxes = to_original_boxes(prepared["bboxes"], imgsz, ori_shape, ratio_pad)
        gt_classes = _as_numpy(prepared["cls"]).reshape(-1)  # 真值类别 id，摊平成一维
        # 逐框组装契约要求的对象行；类别 id 越界时用 class_<id> 占位而不是崩
        objects = [
            {
                "class_id": int(class_id),
                "class_name": names[int(class_id)] if 0 <= int(class_id) < len(names) else f"class_{int(class_id)}",
                "xyxy": [float(value) for value in box],
            }
            for box, class_id in zip(gt_boxes, gt_classes)
        ]

        # 预测框同样逆变换回原图像素，保证与真值同口径、可直接比对/落盘
        pred_boxes = to_original_boxes(prediction.get("bboxes"), imgsz, ori_shape, ratio_pad)
        pred_conf = _as_numpy(prediction.get("conf")).reshape(-1)  # 置信度，一维
        pred_cls = _as_numpy(prediction.get("cls")).reshape(-1)  # 预测类别 id，一维
        # 逐检测组装契约行（class/confidence/xyxy 三元组信息齐全才可复算）
        detections = [
            {
                "class_id": int(class_id),
                "class_name": names[int(class_id)] if 0 <= int(class_id) < len(names) else f"class_{int(class_id)}",
                "confidence": float(confidence),
                "xyxy": [float(value) for value in box],
            }
            for box, confidence, class_id in zip(pred_boxes, pred_conf, pred_cls)
        ]

        # 逐图一行：宽高取原图尺寸，detections 已是原图像素框（timing 见下方说明）
        capture["predictions"].append(
            {
                "image_id": image_id,
                "source": im_file,
                "source_rel": rel,
                "width": width,
                "height": height,
                "num_detections": len(detections),
                "detections": detections,
                # 原生验证器只给整批平均耗时，没有逐图计时；这里留空对象，
                # 绝不编造逐图时间（汇总速度写在 metrics.json 的 speed_ms 里）。
                "timing": {},
            }
        )
        # 逐图一行真值：num_objects 与 objects 行数一致，供 cases.json 复算 TP/FP/FN
        capture["ground_truth"].append(
            {
                "image_id": image_id,
                "source": im_file,
                "source_rel": rel,
                "width": width,
                "height": height,
                "num_objects": len(objects),
                "objects": objects,
            }
        )


def make_recording_validator(capture: dict[str, Any]) -> type:
    """构造一个把结果记录进 ``capture`` 的 ``DetectionValidator`` 子类。

    为什么走子类：``model.val(validator=<类>)`` 是已安装 Ultralytics 暴露的公开
    钩子，``YOLO.val`` 会用 ``validator(args=args, ...)`` 实例化它再调用，于是
    子类能在 ``update_metrics`` 里同时看到「后 NMS 预测」和「同批真值」——这是
    拿到同一次遍历证据的唯一入口，不用另跑一次配置不同的 predict。

    参数：
        capture: :func:`run_native_validation` 建的累积字典（会被就地修改）。

    返回：
        一个新的类（每次调用都重新创建，互不共享状态），名字已改成
        ``UAVDetRecordingDetectionValidator``，便于在日志里辨认。

    异常：
        :class:`AdapterError`：连 ``DetectionValidator`` 都导入不了时（缺依赖或
        版本差异）；消息里带异常类型名和版本号，便于定位。
    """
    try:
        # 延迟导入：只有真要记录时才需要这个可选依赖
        from ultralytics.models.yolo.detect import DetectionValidator  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001 - version/dependency problem
        raise AdapterError(
            f"cannot import ultralytics.models.yolo.detect.DetectionValidator "
            f"(ultralytics {_version()}): {type(exc).__name__}: {exc}"
        ) from exc

    class _RecordingDetectionValidator(DetectionValidator):
        """在原生验证流程里顺手导出同一批次的预测与真值。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """原样转发参数给父类，只额外挂上 capture 并登记自身。

            ``*args/**kwargs`` 是 ``DetectionValidator(args=..., ...)`` 的实参，
            不做任何改动地传给父类，保证原生行为完全一致。
            """
            super().__init__(*args, **kwargs)  # 原生初始化（建混淆矩阵、类别名等）
            self._uavdet_capture = capture  # 把 capture 挂在实例上，update_metrics 里直接用
            # 记下实例：调用方据此判断「钩子真的生效了」，也用于读实际生效的 args
            capture.setdefault("validators", []).append(self)

        def update_metrics(self, preds: Any, batch: Any) -> None:
            """先记录本批的预测/真值，再交给原生实现更新指标。

            返回原生父类的返回值（``None``），不改变任何指标计算。
            """
            try:
                # 导出放在原生更新之前：此时 preds/batch 还是本批的原始内容
                capture_batch(self, self._uavdet_capture, preds, batch)
            except Exception as exc:  # noqa: BLE001 - metrics stay the primary product
                # 附带导出失败不能中断验证：指标才是主产物，只记一条警告
                capture["warnings"].append(
                    f"per-image export failed for one batch: {type(exc).__name__}: {exc}"
                )
            # 原生更新照常执行：mAP、曲线、混淆矩阵都不受影响
            return super().update_metrics(preds, batch)

    # 改类名/qualname：日志和 traceback 里一眼能看出这是本项目的记录型验证器
    _RecordingDetectionValidator.__name__ = "UAVDetRecordingDetectionValidator"
    _RecordingDetectionValidator.__qualname__ = "UAVDetRecordingDetectionValidator"
    return _RecordingDetectionValidator


# ---------------------------------------------------------------------------
# 验证调用：参数展开 + 跑一次原生验证
# ---------------------------------------------------------------------------
def validation_arguments(
    config: Mapping[str, Any],
    weights: Path,
    data_yaml: Path,
    split: str,
    device: str,
    *,
    record: bool = False,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """把验证参数逐项写全并返回（B02）。

    参数：
        config: 项目配置字典；读 ``config["eval"]`` 的 imgsz/conf/iou/max_det/
            batch/plots，以及 ``config["project"]["workspace_root"]`` 作兜底根目录。
        weights: 权重路径（只在没给 ``save_dir`` 时用来拼输出目录名）。
        data_yaml: 数据集描述文件路径，作为原生 ``data`` 参数。
        split: ``train``/``val``/``test``。
        device: 已解析过的设备串（本模块传 ``DeviceChoice.effective``）。
        record: 是否要逐图取证；为真时强制打开 ``plots``。
        save_dir: 调用方指定的产物目录（run 的 evaluation 目录）。

    返回：
        可直接展开成 ``model.val(**kwargs)`` 的参数字典。

    未列出的项（workers、seed、AMP 相关开关等）一律不覆盖，沿用原生默认值：
    本评估只固定与「可复现证据」有关的项，其余交给 Ultralytics 自己的默认口径。

    为什么强制 ``plots``：
        已安装版本的验证器只在 ``if self.args.plots:`` 分支里填
        ``self.confusion_matrix``（见 ``DetectionValidator.update_metrics``），
        ``plots=False`` 时原生矩阵是个零数组，导出它等于给 F08 伪造输入。

    为什么这么定输出目录：
        ``save_dir`` 是原生验证器允许写入的目录。run 内评估时
        :func:`uavdet.evaluation.evaluate_model` 传 ``<run>/evaluation``，于是所有
        原生产物都落在 ``<run>/evaluation/ultralytics/``；历史 bug 正是 ``val()``
        的输出路径没生效、结果跑进了无关的 ``runs/`` 树里。
    """
    evaluation = dict(config["eval"])  # 拷一份 eval 配置，避免读到别的引用
    if save_dir is not None:
        # run 内评估：project=<run>/evaluation，name=ultralytics（子目录）
        project = Path(save_dir)
        name = NATIVE_VAL_DIRNAME
    else:
        # 兜底路径：只在没有 run 上下文时使用，输出仍限制在工作区的 val_runs 下
        project = Path(str(config["project"]["workspace_root"])) / "val_runs"
        name = f"{split}_{Path(weights).stem}"
    plots = bool(evaluation["plots"])
    return {
        # 数据与切分：原生验证器自己读 data.yaml 取图片与标签
        "data": str(data_yaml),
        "split": str(split),
        "imgsz": int(evaluation["imgsz"]),  # 验证分辨率
        "conf": float(evaluation["conf"]),  # mAP 评估用的低置信度阈值（不是 GUI 阈值）
        "iou": float(evaluation["iou"]),  # NMS 的 IoU（与混淆矩阵的 0.5 无关）
        "max_det": int(evaluation["max_det"]),  # 每图最多保留多少个检测
        "batch": int(evaluation["batch"]),  # 验证批大小（configs/project.yaml 里默认 1）
        "device": str(device),  # 已解析到本机可用的设备
        # 绝不把原生验证产物写进当前工作目录或 "runs/" 树：run 目录自己保管全部产物
        "project": str(project),
        "name": name,
        "exist_ok": True,  # 同名目录直接复用，重跑时不报错
        "plots": plots or bool(record),  # record 时强制 True：否则原生混淆矩阵不会被填充
        "verbose": False,  # 关掉逐类打印，日志统一由本项目的 evaluation.log 负责
    }


def run_native_validation(
    config: Mapping[str, Any],
    weights: Path,
    data_yaml: Path,
    split: str = "val",
    *,
    record: bool = True,
    yolo_factory: Callable[[Path], Any] | None = None,
    save_dir: str | Path | None = None,
) -> ValidationOutcome:
    """跑一次原生验证，并从同一次遍历里导出逐图预测与真值。

    参数：
        config: 项目配置；读 ``config["eval"]`` 的 device 等键。
        weights: 权重文件路径，必须存在。
        data_yaml: 数据集描述文件，必须存在。
        split: 验证哪个切分，默认 ``val``。
        record: 是否要逐图取证（为真时挂上记录型验证器）。
        yolo_factory: 构造模型的工厂（默认用
            :func:`uavdet.training.default_yolo_factory`；测试里注入假模型）。
        save_dir: 原生验证器写自己产物的目录。:mod:`uavdet.evaluation` 总是传
            run 的 ``evaluation`` 目录，保证不在 ``outputs/<run>/`` 之外造文件。

    返回：
        :class:`ValidationOutcome`：原生 metrics 对象、逐图预测/真值、速度、
        版本号、警告，以及实际生效的参数明细。

    异常：
        :class:`~uavdet.types.WeightError`：权重文件不存在。
        :class:`~uavdet.types.UAVDetError`：``data.yaml`` 不存在。
        :class:`~uavdet.types.AdapterError`：安装的版本给不出 ``record=True``
            承诺的逐图证据（钩子未生效 / 一张图都没跑到 / 预测与真值 id 不一致）。

    副作用：会真正执行一次模型验证；原生验证器可能在 ``save_dir`` 下写图、
    标签缓存和 ``predictions.json``。
    """
    weights = Path(weights)
    if not weights.is_file():
        # 先验路径再导入 ultralytics：缺权重时应当立刻报错，不必加载模型
        raise WeightError(f"weights not found: {weights}")
    data_yaml = Path(data_yaml)
    if not data_yaml.is_file():
        raise UAVDetError(f"data.yaml not found: {data_yaml}")

    version = _version()  # 只用于警告措辞，不当逻辑判断
    warnings: list[str] = []
    # 把配置里的设备串解析成本机真能跑的设备（不可用时降级到 CPU 并带警告）
    choice = resolve_device(dict(config["eval"]).get("device", "cpu"))
    warnings.extend(choice.warnings)

    if yolo_factory is None:
        # 延迟导入默认工厂：本模块 import 时不拉起 ultralytics/torch
        from .training import default_yolo_factory as yolo_factory  # noqa: PLC0415 - single source

    # 一次 pass 的累积容器：validators 记实例，seen_ids 防重名，view_root 算相对路径
    capture: dict[str, Any] = {
        "predictions": [],
        "ground_truth": [],
        "warnings": [],
        "validators": [],
        "seen_ids": set(),
        "view_root": data_yaml.parent,
    }
    # 参数一次性展开（含 plots 与输出目录策略）
    arguments = validation_arguments(
        config, weights, data_yaml, split, choice.effective,
        record=record, save_dir=save_dir,
    )
    if record and not bool(dict(config["eval"])["plots"]):
        # 走到这里说明 record 把 plots 从 False 顶成了 True，必须让用户知道原因
        warnings.append(
            "eval.plots was false, but the installed validator only builds its confusion "
            "matrix when plots is on; native plotting was enabled for this pass so F08 has "
            "real counts instead of zeros"
        )
    model = yolo_factory(weights)  # 加载权重（真正的模型构造在这一步）

    metrics: Any = None
    if record:
        # 记录型验证器：唯一能拿到「同一次 pass 的预测 + 真值」的入口
        validator_class = make_recording_validator(capture)
        try:
            # 走公开钩子 validator=...；老版本不认这个 kwarg 时会抛 TypeError
            metrics = model.val(validator=validator_class, **arguments)
        except TypeError as exc:
            # 只有明确抱怨 "validator" 的 TypeError 才是「钩子不支持」，别的照抛
            if "validator" not in str(exc):
                raise
            warnings.append(
                f"ultralytics {version} rejected the 'validator' hook ({exc}); the per-image "
                f"predictions/GT of this pass cannot be exported"
            )
            # 钩子没生效：清掉可能的半成品，避免导出不完整的证据
            capture["predictions"].clear()
            capture["ground_truth"].clear()
            # 退化成一次普通验证：只拿聚合指标，不承诺逐图证据
            metrics = model.val(**arguments)
        if not capture["validators"]:
            # 钩子被接受了却没实例化验证器 ⇒ 逐图证据根本不存在，这里直接拒绝
            raise AdapterError(
                f"ultralytics {version} did not instantiate the recording DetectionValidator, so "
                f"the per-image predictions and ground truth of this validation pass cannot be "
                f"exported. Refusing to present a second, differently configured predict loop as "
                f"evaluation evidence."
            )
        warnings.extend(capture["warnings"])  # 把逐图导出过程中攒下的问题并进来
        if not capture["ground_truth"]:
            raise AdapterError(
                f"the recording validator of ultralytics {version} saw no image; the evaluation "
                f"would be empty and is not reported as a result"
            )
    else:
        # 只要聚合指标的模式：不挂钩子，因此没有逐图预测/真值可导出
        metrics = model.val(**arguments)
        warnings.append(
            "record=False: only the aggregate metrics were collected; no per-image "
            "predictions/ground truth are available from this pass"
        )

    # 取第一个验证器实例，用来读它记录下的「实际生效参数」与速度
    validator = capture["validators"][0] if capture["validators"] else None
    speed: dict[str, float] = {}
    # 速度优先级：验证器实例上的 speed → 原生 metrics 的 speed；两处都没有就只记警告
    for candidate in (getattr(validator, "speed", None), getattr(metrics, "speed", None)):
        if isinstance(candidate, Mapping) and candidate:
            speed = {str(key): float(value) for key, value in candidate.items()}
            break
    if not speed:
        warnings.append(
            f"ultralytics {version} exposed no per-image speed record for this pass; "
            f"metrics.json carries no speed_ms block"
        )

    predictions = capture["predictions"]
    ground_truth = capture["ground_truth"]
    image_ids = [str(row["image_id"]) for row in ground_truth]
    # 预测与真值必须覆盖同一批图、同一顺序，否则这些导出不能算本次遍历的证据
    if predictions and [str(row["image_id"]) for row in predictions] != image_ids:
        raise AdapterError(
            "the recorded predictions and ground truth cover different image ids; the export "
            "would not be evidence of this pass"
        )

    # 记录真正传给原生验证器的阈值/尺寸/输出位置，供报告与排查时核对
    details: dict[str, Any] = {
        "conf": float(arguments["conf"]),
        "iou_nms": float(arguments["iou"]),
        "imgsz": int(arguments["imgsz"]),
        "max_det": int(arguments["max_det"]),
        "split": str(split),
        "project": arguments["project"],
        "name": arguments["name"],
        # 设备三件套：请求的、实际生效的、以及降级的原因
        "device": {"requested": choice.requested, "effective": choice.effective,
                   "warnings": list(choice.warnings)},
    }
    if validator is not None:
        # 验证器上实际生效的参数对象（原生可能为 None）
        validator_args = getattr(validator, "args", None)
        # 混淆矩阵实际用的 conf（原生读的是验证器的 args.conf）
        details["confusion_conf"] = _finite_or_none(getattr(validator_args, "conf", None))
        # 原生 NMS 的 iou：与混淆矩阵的 0.5 不是同一个东西，分开记
        details["native_iou_nms"] = _finite_or_none(getattr(validator_args, "iou", None))
        details["confusion_iou"] = NATIVE_CONFUSION_IOU
        details["save_dir"] = str(getattr(validator, "save_dir", ""))  # 原生实际写入目录
        details["images_seen"] = int(getattr(validator, "seen", 0) or 0)  # 处理过的图数
        # 验证器会记下实际跑的精度（None 表示 FP32，即没做量化）
        details["quantize"] = getattr(validator_args, "quantize", None)

    # evaluator_name 固定写死：这是原生验证器的口径，换成别的实现就是另一种评估了
    return ValidationOutcome(
        metrics=metrics,
        predictions=predictions,
        ground_truth=ground_truth,
        image_ids=image_ids,
        speed=speed,
        evaluator_name="ultralytics.DetectionValidator",
        evaluator_version=version,
        warnings=warnings,
        details=details,
    )


# ---------------------------------------------------------------------------
# 指标提取：把原生对象字段翻译成冻结契约
# ---------------------------------------------------------------------------
def extract_metrics(
    metrics: Any,
    *,
    num_images: int = 0,
    num_instances: int = 0,
    run_id: str = "",
    scope: str = "",
    split: str = "val",
    weights_sha256: str = "",
    dataset_manifest_sha256: str | None = None,
    image_ids_digest: str = "",
    data_view_root: str | None = None,
    imgsz: int = 640,
    conf: float = 0.001,
    iou_nms: float = 0.70,
    max_det: int = 300,
    precision_mode: str = "FP32",
    cases: Mapping[str, Any] | None = None,
    speed: Mapping[str, float] | None = None,
    warnings: Sequence[str] = (),
    evaluator_name: str = "ultralytics.DetectionValidator",
    evaluator_version: str | None = None,
) -> dict[str, Any]:
    """用原生指标对象拼出 ``metrics.json`` 的载荷。

    参数：
        metrics: 原生 ``DetMetrics``（或结构相同的对象）。
        num_images/num_instances: 本次评估覆盖的图数与真值框总数（上游统计）。
        run_id/scope/split: 实验标识与切分。
        weights_sha256/dataset_manifest_sha256/image_ids_digest/data_view_root:
            取证用的哈希与路径，原样写进 JSON。
        imgsz/conf/iou_nms/max_det/precision_mode: 本次评估实际使用的参数。
        cases: 固定阈值案例分析摘要（不是 mAP，单独成字段）。
        speed: 原生速度映射（毫秒），会整理成 ``speed_ms``。
        warnings: 上游已有的警告，会并进输出。
        evaluator_name/evaluator_version: 评估器身份；版本传 ``None`` 时现取。

    返回：
        可直接写盘的 dict。四个核心指标（map50/map50_95/precision/recall）
        有缺失时写 ``None``（不是 0），``status`` 降为 ``"partial"``，并追加一条
        说明缺了哪些字段的警告。

    副作用：无（只读原生对象）。
    """
    version = evaluator_version if evaluator_version is not None else _version()  # 写明版本
    problems = list(warnings)  # 拷贝一份，后面还要追加本函数发现的问题
    branch = _metric_branch(metrics)  # 检测任务即 DetMetrics.box
    # 原生还提供一份 {指标名: 数值} 的扁平结果，作为属性缺失时的兜底来源
    results_dict = getattr(metrics, "results_dict", None)
    results_dict = results_dict if isinstance(results_dict, Mapping) else {}

    def scalar(attribute: str, fallback_key: str) -> float | None:
        """先读分支对象属性，取不到再退回 ``results_dict`` 里的括号键。

        两条路径都过 :func:`_finite_or_none`，所以 NaN/Inf 会变成 ``None``。
        """
        value = _finite_or_none(getattr(branch, attribute, None) if branch is not None else None)
        if value is None and fallback_key:
            value = _finite_or_none(results_dict.get(fallback_key))
        return value

    # 已安装版本里 box.map50/box.map 就是 mAP50 与 mAP50-95；括号键是 results_dict 的键名
    map50 = scalar("map50", "metrics/mAP50(B)")
    map50_95 = scalar("map", "metrics/mAP50-95(B)")
    # box.mp / box.mr 是原生按「最佳 F1 置信度」给出的每类均值 P/R（见 PR_DEFINITION）
    precision = scalar("mp", "metrics/precision(B)")
    recall = scalar("mr", "metrics/recall(B)")
    missing = [name for name, value in
               (("map50", map50), ("map50_95", map50_95),
                ("precision", precision), ("recall", recall)) if value is None]
    status = "ok"
    if missing:
        # 缺失只把状态降级为 partial，不阻断产物：写 None 比编数字诚实
        status = "partial"
        problems.append(
            f"ultralytics {version} did not expose {', '.join(missing)}; they are null in "
            f"metrics.json instead of an invented number"
        )

    speed_ms: dict[str, float] = {}
    if speed:
        # 只收录原生真的给了的键；缺的键不补 0，免得把「没测」说成「0 毫秒」
        for key in ("preprocess", "inference", "postprocess", "loss"):
            value = _finite_or_none(speed.get(key))
            if value is not None:
                speed_ms[key] = value
        # total 只累加预处理/推理/后处理三段；缺项就少算（不做任何假设）
        total = [speed_ms[key] for key in ("preprocess", "inference", "postprocess")
                 if key in speed_ms]
        if total:
            speed_ms["total"] = float(sum(total))

    # 字段名与顺序由数据契约固定（docs/INTERFACE_CONTRACT.md），不要随手增删
    return {
        "run_id": str(run_id),
        "scope": str(scope),
        "split": str(split),
        "num_images": int(num_images),
        "num_instances": int(num_instances),
        "weights_sha256": str(weights_sha256),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "evaluator_name": str(evaluator_name),
        "evaluator_version": str(version),
        "imgsz": int(imgsz),
        "conf": float(conf),
        "iou_nms": float(iou_nms),
        "max_det": int(max_det),
        "precision_mode": str(precision_mode),
        # 四个核心指标：缺失时是 None（已在上方记入 warnings）
        "map50": map50,
        "map50_95": map50_95,
        "precision": precision,
        "recall": recall,
        # PR 口径文案随产物一起落盘，避免读者把它误解成固定阈值平均
        "pr_definition": PR_DEFINITION,
        "status": status,
        "warnings": problems,
        "image_ids_digest": str(image_ids_digest),
        "data_view_root": data_view_root,
        "cases": dict(cases) if cases else None,
        "speed_ms": speed_ms,
    }


def extract_per_class(
    metrics: Any,
    num_gt: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """按固定类别顺序给出每类的 P/R/AP 行。

    ``None`` 表示「算不出来」（该类没有真值，或已安装版本不暴露该字段），
    永远不会被渲染成 ``0``。

    参数：
        metrics: 原生指标对象。
        num_gt: 可选的每类真值计数（上游已经数好）；不给就用原生
            ``nt_per_class`` 推断。

    返回：
        ``list[dict]``，每项含 class_id/class_name/num_gt/precision/recall/
        ap50/ap50_95，顺序即 :data:`~uavdet.types.CLASS_NAMES` 的顺序。

    异常：
        :class:`AdapterError`：原生对象上一个每类数组都没有时（拒绝凭空造
        per_class.csv）。

    副作用：无。
    """
    names = _class_names(metrics)  # 行以固定类别表为准，不随原生数组长度变化
    count = len(names)
    branch = _metric_branch(metrics)
    # 逐个取每类数组；任何一个取不到都是 None（不是空数组）
    array_p = _array(branch, "p")
    array_r = _array(branch, "r")
    array_ap50 = _array(branch, "ap50")
    array_ap = _array(branch, "ap")
    # 四个数组全都没有 ⇒ 无法产出 per_class.csv；这里抛错而不是写一排 0
    if array_p is None and array_r is None and array_ap is None and array_ap50 is None:
        raise AdapterError(
            f"ultralytics {_version()} exposed no per-class arrays on the metrics object "
            f"(looked for box.p/r/ap50/ap); per_class.csv cannot be produced without "
            f"fabricating it"
        )

    # 行号→类别 id 的映射；None 表示数组本身就按类别 id 索引
    positions = _class_positions(branch, count)
    derived_counts = _gt_counts(metrics, count)
    if num_gt is not None:
        # 优先用上游数好的真值计数（它就是 cases.json 那套统计，口径一致）
        gt_counts: list[int | None] = [int(value) for value in num_gt][:count]
    elif derived_counts is not None:
        gt_counts = list(derived_counts)
    else:
        gt_counts = [None] * count

    rows: list[dict[str, Any]] = []
    for class_id in range(count):
        # 逐类填行：先全部置 None（不可计算），确实有真值时才去取数
        gt = gt_counts[class_id] if class_id < len(gt_counts) else None
        row: dict[str, Any] = {
            "class_id": class_id,
            "class_name": names[class_id],
            "num_gt": gt,
            "precision": None,
            "recall": None,
            "ap50": None,
            "ap50_95": None,
        }
        if positions is None:
            # 无映射：行号即类别 id；未知真值数（None）时不能断定没有真值
            index: int | None = class_id
            has_gt = (gt is None) or int(gt) > 0
        else:
            # 有映射：查表拿行号，查不到就说明该类别在原生数组里根本没有行
            index = positions.get(class_id)
            has_gt = index is not None and ((gt is None) or int(gt) > 0)
        # 有真值且有对应行才取数；否则保持 None（N/A），绝不用别类的行顶上
        if has_gt and index is not None:
            row["precision"] = _finite_or_none(array_p[index]) if array_p is not None and index < array_p.size else None
            row["recall"] = _finite_or_none(array_r[index]) if array_r is not None and index < array_r.size else None
            row["ap50"] = _finite_or_none(array_ap50[index]) if array_ap50 is not None and index < array_ap50.size else None
            row["ap50_95"] = _finite_or_none(array_ap[index]) if array_ap is not None and index < array_ap.size else None
        # 四个字段取同一行；某字段缺失或索引越界时保持 None（N/A），绝不用 0 顶替
        rows.append(row)
    return rows


def _curve_rows(
    values: Any,
    order: Sequence[int],
    count: int,
) -> np.ndarray | None:
    """把原生每类曲线行放到「类别 id = 行号」的位置上，其余填 NaN。

    参数：
        values: 原生曲线数组（1D 视为单类，2D 为 ``(类数, 采样点数)``）。
        order: 第 i 行对应的类别 id。
        count: 固定类别数。

    返回：
        ``(count + 1, 采样点数)`` 的 float64 数组（多出的一行留给上层算均值），
        没有覆盖到的行是 NaN；输入不可用时返回 ``None``。
    """
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)  # 一维数组当「单条曲线」处理
    if array.ndim != 2:
        return None  # 其它形状不猜，直接放弃
    points = array.shape[1]
    # 多留一行（count + 1）给均值行；先整块填 NaN，再由下面按类别回填
    placed = np.full((count + 1, points), np.nan, dtype=np.float64)
    for position, class_id in enumerate(order):
        if position < array.shape[0] and 0 <= class_id < count:
            placed[class_id] = array[position]
    return placed


def _legacy_curves(metrics: Any) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """把旧式 ``metrics.curves`` 列表（每条带 x/y/xlabel/ylabel）按曲线族归组。

    返回：
        ``{族名: (x 轴, 形状 (行数, 点数) 的 y)}``；结构不符合预期时返回
        ``None``——宁可不出曲线，也不拼一张错位的图。
    """
    curves = getattr(metrics, "curves", None)
    if not curves:
        return None
    try:
        items = list(curves)
    except TypeError:
        return None
    if not items:
        return None
    grouped: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for item in items:
        x = getattr(item, "x", None)
        y = getattr(item, "y", None)
        if x is None or y is None:
            return None
        # 靠坐标轴标签归类：recall-precision / conf-precision / conf-recall / conf-F1
        xlabel = str(getattr(item, "xlabel", "") or "")
        ylabel = str(getattr(item, "ylabel", "") or "")
        key = _curve_family(xlabel, ylabel)
        if key is None:
            continue  # 认不出的曲线直接跳过，不硬塞进某一族
        x_array = np.asarray(x, dtype=np.float64).reshape(-1)
        y_array = np.asarray(y, dtype=np.float64).reshape(-1)
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = (x_array, y_array.reshape(1, -1))
        else:
            # 同一族的 x 轴必须完全等长，否则整组作废（无法对齐比较）
            if existing[0].shape != x_array.shape:
                return None
            # 只有带真值的类别才有曲线行，逐行 vstack 拼成 (行数, 点数)
            grouped[key] = (existing[0], np.vstack([existing[1], y_array.reshape(1, -1)]))
    return grouped or None


def extract_curves(
    metrics: Any,
    *,
    version: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    """导出原生 PR / F1 / P / R 曲线；原生对象没暴露时返回 ``None``。

    参数：
        metrics: 原生指标对象。
        version: 评估器版本（写进元数据）；``None`` 时现取。

    返回：
        ``(arrays, meta)``。``arrays`` 含 ``pr_precision``/``f1``/``p_conf``/
        ``r_conf``（形状 ``(类别数 + 1, 采样点数)``，最后一行是有效类别的均值）、
        ``recall``/``conf``（两条横轴）、``valid_classes``（哪些类别有真值）；
        ``meta`` 记录来源字段、行映射规则等。任一族缺失或采样点数不一致时返回
        ``None``——不画半张曲线，也不补零。

    兼容两条来源路径：新版 ``box.px/prec_values/*_curve``，旧版
    ``box.curves_results`` 或 ``metrics.curves``。

    副作用：无。
    """
    names = _class_names(metrics)
    count = len(names)
    branch = _metric_branch(metrics)
    positions = _class_positions(branch, count)
    order: list[int]
    if positions is None:
        # 无映射：原生数组第 i 行就是类别 i（每个类别都有真值时的形状）
        order = list(range(count))
    else:
        # 有映射：按「行号」排序还原出每行对应的类别 id
        order = [class_id for class_id, _ in sorted(positions.items(), key=lambda item: item[1])]

    arrays: dict[str, np.ndarray] = {}
    recall_axis: np.ndarray | None = None  # PR 曲线横轴（recall）
    conf_axis: np.ndarray | None = None  # F1/P/R 曲线横轴（confidence 扫描）
    source_field = ""  # 记录数据实际来自哪个字段，写进元数据

    px = _array(branch, "px")
    prec_values = _array(branch, "prec_values")
    f1_curve = _array(branch, "f1_curve")
    p_curve = _array(branch, "p_curve")
    r_curve = _array(branch, "r_curve")
    if px is not None and prec_values is not None:
        # 新版路径：所有曲线共用同一组采样点，px 既是 PR 的 recall 轴也是 conf 轴
        source_field = "metrics.box.px / prec_values / f1_curve / p_curve / r_curve"
        recall_axis = np.asarray(px, dtype=np.float64).reshape(-1)
        conf_axis = recall_axis
        for key, values in (("pr_precision", prec_values), ("f1", f1_curve),
                            ("p_conf", p_curve), ("r_conf", r_curve)):
            placed = _curve_rows(values, order, count)
            if placed is None:
                continue
            arrays[key] = placed
    else:
        # 旧版路径一：curves_results = [[x, y, xlabel, ylabel], ...]
        results = getattr(branch, "curves_results", None) if branch is not None else None
        labelled = _curves_from_results(results)
        if labelled is None:
            # 旧版路径二：metrics.curves 里的 per-class Curve 对象
            labelled = _legacy_curves(metrics)
            if labelled is not None:
                source_field = "metrics.curves (per-class Curve objects)"
        else:
            source_field = "metrics.box.curves_results"
        if labelled is None:
            # 三条路径都不通 ⇒ 该版本不暴露曲线，返回 None 而不是造数组
            return None
        # 按族名落到对应的数组键上；conf 轴只认第一次成功取到的 x
        for label, (x_array, y_array) in labelled.items():
            if label == "pr":
                recall_axis = x_array
                arrays["pr_precision"] = _curve_rows(y_array, order, count)
            elif label == "p_conf":
                conf_axis = x_array
                arrays["p_conf"] = _curve_rows(y_array, order, count)
            elif label == "r_conf":
                conf_axis = conf_axis if conf_axis is not None else x_array
                arrays["r_conf"] = _curve_rows(y_array, order, count)
            elif label == "f1":
                conf_axis = conf_axis if conf_axis is not None else x_array
                arrays["f1"] = _curve_rows(y_array, order, count)

    required = ("pr_precision", "f1", "p_conf", "r_conf")
    # 四族曲线缺一不可：缺了就整体放弃，避免下游画出错位/半张曲线
    if any(key not in arrays or arrays[key] is None for key in required):
        return None
    if recall_axis is None or conf_axis is None:
        return None
    # 所有族的采样点数必须一致，否则横轴对不上、无法比较
    point_counts = {arrays[key].shape[1] for key in required}
    if (len(point_counts) != 1
            or int(recall_axis.size) not in point_counts
            or int(conf_axis.size) not in point_counts):
        return None
    point_count = point_counts.pop()

    gt_counts = _gt_counts(metrics, count)
    valid = np.zeros(count, dtype=bool)
    for class_id in range(count):
        # 判定「该类的曲线是否可画」：有映射时看它在不在映射里，再看真值数是否 >0
        if positions is not None:
            has_gt = class_id in positions
        else:
            has_gt = True
        if gt_counts is not None and gt_counts[class_id] is not None:
            has_gt = has_gt and int(gt_counts[class_id]) > 0
        valid[class_id] = bool(has_gt)

    for key in required:
        rows = arrays[key]
        # 追加一行均值：形状从 (count, 点数) 变成 (count + 1, 点数)
        with_mean = np.full((count + 1, point_count), np.nan, dtype=np.float64)
        with_mean[:count] = rows[:count]
        if valid.any():
            # 只对有效类别求 nanmean，避免「无真值」的行把均值拉成 NaN
            with_mean[count] = np.nanmean(rows[:count][valid], axis=0)
        arrays[key] = with_mean

    # 两条横轴与有效类别掩码一并交给调用方（渲染端据此跳过 NaN 行）
    arrays["recall"] = np.asarray(recall_axis, dtype=np.float64).reshape(-1)
    arrays["conf"] = np.asarray(conf_axis, dtype=np.float64).reshape(-1)
    arrays["valid_classes"] = valid

    # 元数据把「一行 = 哪个类别 id」写死，渲染端据此跳过 NaN 行、取最后一行均值
    meta: dict[str, Any] = {
        "source": {
            "evaluator": "ultralytics.DetMetrics",
            "version": version if version is not None else _version(),
            "field": source_field,
        },
        "class_order": list(names),
        "mean_row_index": count,
        "smoothing": "native curves, no extra smoothing applied",
        "arrays": {
            "recall": {"axes": ["point"], "units": "fraction 0-1",
                       "definition": "native PR-curve x axis (recall)"},
            "conf": {"axes": ["point"], "units": "fraction 0-1",
                     "definition": "native confidence sweep used by the F1/P/R curves"},
            "pr_precision": {"axes": ["class+mean", "recall"], "units": "fraction 0-1"},
            "f1": {"axes": ["class+mean", "conf"], "units": "fraction 0-1"},
            "p_conf": {"axes": ["class+mean", "conf"], "units": "fraction 0-1"},
            "r_conf": {"axes": ["class+mean", "conf"], "units": "fraction 0-1"},
            "valid_classes": {"axes": ["class"], "units": "bool",
                              "definition": "class has ground truth, so its AP is computable"},
        },
        "valid_classes": [int(class_id) for class_id in np.flatnonzero(valid)],
        "row_mapping": (
            "row i is class id i from class_order; the last row is the mean over the "
            "rows listed in valid_classes"
        ),
        "invalid_rows": (
            "rows of classes that are not in valid_classes are NaN (no ground truth in this "
            "evaluation); renderers must skip them instead of drawing a zero curve"
        ),
        "mean_row": "arithmetic mean over the valid class rows of the same array",
    }
    return arrays, meta


def _curves_from_results(results: Any) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """把 ``Metric.curves_results``（``[x, y, xlabel, ylabel]``）按曲线族归组。

    归类规则与 :func:`_legacy_curves` 相同（见 :func:`_curve_family`）；结构不
    符合预期时返回 ``None``，而不是猜测或部分导出。
    """
    if not results:
        return None
    try:
        entries = list(results)
    except TypeError:
        return None
    if not entries:
        return None
    grouped: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for entry in entries:
        # 每条必须是长度 ≥ 4 的序列：x、y、xlabel、ylabel
        if not isinstance(entry, (list, tuple)) or len(entry) < 4:
            return None
        x, y, xlabel, ylabel = entry[0], entry[1], str(entry[2]), str(entry[3])
        if x is None or y is None:
            return None
        # 族名由坐标轴标签决定，认不出就跳过（不硬塞进某一族）
        key = _curve_family(xlabel, ylabel)
        if key is None:
            continue
        x_array = np.asarray(x, dtype=np.float64).reshape(-1)
        y_array = np.asarray(y, dtype=np.float64)
        if y_array.ndim == 1:
            # y 可能是 1D（单类）或 2D（多类），统一成 2D 便于后续拼接
            y_array = y_array.reshape(1, -1)
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = (x_array, y_array)
        else:
            # 同族 x 轴长度必须一致，否则整组作废（横轴对不上就没法比较）
            if existing[0].shape != x_array.shape:
                return None
            grouped[key] = (existing[0], np.vstack([existing[1], y_array]))
    return grouped or None


def _curve_family(xlabel: str, ylabel: str) -> str | None:
    """把 ``(xlabel, ylabel)`` 归到曲线族名：pr / p_conf / r_conf / f1。

    原生画图时三张 F1/P/R 曲线都以 confidence 为横轴，只有 PR 曲线以 recall 为
    横轴，所以按「横轴含 recall/conf + 纵轴以 precision/recall/f1 开头」来区分。

    返回：
        族名；认不出来时返回 ``None``（调用方跳过该条，不硬归类）。
    """
    # 统一小写并去空白，原生标签的大小写并不完全一致
    x = xlabel.strip().lower()
    y = ylabel.strip().lower()
    if "recall" in x and y.startswith("precision"):
        return "pr"  # PR 曲线：横轴 recall，纵轴 precision
    if "conf" in x and y.startswith("precision"):
        return "p_conf"  # 置信度扫描下的 precision
    if "conf" in x and y.startswith("recall"):
        return "r_conf"  # 置信度扫描下的 recall
    if "conf" in x and y == "f1":
        return "f1"  # F1-conf 曲线：纵轴名就叫 f1
    return None


def extract_confusion(
    metrics: Any,
    *,
    conf: float | None = None,
    iou: float | None = None,
    version: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """把原生混淆矩阵导出成 ``int64`` 的 ``[真值, 预测]`` 矩阵。

    已安装 Ultralytics 的矩阵按 ``[预测, 真值]`` 索引（见 ``ConfusionMatrix.plot``：
    x 轴标 "True"、y 轴标 "Predicted"）；冻结契约要的是「行 = 真值、列 = 预测」，
    所以导出时转置，并在元数据里写明原因。

    参数：
        metrics: 原生指标对象（读 ``metrics.confusion_matrix.matrix``）。
        conf/iou: 建这张矩阵时实际使用的阈值，只原样写进元数据。
        version: 评估器版本。

    返回：
        ``(matrix, meta)``；矩阵不是非空方阵或含 NaN/Inf 时返回 ``None``——
        零矩阵是原生「没被填充」的信号，交由上层判定，这里不编造。

    副作用：无。
    """
    # 原生把矩阵包在 ConfusionMatrix 对象里，真正的数组是 .matrix
    confusion = getattr(metrics, "confusion_matrix", None)
    matrix = getattr(confusion, "matrix", None)
    if matrix is None:
        return None
    # 原生矩阵是 float 数组（没被填充时就是零矩阵），先转 float 再统一校验
    array = np.asarray(matrix, dtype=np.float64)
    # 必须是非空方阵（最后一类通常是 background）
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.size == 0:
        return None
    if not np.all(np.isfinite(array)):
        # 含 NaN/Inf ⇒ 矩阵没有被正确填充，拒绝导出（不让坏数据流到报告里）
        return None
    # 计数是整数：用 rint 而不是截断，避免 0.9999999 被抹成 0
    native = np.rint(array).astype(np.int64)
    # 关键一步：转置成 [真值, 预测]；ascontiguousarray 保证写 npz 时是连续内存
    exported = np.ascontiguousarray(native.T)
    size = exported.shape[0]
    names = _class_names(metrics)
    if len(names) == size:
        # 原生名单长度对得上（含 background 那一行/列）就直接用
        class_order = list(names)
    else:
        # 对不上时：优先用项目固定的 10 类名（+ background），再不行就用 class_<i>
        class_order = list(CLASS_NAMES[: size - 1]) if size - 1 <= NUM_CLASSES else [
            f"class_{index}" for index in range(size - 1)
        ]
    # 元数据把轴向、background 位置和阈值都写死，供渲染端与复核者核对
    meta: dict[str, Any] = {
        "true_axis": "row",
        "pred_axis": "column",
        "background_index": size - 1,
        "class_order": class_order,
        "conf": None if conf is None else float(conf),
        "iou": None if iou is None else float(iou),
        "normalization": "raw integer counts; GT-normalised only at plot time",
        "source_version": version if version is not None else _version(),
        "source": "ultralytics.utils.metrics.ConfusionMatrix",
        # 明确记录「原生是 [预测, 真值]，导出时转过置」，避免读者再转一次
        "source_orientation": (
            "the native matrix is indexed [predicted, true]; it is transposed on export so that "
            "row = ground truth and column = prediction"
        ),
        "matching": (
            "native ConfusionMatrix.process_batch: greedy one-to-one, class-agnostic matching "
            "at IoU > iou and confidence > conf"
        ),
        # 提醒：原生矩阵的阈值不等于 GUI/案例分析的 0.25，别混用
        "notes": (
            "the native validator matches the confusion matrix at its own threshold "
            "(conf = eval conf, IoU = 0.5 by the installed implementation), which is not the "
            "GUI/case-analysis threshold of 0.25"
        ),
    }
    return exported, meta
