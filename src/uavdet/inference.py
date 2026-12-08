"""无 Qt 依赖的检测引擎：CLI 的 ``predict`` 命令与 GUI 共用。

职责
----
把一张已经解码好的图像送进 Ultralytics YOLO 模型，取回**原始像素坐标系**下的
检测框；另外负责画框图，以及批量导出预测结果（annotated/*.jpg、detections.csv、
predictions.json、run_meta.json）。

输入输出
--------
* 输入：OpenCV 风格的 **BGR uint8** ``numpy`` 数组，形状 ``(H, W, 3)``。
* 输出：:class:`~uavdet.types.PredictionResult`（检测框、类别、置信度与耗时）。

关键概念
--------
* 颜色通道约定只有一条：数组按 BGR **原样**传给 ``model.predict``。Ultralytics
  把 numpy 源当作 BGR 读入，因此这里（或调用方）若再做 ``cv2.cvtColor``
  就会翻转两次通道，颜色反而错掉。``annotate`` 在副本上绘制，返回的也是 BGR。
* 每次预测都显式传入 ``imgsz``/``conf``/``iou``/``max_det``/``device`` 以及
  精度参数，不让任何 Ultralytics 默认值悄悄生效。
* 请求的设备若不存在，会经 :func:`uavdet.devices.resolve_device` 回退到 CPU；
  回退会记录到 ``detector.warnings`` 与 :func:`save_predictions` 写出的
  ``run_meta.json``，绝不会静默处理。
* 模型必须暴露固定的 10 个 VisDrone 类别，否则抛
  :class:`~uavdet.types.WeightError`，且检测器保持未加载状态
  （加载失败绝不会留下一个半初始化的模型）。

与其他模块的关系
----------------
依赖 :mod:`uavdet.types`（数据类与异常）、:mod:`uavdet.devices`（设备解析）、
:mod:`uavdet.artifacts`（原子写 JSON/文本、哈希）；被 :mod:`uavdet.cli`、
:mod:`uavdet.app`（GUI）与 :mod:`uavdet.benchmark`（测速）调用。
"""

from __future__ import annotations

# 标准库：只用到计时、路径与类型标注
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# 第三方：numpy 在模块级导入；torch / ultralytics / cv2 一律延迟导入，保持导入便宜
import numpy as np

# 同包内部依赖：原子写入与哈希、设备解析、数据类与常量
from .artifacts import now_iso, sha256_file, write_json_atomic, write_text_atomic
from .devices import DeviceChoice, resolve_device
from .types import (
    CLASS_COLORS_BGR,
    CLASS_NAMES,
    NUM_CLASSES,
    Detection,
    InferenceOptions,
    PredictionResult,
    UAVDetError,
    WeightError,
)

# 本模块对外导出的公开接口
__all__ = [
    "Detector",
    "save_predictions",
    "default_model_factory",
    "label_rect",
    "label_font_scale",
]

#: 调色板里查不到某类别 id 时使用的兜底框颜色（10 类校验通过的模型永远走不到）。
FALLBACK_COLOR = (255, 255, 255)


def default_model_factory(weights: Path) -> Any:
    """加载真实的 Ultralytics 模型（故意延迟导入）。

    参数：
        weights: 权重文件路径（通常是 ``.pt``）。

    返回：
        ``ultralytics.YOLO`` 实例。

    异常：
        导入失败或权重无法加载时原样抛出，由调用方包装成
        :class:`~uavdet.types.WeightError`。

    副作用：
        首次导入 ``ultralytics`` 会连带拖入 torch，耗时明显，所以只在真正
        要加载模型时才执行。
    """
    from ultralytics import YOLO  # noqa: PLC0415 - optional/heavy dependency

    return YOLO(str(weights))


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def _supports_ultralytics_argument(name: str) -> bool | None:
    """判断已安装的 Ultralytics 配置是否认识参数 ``name``。

    参数：
        name: 参数名，例如 ``"half"`` 或 ``"quantize"``。

    返回：
        ``True`` 表示认识；``False`` 表示不认识；``None`` 表示 ultralytics
        根本不可导入（只出现在纯绘图机器或测试里的假模型工厂上）。

    异常：
        不抛出——导入失败被内部吞掉并返回 ``None``。
    """
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - no ultralytics: caller decides
        return None  # 没有 ultralytics 时由调用方自己决定怎么传参
    return name in DEFAULT_CFG_DICT


def _precision_kwargs(half: bool, warnings: list[str]) -> dict[str, Any]:
    """跨 Ultralytics 版本显式传递所请求的推理精度。

    ``half`` 是历史参数名；新版本把它换成了 ``quantize``（``None``/32 = FP32，
    16 = FP16），并会拒绝未知的 ``half`` 键。这里绝不静默丢弃精度请求：最终
    采用的写法体现在返回值里；若请求了 ``half=True`` 却只能换写法，会往
    ``warnings`` 追加一条说明。

    参数：
        half: 是否请求半精度（FP16）推理。
        warnings: 调用方的告警列表，必要时就地追加。

    返回：
        可直接 ``**`` 展开给 ``model.predict`` 的字典。

    异常：
        不抛出。
    """
    # 老版本只认 half：直接传布尔值
    if _supports_ultralytics_argument("half"):
        return {"half": bool(half)}
    # 新版本用三态 quantize：16 = FP16，None = FP32
    if _supports_ultralytics_argument("quantize"):
        if half:
            warnings.append(
                "half precision was requested; the installed ultralytics uses the "
                "'quantize' argument, so quantize=16 is passed instead"
            )
        return {"quantize": 16 if half else None}
    # 两种写法都不认识（或 ultralytics 不可导入）：退回历史写法，至少不丢参数
    return {"half": bool(half)}


def _to_numpy(value: Any) -> np.ndarray:
    """把 ``None`` / numpy 数组 / torch 张量统一转成 numpy 数组。

    参数：
        value: Ultralytics ``Boxes`` 上的属性值，可能是 ``None``、numpy 数组
            或 torch 张量。

    返回：
        一维 numpy 数组；``value`` 为 ``None`` 时返回长度为 0 的 float64 数组，
        这样后续 ``reshape(-1, 4)`` 等操作不会因空输入报错。

    异常：
        常规输入不抛异常；只有完全无法转换的对象才会由 ``np.asarray`` 抛出。
    """
    if value is None:
        return np.zeros((0,), dtype=np.float64)
    if isinstance(value, np.ndarray):
        return value
    # torch 张量：先脱离计算图，再搬到 CPU 才能取 numpy
    detach = getattr(value, "detach", None)
    if detach is not None:
        return value.detach().cpu().numpy()
    # 其余可迭代/列表型输入
    return np.asarray(value)


def _model_names(model: Any) -> dict[int, str]:
    """从模型对象读出 ``类别 id -> 类别名`` 的映射。

    参数：
        model: 模型实例，其 ``names`` 可能是 dict、list，也可能缺失。

    返回：
        整数 key 的字典；``names`` 缺失或为空时返回空字典（由调用方判定它是
        否是一个合法的 10 类模型）。

    异常：
        不抛出——非整数 key 或无法转成字符串的值会被跳过。
    """
    raw = getattr(model, "names", None)
    names: dict[int, str] = {}
    if isinstance(raw, Mapping) and raw:
        # 最常见形式：{0: 'pedestrian', 1: 'people', ...}
        for key, value in raw.items():
            try:
                names[int(key)] = str(value)
            except (TypeError, ValueError):
                continue  # 脏 key 直接跳过，别让加载因此中断
    elif isinstance(raw, (list, tuple)) and raw:
        # 少数导出格式只给列表，此时下标就是类别 id
        names = {index: str(value) for index, value in enumerate(raw)}
    return names


def _validate_frame(image: Any) -> np.ndarray:
    """校验输入确是 BGR uint8 ``(H, W, 3)`` 数组，否则抛错。

    参数：
        image: 调用方传入的帧。

    返回：
        原对象本身（不拷贝、不做类型转换）。

    异常：
        :class:`~uavdet.types.UAVDetError`: 类型、元素类型、形状或尺寸任一不符。
    """
    if not isinstance(image, np.ndarray):
        raise UAVDetError(
            f"the detection engine expects a BGR uint8 numpy array (H, W, 3), got "
            f"{type(image).__name__}; decode/convert before calling predict()"
        )
    if image.dtype != np.uint8:
        # 浮点图（0-1 还是 0-255）语义不明确，必须由调用方先缩放再转 uint8
        raise UAVDetError(
            f"the detection engine expects uint8 pixels, got {image.dtype}; convert with "
            f"astype(np.uint8) after rescaling yourself"
        )
    if image.ndim != 3 or image.shape[2] != 3:
        # 灰度图或 RGBA 图都不接受，通道语义无法在这里猜测
        raise UAVDetError(
            f"the detection engine expects an (H, W, 3) BGR array, got shape {image.shape}"
        )
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        # 空图会让 letterbox / 卷积直接崩，提前给可读的错误
        raise UAVDetError(f"empty image of shape {image.shape}")
    return image


# ---------------------------------------------------------------------------
# 标签几何（单独抽出来，便于不画图也能量测贴边裁剪逻辑）
# ---------------------------------------------------------------------------
LABEL_FONT = 0.4  # 默认字号缩放系数
LABEL_MIN_FONT = 0.25  # 缩小适配时的下限，避免文字糊成一团
LABEL_MAX_FONT = 1.0  # 放大适配时的上限
LABEL_PADDING = 4  # 文字背景框四周的留白（像素）
#: 映射到最大字号缩放系数的“画面短边”参考值：2000x1500 的导出图标签依然可读，
#: 64x48 的缩略预览也不会被文字占满。
LABEL_FONT_REFERENCE = 900.0


def label_font_scale(text: str, width: int, height: int | None = None) -> float:
    """计算标签字号：先按画面尺寸给出可读基准，再缩小到能塞进 ``width``。

    参数：
        text: 标签文本（类别名 + 置信度）。
        width: 画面宽度（像素）。
        height: 画面高度（像素）；``None`` 或非正数时用固定基准字号。

    返回：
        介于 ``LABEL_MIN_FONT`` 与 ``LABEL_MAX_FONT`` 之间的缩放系数。

    副作用：
        内部导入 ``cv2`` 以测量文本尺寸（不做任何绘制）。
    """
    import cv2  # noqa: PLC0415 - optional/heavy dependency

    scale = LABEL_FONT
    if height is not None and int(height) > 0:
        # 以画面短边相对参考值做线性缩放：大图字号放大、小图字号收小
        reference = min(int(width), int(height)) / LABEL_FONT_REFERENCE
        scale = float(min(LABEL_MAX_FONT, max(LABEL_FONT, reference)))
    if width <= 2 * LABEL_PADDING:
        # 画面窄到只剩留白：直接用最小字号（再算比例没有意义）
        return LABEL_MIN_FONT
    # 用 OpenCV 的字形度量量出该字号下的文本宽度
    (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    if text_width + 2 * LABEL_PADDING <= width:
        return scale  # 放得下就保持基准字号
    # 按“可用宽度 / 实际宽度”等比压缩，再夹到下限与基准之间
    fitted = scale * (width - 2 * LABEL_PADDING) / float(text_width + 2 * LABEL_PADDING)
    return float(max(LABEL_MIN_FONT, min(scale, fitted)))


def label_rect(
    x1: float,
    y1: float,
    y2: float,
    text_width: int,
    text_height: int,
    baseline: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """算出完全落在画面内的标签背景矩形 ``(x, y, w, h)``。

    标签优先放在框的上方；上方没位置就改放到框下方；两边都放不下就夹进画面。
    水平方向宁可整体左移，也不在右边缘截断，因此贴着 ``x=0`` 的框
    （VisDrone 里非常常见）仍然能显示完整的类别名。

    参数：
        x1, y1: 检测框左上角（原始像素坐标，浮点）。
        y2: 检测框下边缘（用于判断能否改放到框下方）。
        text_width, text_height, baseline: ``cv2.getTextSize`` 的测量结果。
        width, height: 画面宽高（像素）。

    返回：
        整数四元组 ``(x, y, w, h)``，保证 ``x >= 0``、``x + w <= width``、
        ``y >= 0``、``y + h <= height``。
    """
    width = int(width)
    height = int(height)
    # 背景框要把文字与四周边距都算进去，但不能超过画面本身
    box_width = min(int(text_width) + 2 * LABEL_PADDING, width)
    box_height = min(int(text_height) + int(baseline) + 2 * LABEL_PADDING, height)

    x0 = int(round(float(x1)))
    if x0 + box_width > width:
        # 右边缘放不下：整体左移，而不是把类别名裁掉
        x0 = width - box_width
    x0 = max(0, min(x0, max(0, width - box_width)))  # 再夹进 [0, width - box_width]

    y0 = int(round(float(y1))) - box_height  # 默认放在框的上方
    if y0 < 0:
        below = int(round(float(y2)))
        if below + box_height <= height:
            y0 = below  # 上方越界但下方放得下：改放到框下方
        else:
            y0 = int(round(float(y1)))  # 上下都放不下：先贴住框顶，下面再夹
    y0 = max(0, min(y0, max(0, height - box_height)))
    return x0, y0, box_width, box_height


# ---------------------------------------------------------------------------
# 检测器
# ---------------------------------------------------------------------------
class Detector:
    """一个模型、一个设备、一组显式推理参数。

    典型用法::

        with Detector("weights/best.pt", device="mps") as detector:
            result = detector.predict(frame_bgr)

    属性：
        weights: 权重文件路径。
        requested_device: 调用方请求的设备字符串。
        effective_device: 实际生效的设备（回退到 CPU 时与请求值不同）。
        warnings: 加载/推理过程中累积的告警（设备回退、类别名不符等）。
        model: 底层 Ultralytics 模型；未加载时为 ``None``。
    """

    def __init__(
        self,
        weights: str | Path,
        device: str = "cpu",
        *,
        model_factory: Callable[[Path], Any] | None = None,
        name_map: Mapping[int, str] | None = None,
    ) -> None:
        """记录构造参数，不加载权重（真正的加载发生在 :meth:`load` 里）。

        参数：
            weights: 权重文件路径。
            device: 请求的推理设备，如 ``"cpu"`` / ``"cuda:0"`` / ``"mps"``。
            model_factory: 可选的模型工厂，签名 ``(Path) -> Any``；测试注入假
                模型时使用，``None`` 表示加载真实的 Ultralytics 模型。
            name_map: 可选的 ``类别 id -> 名称`` 覆盖表。

        副作用：
            只初始化状态；不碰磁盘、不导入 torch。
        """
        self.weights = Path(weights)
        self.requested_device = str(device)
        self.effective_device = "cpu"  # 加载前先假定 CPU，load() 会按解析结果覆盖
        self.model_factory = model_factory
        # 类别名覆盖表：统一把 key 转成 int，避免外部传入字符串 key
        self.name_map = {int(key): str(value) for key, value in (name_map or {}).items()}
        self.warnings: list[str] = []
        self.model: Any = None
        self.device_choice: DeviceChoice | None = None
        self._names: dict[int, str] = {}
        self._loaded = False
        self._load_stats: dict[str, Any] = {}

    # -- 状态 -------------------------------------------------------------
    @property
    def loaded(self) -> bool:
        """模型是否已成功加载（``_loaded`` 与 ``model`` 必须同时成立）。"""
        return bool(self._loaded and self.model is not None)

    @property
    def names(self) -> dict[int, str]:
        """类别 id -> 名称的副本（外部改动不会污染检测器内部状态）。"""
        return dict(self._names)

    def __repr__(self) -> str:  # pragma: no cover - display only
        """调试用字符串：权重名、请求/生效设备与加载状态。"""
        return (
            f"Detector(weights={self.weights.name!r}, device={self.requested_device!r}, "
            f"effective={self.effective_device!r}, loaded={self.loaded})"
        )

    # -- 生命周期 ---------------------------------------------------------
    def load(self) -> dict[str, Any]:
        """加载权重，并返回可 JSON 序列化的统计信息。

        返回：
            含权重路径、权重 SHA256、类别数、类别名、设备解析结果与告警的字典；
            已加载时直接返回缓存结果的副本。

        异常：
            :class:`~uavdet.types.WeightError`: 权重文件不存在、模型构造失败、
                类别数不是 10、类别 id 越界，或 ``name_map`` 越界。任何失败都会
                先把检测器重置为未加载状态再抛出。

        副作用：
            导入/构造 Ultralytics 模型；计算权重文件哈希（读盘一次）。
        """
        if self.loaded:
            return dict(self._load_stats)  # 幂等：重复调用不会重复加载
        if not self.weights.is_file():
            raise WeightError(
                f"weights not found: {self.weights}; a 10-class VisDrone checkpoint is required"
            )

        # 设备解析：请求的 cuda/mps 不可用时在这里回退到 CPU
        choice = resolve_device(self.requested_device)
        self.device_choice = choice
        self.effective_device = choice.effective
        for message in choice.warnings:
            if message not in self.warnings:
                self.warnings.append(message)  # 回退原因去重后保留

        factory = self.model_factory or default_model_factory
        try:
            model = factory(self.weights)
        except Exception as exc:  # noqa: BLE001 - surfaced as WeightError
            # 构造失败：清空状态，绝不留下半初始化的模型
            self._reset()
            raise WeightError(
                f"cannot load weights {self.weights}: {type(exc).__name__}: {exc}"
            ) from exc

        names = _model_names(model)
        if len(names) != NUM_CLASSES:
            # 类别数不对（典型：80 类 COCO 模型）直接拒绝，避免张冠李戴
            self._reset()
            raise WeightError(
                f"{self.weights.name} describes {len(names)} class(es), but this project "
                f"requires the {NUM_CLASSES} VisDrone classes {list(CLASS_NAMES)}; refusing to "
                f"run an 80-class COCO model as if it were the project model"
            )
        unknown = sorted(set(names) - set(range(NUM_CLASSES)))
        if unknown:
            # 类别 id 超出固定的 0-9 顺序，后面的画图与评估都会错位
            self._reset()
            raise WeightError(
                f"{self.weights.name} uses class ids {unknown}, which are outside the fixed "
                f"0-{NUM_CLASSES - 1} VisDrone order"
            )
        if self.name_map:
            outside = sorted(set(self.name_map) - set(range(NUM_CLASSES)))
            if outside:
                # 覆盖表里出现非法 id：直接报错，不做静默忽略
                raise WeightError(f"name_map contains class ids outside 0-{NUM_CLASSES - 1}: {outside}")
            # 只覆盖 name_map 里给出的 id，其余类别保留模型自带的名字
            names = {class_id: self.name_map.get(class_id, name) for class_id, name in names.items()}
        if tuple(names[index] for index in range(NUM_CLASSES)) != CLASS_NAMES and not self.name_map:
            # 顺序对但名字不同（如中文/别名词表）：只告警，不阻断推理
            self.warnings.append(
                f"{self.weights.name} uses the class names "
                f"{[names[index] for index in range(NUM_CLASSES)]} instead of the VisDrone names; "
                f"the class order (0-9) is still the one the project uses"
            )

        self.model = model
        self._names = names
        self._loaded = True
        self._load_stats = {
            "weights": str(self.weights),
            "weights_sha256": sha256_file(self.weights),  # 让产出物可追溯到具体权重
            "num_classes": len(names),
            "names": {str(key): value for key, value in sorted(names.items())},
            "device": {
                "requested": choice.requested,
                "effective": choice.effective,
                "kind": choice.kind,
                "warnings": list(choice.warnings),
            },
            "warnings": list(self.warnings),
        }
        return dict(self._load_stats)

    def _reset(self) -> None:
        """清空模型与加载状态（供加载失败回滚和 ``close`` 复用）。"""
        self.model = None
        self._names = {}
        self._loaded = False
        self._load_stats = {}

    def close(self) -> None:
        """释放模型（幂等；之后再调用 ``load``/``predict`` 会重新加载）。"""
        self._reset()

    def __enter__(self) -> "Detector":
        """进入 ``with`` 上下文时返回自身（不触发加载）。"""
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        """离开 ``with`` 时释放模型；不吞异常（返回值恒为 ``None``）。"""
        self.close()

    # -- 推理 -------------------------------------------------------------
    def inference_options(self, options: InferenceOptions | None = None) -> InferenceOptions:
        """返回调用方给出的 ``options``，否则返回本检测器“设备正确”的默认值。

        参数：
            options: 调用方显式配置；``None`` 时构造只带设备字段的默认值。

        返回：
            :class:`~uavdet.types.InferenceOptions` 实例。
        """
        if options is not None:
            return options
        # 已加载时用生效设备；未加载则现场解析一次请求设备，
        # 避免默认值里写着这台机器上并不存在的 cuda/mps。
        device = self.effective_device if self.loaded else resolve_device(self.requested_device).effective
        return InferenceOptions(device=str(device))

    def predict(
        self,
        image_bgr: np.ndarray,
        options: InferenceOptions | None = None,
        *,
        image_id: str = "array",
        source: str = "",
    ) -> PredictionResult:
        """对单张图跑一次推理，返回原始像素坐标系下的检测结果。

        参数：
            image_bgr: BGR uint8 ``(H, W, 3)`` 数组（原样传给模型，不要预转换）。
            options: 推理参数；``None`` 时用 :meth:`inference_options` 的默认值。
            image_id: 结果里的图像标识（批量导出时用文件名 stem）。
            source: 来源路径，只用于溯源记录。

        返回：
            :class:`~uavdet.types.PredictionResult`：图像宽高、检测框列表、耗时。

        异常：
            :class:`~uavdet.types.UAVDetError`: 输入不是合法帧，或
                ``model.predict`` 返回的对象没有 ``boxes`` 属性。
            :class:`~uavdet.types.WeightError`: 首次调用触发 ``load()`` 且失败。

        副作用：
            首次调用会自动加载权重（较慢）。
        """
        image = _validate_frame(image_bgr)
        if not self.loaded:
            self.load()  # 懒加载：调用方不必先显式 load()
        resolved = self.inference_options(options)
        kwargs = self._predict_kwargs(resolved)
        started = time.perf_counter()  # 计时只包住“预处理 + 前向 + 后处理”
        # BGR 数组原样传入：Ultralytics 把 ndarray 源当作 BGR 读，
        # 这里再做 cvtColor 会变成二次转换，颜色反而错。
        raw_results = self.model.predict(source=image, **kwargs)
        wall_ms = (time.perf_counter() - started) * 1000.0
        # predict 可能返回单个 Results，也可能返回列表；统一成列表后取第一张
        results = list(raw_results) if isinstance(raw_results, (list, tuple)) else [raw_results]
        result = results[0] if results else None
        if result is not None and not hasattr(result, "boxes"):
            # 后端不兼容（例如假模型直接返回 ndarray）：立即失败而不是返回空结果
            raise UAVDetError(
                f"model.predict returned {type(result).__name__} instead of an Ultralytics "
                f"Results object with a 'boxes' attribute; the detection result cannot be read"
            )
        height, width = int(image.shape[0]), int(image.shape[1])
        # orig_shape 是模型 letterbox 之前的原图尺寸，用它做最终尺寸更可信
        orig_shape = getattr(result, "orig_shape", None)
        if orig_shape is not None and len(tuple(orig_shape)) >= 2:
            height, width = int(orig_shape[0]), int(orig_shape[1])

        detections = self._parse_detections(result, limit=int(resolved.max_det))
        timing = self._timing(result, wall_ms)
        return PredictionResult(
            image_id=str(image_id),
            source=str(source),
            width=width,
            height=height,
            detections=detections,
            timing=timing,
        )

    def _predict_kwargs(self, options: InferenceOptions) -> dict[str, Any]:
        """把 ``InferenceOptions`` 摊平成 ``model.predict`` 的关键字参数。

        每次都给全阈值与设备，避免 Ultralytics 默认值悄悄生效。

        参数：
            options: 本次推理参数。

        返回：
            可直接 ``**`` 展开的字典；精度参数由 :func:`_precision_kwargs`
            按已安装版本决定。
        """
        kwargs: dict[str, Any] = {
            "imgsz": int(options.imgsz),  # 推理分辨率（会做 letterbox）
            "conf": float(options.conf),  # 置信度阈值
            "iou": float(options.iou),  # NMS 的 IoU 阈值
            "max_det": int(options.max_det),  # 每图最多保留的检测框数
            "device": str(self.effective_device or options.device),  # 生效设备优先于请求设备
            "verbose": False,  # 关掉逐图日志，批量时输出才干净
        }
        kwargs.update(_precision_kwargs(bool(options.half), self.warnings))
        return kwargs

    def _parse_detections(self, result: Any, *, limit: int) -> list[Detection]:
        """把 Ultralytics ``Results.boxes`` 解析成按置信度降序的 ``Detection`` 列表。

        NMS 已在模型内部完成；这里只做字段提取、非法框丢弃、排序与数量上限。

        参数：
            result: 单张图的 ``Results`` 对象，可能为 ``None``。
            limit: 最多保留多少个检测框（``<= 0`` 表示不截断）。

        返回：
            ``Detection`` 列表，按置信度从高到低。

        副作用：
            非法的框会以告警形式追加到 ``self.warnings``（不中断整张图）。
        """
        if result is None:
            return []
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []  # 模型没有返回任何框
        # 取 xyxy 坐标、置信度、类别 id，统一成 numpy 并压平成 (N, 4) / (N,)
        xyxy = _to_numpy(getattr(boxes, "xyxy", None)).astype(np.float64).reshape(-1, 4)
        confidences = _to_numpy(getattr(boxes, "conf", None)).astype(np.float64).reshape(-1)
        classes = _to_numpy(getattr(boxes, "cls", None)).astype(np.float64).reshape(-1)
        count = min(len(xyxy), len(confidences), len(classes))  # 防御三个数组长度不一致
        parsed: list[Detection] = []
        for index in range(count):
            coords = [float(value) for value in xyxy[index]]
            if not all(np.isfinite(value) for value in coords):
                continue  # NaN/inf 的框画不出来也评估不了，直接丢弃
            class_id = int(round(float(classes[index])))
            name = self._names.get(class_id, f"class_{class_id}")  # 兜底名，避免 KeyError
            try:
                parsed.append(
                    Detection(
                        class_id=class_id,
                        class_name=name,
                        confidence=float(confidences[index]),
                        xyxy=(coords[0], coords[1], coords[2], coords[3]),
                    )
                )
            except ValueError as exc:
                # Detection 自身校验失败（如负宽高）：记告警但不中断整张图
                self.warnings.append(f"dropped an invalid box from the model output: {exc}")
        # 置信度从高到低排序，再按配置的 max_det 截断
        # （模型内建 NMS 已截断一次，这里保证假模型/其他后端也守规矩）。
        parsed.sort(key=lambda detection: detection.confidence, reverse=True)
        if limit > 0 and len(parsed) > limit:
            parsed = parsed[:limit]
        return parsed

    def _timing(self, result: Any, wall_ms: float) -> dict[str, float]:
        """汇总耗时：模型自报的 preprocess/inference/postprocess 加上实测墙钟时间。

        参数：
            result: ``Results`` 对象（可读其 ``speed`` 字典），可为 ``None``。
            wall_ms: 调用方实测的整次 ``predict`` 毫秒数。

        返回：
            形如 ``{"preprocess_ms": .., "inference_ms": .., "postprocess_ms": ..,
            "total_ms": .., "wall_ms": ..}`` 的字典；模型没给 ``speed`` 时
            只含 ``wall_ms``。

        异常：
            不抛出——非数值或非有限值的时间字段会被跳过。
        """
        timing: dict[str, float] = {}
        speed = getattr(result, "speed", None) if result is not None else None
        if isinstance(speed, Mapping) and speed:
            total = 0.0
            for key in ("preprocess", "inference", "postprocess"):
                value = speed.get(key)
                if value is None:
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue  # 非数值：跳过这一项，别让整次预测失败
                if np.isfinite(number):
                    timing[f"{key}_ms"] = number
                    total += number
            if timing:
                timing["total_ms"] = total  # 三段之和，与 wall_ms 通常会略有出入
        timing["wall_ms"] = float(wall_ms)  # 实测墙钟时间始终保留
        return timing

    # -- 绘制 -------------------------------------------------------------
    def annotate(
        self,
        image_bgr: np.ndarray,
        detections: Sequence[Detection],
        options: InferenceOptions | None = None,
    ) -> np.ndarray:
        """在 BGR 副本上画框与标签并返回副本（入参图像不被修改）。

        参数：
            image_bgr: BGR uint8 帧。
            detections: 要绘制的检测框序列。
            options: 若给出，低于 ``options.conf`` 的框不绘制。

        返回：
            画好框的新 BGR 数组（与输入同尺寸）。

        异常：
            :class:`~uavdet.types.UAVDetError`: 输入不是合法帧。

        副作用：
            导入 ``cv2``；不写盘。
        """
        import cv2  # noqa: PLC0415 - optional/heavy dependency

        image = _validate_frame(image_bgr)
        canvas = np.array(image, copy=True)  # 关键：先拷贝，绝不改动调用方的数组
        height, width = int(canvas.shape[0]), int(canvas.shape[1])
        min_conf = float(options.conf) if options is not None else 0.0
        for detection in detections:
            if detection.confidence < min_conf:
                continue  # 低于展示阈值：跳过不画
            # 每个类别固定一种 BGR 颜色；未知 id 用兜底白色
            colour = (CLASS_COLORS_BGR[detection.class_id]
                      if 0 <= detection.class_id < len(CLASS_COLORS_BGR) else FALLBACK_COLOR)
            # 坐标取整并夹进画面，防止 OpenCV 因越界点把整个框静默丢掉
            x1 = int(max(0, min(width - 1, round(detection.x1))))
            y1 = int(max(0, min(height - 1, round(detection.y1))))
            x2 = int(max(0, min(width - 1, round(detection.x2))))
            y2 = int(max(0, min(height - 1, round(detection.y2))))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)  # 线宽 2 像素的检测框
            label = f"{detection.class_name} {detection.confidence:.2f}"
            scale = label_font_scale(label, width, height)  # 字号按画面尺寸自适应
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
            )
            label_x, label_y, label_w, label_h = label_rect(
                x1, y1, y2, text_width, text_height, baseline, width, height
            )
            cv2.rectangle(
                canvas,
                (label_x, label_y),
                (label_x + label_w, label_y + label_h),
                colour,
                -1,  # 线宽 -1 = 实心填充，做出文字背景块
            )
            # 文本绘制原点是基线：把基线夹进背景矩形，避免文字压到框上
            text_y = min(label_y + label_h - 2,
                         label_y + text_height + max(1, baseline // 2) + 1)
            cv2.putText(
                canvas,
                label,
                (label_x + LABEL_PADDING // 2, max(text_height, text_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (0, 0, 0),  # 纯黑文字，衬在类别色块上
                1,
                cv2.LINE_AA,  # 抗锯齿，导出的图更干净
            )
        return canvas


# ---------------------------------------------------------------------------
# 批量导出
# ---------------------------------------------------------------------------
def save_predictions(
    detector: Detector,
    images: Sequence[str | Path],
    out_dir: str | Path,
    options: InferenceOptions,
) -> list[PredictionResult]:
    """对一批图片推理并落盘：标注图、CSV、两份 JSON 与运行元信息。

    产出（相对 ``out_dir``）：
        ``annotated/<image_id>.jpg`` 标注图；
        ``detections.csv`` 逐框明细；
        ``predictions.json`` 全部结果的结构化记录；
        ``run_meta.json`` 权重/设备/参数/耗时/软件版本等运行元信息。

    参数：
        detector: 已配置的检测器（内部会按需加载权重）。
        images: 图片路径序列。
        out_dir: 输出目录，不存在时自动创建。
        options: 本次推理参数。

    返回：
        与 ``images`` 顺序一致的 :class:`~uavdet.types.PredictionResult` 列表。

    异常：
        :class:`~uavdet.types.UAVDetError`: 图片无法解码，或标注图写盘失败。

    副作用：
        写磁盘；同名的图片 stem 会被改成 ``<stem>_1``、``<stem>_2`` 以保证
        图像 id 与文件名唯一。
    """
    import cv2  # noqa: PLC0415 - optional/heavy dependency

    target = Path(out_dir)
    annotated_dir = target / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)  # 标注图单独放子目录
    results: list[PredictionResult] = []
    rows: list[list[Any]] = []  # CSV 数据行（含零检测图的占位行）
    used_ids: dict[str, int] = {}  # stem -> 已出现次数，用于给重名文件编号

    for source in images:
        path = Path(source)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # 读成 BGR
        if image is None:
            raise UAVDetError(f"cannot decode image: {path}")
        image_id = path.stem
        if image_id in used_ids:
            used_ids[image_id] += 1
            # 两个同名文件不能共用稳定的 id 或文件名，追加序号区分
            image_id = f"{image_id}_{used_ids[image_id]}"
        else:
            used_ids[image_id] = 0
        result = detector.predict(
            image, options, image_id=image_id, source=str(path)
        )
        annotated = detector.annotate(image, result.detections, options)  # 原图不变，返回副本
        annotated_path = annotated_dir / f"{image_id}.jpg"
        if not cv2.imwrite(str(annotated_path), annotated):
            # 写盘失败必须显式报错，否则报告里会指向不存在的图
            raise UAVDetError(f"cannot write {annotated_path}")
        results.append(result)
        if result.detections:
            for detection in result.detections:
                # 每行一个检测框；置信度 6 位小数、坐标 3 位小数，便于复算
                rows.append([
                    result.image_id, result.source, result.count,
                    detection.class_id, detection.class_name,
                    f"{detection.confidence:.6f}",
                    f"{detection.x1:.3f}", f"{detection.y1:.3f}",
                    f"{detection.x2:.3f}", f"{detection.y2:.3f}",
                ])
        else:
            # 零检测的图也要留一行，不能被静默丢掉
            rows.append([result.image_id, result.source, 0, "", "", "", "", "", "", ""])

    header = ["image_id", "source", "num_detections", "class_id", "class_name",
              "confidence", "x1", "y1", "x2", "y2"]
    csv_lines = [",".join(header)]
    for row in rows:
        csv_lines.append(",".join(_csv_cell(value) for value in row))  # 逐格做 CSV 转义
    write_text_atomic(target / "detections.csv", "\n".join(csv_lines) + "\n")  # 原子写

    load_stats = dict(detector._load_stats) if detector.loaded else {}
    choice = detector.device_choice
    # 设备块：优先用解析结果，缺失时退回检测器自身字段，保证字段永远齐全
    device_block = {
        "requested": choice.requested if choice is not None else detector.requested_device,
        "effective": choice.effective if choice is not None else detector.effective_device,
        "kind": choice.kind if choice is not None else "cpu",
        "warnings": list(detector.warnings),
    }
    # 参数块：把本次推理用到的阈值原样记录，报告里不必猜
    options_block = {
        "imgsz": int(options.imgsz),
        "conf": float(options.conf),
        "iou": float(options.iou),
        "max_det": int(options.max_det),
        "half": bool(options.half),
    }
    write_json_atomic(
        target / "predictions.json",
        {
            "schema": 1,  # 产出物格式版本
            "created_at": now_iso(),
            "weights": str(detector.weights),
            "weights_sha256": load_stats.get("weights_sha256"),
            "class_names": [detector.names.get(index, CLASS_NAMES[index]) for index in range(NUM_CLASSES)],
            "options": options_block,
            "device": device_block,
            "num_images": len(results),
            "num_detections": sum(result.count for result in results),
            "results": [result.to_dict() for result in results],
        },
    )
    write_json_atomic(
        target / "run_meta.json",
        {
            "schema": 1,
            "created_at": now_iso(),
            "weights": str(detector.weights),
            "weights_sha256": load_stats.get("weights_sha256"),
            "num_classes": load_stats.get("num_classes"),
            "options": options_block,
            "device": device_block,
            "warnings": list(detector.warnings),
            "num_images": len(results),
            "num_detections": sum(result.count for result in results),
            "timing_ms": _aggregate_timing(results),  # 本次批量推理的耗时汇总
            "annotated_dir": "annotated",
            "software": {"opencv": getattr(cv2, "__version__", "unknown")},
        },
    )
    return results


def _csv_cell(value: Any) -> str:
    """把一个单元格转成合法 CSV 文本（按需加引号并转义内部引号）。

    参数：
        value: 任意值，先 ``str()`` 再写入。

    返回：
        含逗号、引号或换行的值会被双引号包住，内部 ``"`` 写成 ``""``。
    """
    text = str(value)
    if any(character in text for character in (",", '"', "\n")):
        return '"' + text.replace('"', '""') + '"'
    return text


def _aggregate_timing(results: Sequence[PredictionResult]) -> dict[str, float]:
    """汇总一批结果的实测墙钟耗时（总数、均值、最大值）。

    参数：
        results: 预测结果列表；其中缺 ``wall_ms`` 的按 0 计。

    返回：
        空列表时返回空字典；否则含 ``num_images``、``sum_wall_ms``、
        ``mean_wall_ms``、``max_wall_ms``。
    """
    totals = [float(result.timing.get("wall_ms", 0.0)) for result in results]
    if not totals:
        return {}
    return {
        "num_images": len(totals),
        "sum_wall_ms": float(sum(totals)),
        "mean_wall_ms": float(sum(totals) / len(totals)),
        "max_wall_ms": float(max(totals)),
    }
