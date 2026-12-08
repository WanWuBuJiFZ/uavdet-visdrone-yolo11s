"""与 Qt 无关的共享数据类型：CLI、绘图、桌面 App 共用的一份“数据契约”。

职责：
* 固定 VisDrone2019-DET 的 10 类顺序、中文名与配色；
* 定义实验阶段（stage）常量与其状态机取值；
* 定义项目异常体系（带进程退出码）；
* 定义检测结果、预测结果、推理参数、运行目录句柄等数据结构与几何工具。

关键概念：
* **类别顺序不可变**：标签文件里的 class id、mAP 计算、绘图配色、GUI 表格都按
  同一个下标序列解释，一旦重排，历史结果全部失效。
* **坐标系**：:class:`Detection` 的 ``xyxy`` 一律是“原始图像像素坐标”，不是
  归一化坐标，也不是 letterbox 之后网络输入上的坐标；缩放回原图的换算在推理
  适配层完成，这里只保存最终值。
* **本模块导入必须零重依赖**：不能 import torch / ultralytics / OpenCV / PyQt6，
  否则 ``uavdet --help``、``config check``、``plot`` 在纯 CPU 云机上就起不来。

输入 / 输出：本模块不做 I/O，只提供常量、数据类与纯函数；序列化入口是各数据类
的 ``to_dict`` / ``from_dict``（产出 JSON 安全的 dict）。

与其他模块的关系：
* :mod:`uavdet.config` 用 ``CLASS_NAMES`` / ``NUM_CLASSES`` 校验类别表，用
  ``ConfigError`` 报配置错误；
* :mod:`uavdet.artifacts` 用 ``STAGE_*`` 常量维护 manifest 的阶段状态；
* :mod:`uavdet.inference` 产出 :class:`PredictionResult`，用 ``CLASS_COLORS_BGR`` 画框；
* :mod:`uavdet.evaluation` 用 :func:`bbox_iou` 做 1-1 匹配。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "CLASS_NAMES",
    "CLASS_NAMES_CN",
    "CLASS_COLORS_BGR",
    "CLASS_COLORS_HEX",
    "NUM_CLASSES",
    "STAGE_NAMES",
    "STAGE_STATES",
    "STAGE_STATUS_PENDING",
    "STAGE_STATUS_RUNNING",
    "STAGE_STATUS_COMPLETE",
    "STAGE_STATUS_FAILED",
    "STAGE_STATUS_INTERRUPTED",
    "STAGE_STATUS_SKIPPED",
    "UAVDetError",
    "ConfigError",
    "DataError",
    "RunError",
    "WeightError",
    "EvaluationError",
    "AdapterError",
    "Detection",
    "PredictionResult",
    "InferenceOptions",
    "RunContext",
]

# ---------------------------------------------------------------------------
# 固定的 VisDrone2019-DET 类别顺序（下标 0-9）。
# 绝不能重排：标签、指标、图表与 GUI 全部依赖这个序列。
# ---------------------------------------------------------------------------
CLASS_NAMES: tuple[str, ...] = (
    "pedestrian",        # 0 行人
    "people",            # 1 人群
    "bicycle",           # 2 自行车
    "car",               # 3 小汽车
    "van",               # 4 面包车
    "truck",             # 5 卡车
    "tricycle",          # 6 三轮车
    "awning-tricycle",   # 7 带篷三轮车
    "bus",               # 8 公交车
    "motor",             # 9 摩托车
)
# 类别数由元组长度推导（当前为 10），避免手写常量与列表不一致。
NUM_CLASSES: int = len(CLASS_NAMES)

# 类别中文名，顺序与 CLASS_NAMES 一一对应（同下标即同一类）。
CLASS_NAMES_CN: tuple[str, ...] = (
    "行人",
    "人群",
    "自行车",
    "小汽车",
    "面包车",
    "卡车",
    "三轮车",
    "带篷三轮车",
    "公交车",
    "摩托车",
)

# OpenCV 画框用色；故意按 BGR 排列（cv2 的通道顺序就是 BGR，不是 RGB）。
CLASS_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (43, 87, 255),
    (0, 195, 255),
    (83, 200, 0),
    (243, 150, 33),
    (176, 39, 156),
    (0, 152, 255),
    (212, 188, 0),
    (99, 30, 233),
    (80, 175, 76),
    (183, 58, 103),
)

# 报告插图用的色盲友好调色板（Okabe-Ito 扩展版），十六进制 RGB。
CLASS_COLORS_HEX: tuple[str, ...] = (
    "#0072B2",
    "#009E73",
    "#E69F00",
    "#D55E00",
    "#56B4E9",
    "#CC79A7",
    "#F0E442",
    "#8C6D31",
    "#4B4B4B",
    "#7E57C2",
)

# ---------------------------------------------------------------------------
# 实验阶段 / 状态
# ---------------------------------------------------------------------------
# 一次正式实验按顺序走完的五个阶段；manifest 里每个阶段各占一个状态槽。
STAGE_NAMES: tuple[str, ...] = ("audit", "train", "evaluation", "benchmark", "figures")

# 阶段状态取值：与 artifacts 里 begin/complete/fail/interrupt/skip 的语义一一对应。
STAGE_STATUS_PENDING = "pending"          # 尚未开始（或已重置）
STAGE_STATUS_RUNNING = "running"          # 正在运行
STAGE_STATUS_COMPLETE = "complete"        # 正常完成，产物可复用
STAGE_STATUS_FAILED = "failed"            # 抛异常终止（可重跑）
STAGE_STATUS_INTERRUPTED = "interrupted"  # 进程被中断（如 Ctrl-C），未完成
STAGE_STATUS_SKIPPED = "skipped"          # 主动跳过（例如不生成图表）

# 合法状态全集，供校验代码检查状态字符串是否在允许范围内。
STAGE_STATES: tuple[str, ...] = (
    STAGE_STATUS_PENDING,
    STAGE_STATUS_RUNNING,
    STAGE_STATUS_COMPLETE,
    STAGE_STATUS_FAILED,
    STAGE_STATUS_INTERRUPTED,
    STAGE_STATUS_SKIPPED,
)


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------
class UAVDetError(Exception):
    """项目所有异常的基类（message 面向最终用户，可直接打印）。"""

    # 默认进程退出码；子类按错误类别覆盖成不同数字，便于脚本/CI 分流。
    exit_code = 1


class ConfigError(UAVDetError):
    """配置非法：未知/拼错的键、违规取值范围、非法 run_id 等。"""

    exit_code = 2


class DataError(UAVDetError):
    """数据集审计失败，或无法生成/准备数据集视图。"""

    exit_code = 3


class RunError(UAVDetError):
    """运行目录或阶段状态异常（例如重复运行一个已完成的阶段）。"""

    exit_code = 4


class WeightError(UAVDetError):
    """权重文件缺失、未校验通过，或类别数与数据不一致。"""

    exit_code = 5


class EvaluationError(UAVDetError):
    """原生验证（val）或指标导出失败。"""

    exit_code = 6


class AdapterError(EvaluationError):
    """已安装的 Ultralytics 版本缺少某个必需字段（版本适配层不兼容）。"""


# ---------------------------------------------------------------------------
# 检测结果
# ---------------------------------------------------------------------------
def _finite(value: float, what: str) -> float:
    """把 ``value`` 转成 float，遇到 NaN/Inf 立刻报错，防止脏数值扩散。

    参数：
        value: 待检查的数值（任意可转 float 的对象）。
        what: 出错信息里用来指明“哪个字段”的名字。

    返回：
        转换后的有限 float。

    异常：
        ValueError: 不能用 float() 转换，或结果是 NaN/±Inf。

    副作用：无。
    """
    value = float(value)
    # math.isfinite 同时排除 NaN 与 ±Inf：坐标/置信度里出现这类值说明上游算错了。
    if not math.isfinite(value):
        raise ValueError(f"{what} is not finite: {value!r}")
    return value


@dataclass(frozen=True)
class Detection:
    """原始图像像素坐标系里的一个检测框。

    数值在这里保持完整精度，四舍五入只发生在渲染表格或 CSV 时，以免先舍入
    再参与后续统计造成误差累积。``xyxy`` 的语义是 ``(x1, y1, x2, y2)``
    （左上、右下，单位：原图像素），且要求 ``x2 >= x1``、``y2 >= y1``。

    参数：
        class_id: 类别下标（0-9，对应 :data:`CLASS_NAMES`）。
        class_name: 类别英文名，冗余保存以便导出结果不依赖类别表。
        confidence: 置信度分数（有限值；不强制在 [0,1]，由上游模型决定）。
        xyxy: 四个坐标（原图像素，float）。

    异常：字段不合法时由 ``__post_init__`` 抛 ``ValueError``。

    副作用：无（frozen dataclass，构造后不可变）。
    """

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        """构造后自检：类型、取值范围、坐标有限性与框的退化情况。

        用 ``object.__setattr__`` 写回，是因为 frozen dataclass 禁止普通赋值，
        这里只做“规范化 + 校验”，不改变字段语义。

        异常：任何一项检查失败都抛 ``ValueError``（数据契约被违反）。
        """
        # bool 是 int 的子类，必须显式排除，否则 True 会被当成 class_id=1。
        if not isinstance(self.class_id, int) or isinstance(self.class_id, bool):
            raise ValueError(f"class_id must be int, got {self.class_id!r}")
        # 上界用更宽松的 255 而非 NUM_CLASSES：这里只做合理性检查，
        # 防止明显错误的巨大下标进入后续绘制/JSON（本项目实际只有 10 类）。
        if not (0 <= self.class_id < 255):
            raise ValueError(f"class_id out of range: {self.class_id}")
        # 逐坐标做有限性检查（NaN/Inf 会污染后续 IoU 与统计）。
        coords = tuple(_finite(v, "xyxy") for v in self.xyxy)
        # 必须正好四个数；个数不对说明调用方组织参数时出错。
        if len(coords) != 4:
            raise ValueError(f"xyxy needs 4 numbers, got {len(coords)}")
        x1, y1, x2, y2 = coords
        # 退化框（右下点跑到左上点左侧/上方）会让面积变负，直接拒绝。
        if x2 < x1 or y2 < y1:
            raise ValueError(f"degenerate box: {coords}")
        # frozen dataclass 下用 object.__setattr__ 写入“规范化后的副本”（元组）。
        object.__setattr__(self, "xyxy", coords)
        # 置信度同样必须是有限值；注意不裁剪到 [0,1]，保留模型原始输出。
        object.__setattr__(self, "confidence", _finite(self.confidence, "confidence"))

    # -- 派生几何量（单位：原图像素） --------------------------------------
    @property
    def x1(self) -> float:
        """左上角 x 坐标（原图像素）。"""
        return self.xyxy[0]

    @property
    def y1(self) -> float:
        """左上角 y 坐标（原图像素）。"""
        return self.xyxy[1]

    @property
    def x2(self) -> float:
        """右下角 x 坐标（原图像素）。"""
        return self.xyxy[2]

    @property
    def y2(self) -> float:
        """右下角 y 坐标（原图像素）。"""
        return self.xyxy[3]

    @property
    def width(self) -> float:
        """框宽（像素）；``__post_init__`` 已保证非负。"""
        return self.xyxy[2] - self.xyxy[0]

    @property
    def height(self) -> float:
        """框高（像素）；``__post_init__`` 已保证非负。"""
        return self.xyxy[3] - self.xyxy[1]

    @property
    def area(self) -> float:
        """框面积（平方像素），等于宽乘高。"""
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        """导出成 JSON 安全的 dict（保持完整精度，不做四舍五入）。

        返回：
            含 class_id / class_name / confidence / xyxy 四个键的 dict；
            ``xyxy`` 被转成 list（JSON 没有 tuple 类型）。
        """
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            # 拆成四个标量再组 list，保证 JSON 里是普通数组而不是奇怪的序列化结果。
            "xyxy": [self.xyxy[0], self.xyxy[1], self.xyxy[2], self.xyxy[3]],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Detection":
        """从 :meth:`to_dict` 产出的 dict 还原 :class:`Detection`。

        参数：
            data: 至少含 class_id / class_name / confidence / xyxy 的映射。

        返回：
            新的 Detection 实例（会重新经过 ``__post_init__`` 校验）。

        异常：
            KeyError: 缺字段；ValueError/TypeError: 数值无法转换或校验失败。
        """
        # 先取出坐标序列，再逐项 float 化，容忍传入的是 list 或 tuple。
        xyxy = data["xyxy"]
        return cls(
            class_id=int(data["class_id"]),
            class_name=str(data["class_name"]),
            confidence=float(data["confidence"]),
            xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
        )


@dataclass
class PredictionResult:
    """一张图像的完整预测结果。

    没有任何检测框也是合法结果：此时 ``detections`` 为空列表，但 ``image_id``
    仍然保留，绝不把这张图从统计里丢掉（否则漏检会被误算成“没这张图”）。

    参数：
        image_id: 图像标识（通常是文件名去扩展名，用于与标注对齐）。
        source: 图像来源路径或描述，便于追溯。
        width / height: 原始图像尺寸（像素），必须为正。
        detections: 检测框列表；可省略，默认为空。
        timing: 各阶段耗时（秒），键名由推理层定义。

    异常：尺寸非正或不合法时由 ``__post_init__`` 抛 ``ValueError``。
    """

    image_id: str
    source: str
    width: int
    height: int
    # default_factory=list：每张图独立一个列表，避免可变默认值在实例间共享。
    detections: list[Detection] = field(default_factory=list)
    timing: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """构造后规范化：尺寸转 int 并校验为正，detections 统一转 list。

        异常：宽或高 <= 0 时抛 ``ValueError``（说明图像读取失败或元数据错误）。
        """
        # YAML/JSON 里尺寸可能写成字符串，这里统一转 int。
        self.width = int(self.width)
        self.height = int(self.height)
        # 非正尺寸无法定义坐标系，直接拒绝。
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"invalid image size {self.width}x{self.height}")
        # 允许调用方传 tuple/生成器，统一成 list 以便后续排序与追加。
        if not isinstance(self.detections, list):
            self.detections = list(self.detections)

    @property
    def count(self) -> int:
        """本图检测框数量。"""
        return len(self.detections)

    def class_counts(self) -> dict[str, int]:
        """按类别名统计框数，保持 0-9 固定顺序且保留 0 值。

        返回：
            ``{类别名: 数量}``，一定包含全部 10 个类别键（没检测到的为 0），
            这样下游画表/画图不用再补键。

        副作用：无（每次新建 dict，不缓存）。
        """
        # 先用固定类别表初始化 0，保证输出顺序与 CLASS_NAMES 一致。
        counts = {name: 0 for name in CLASS_NAMES}
        for det in self.detections:
            # 用模型给的 class_name 计数；遇到表外名字（理论上不该有）也累加而不是崩溃。
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts

    def sorted_detections(self) -> list[Detection]:
        """按置信度从高到低排序（相同置信度保持原有相对顺序）。

        返回：新的列表，不修改 ``self.detections`` 的顺序。
        """
        # sorted 是稳定排序，且返回新列表，因此不会改动内部状态。
        return sorted(self.detections, key=lambda d: d.confidence, reverse=True)

    def to_dict(self) -> dict[str, Any]:
        """导出成 JSON 安全 dict（含检测框个数与逐框明细）。

        返回：
            image_id / source / width / height / num_detections /
            detections / timing 七个键；timing 的值强制转成 float。
        """
        return {
            "image_id": self.image_id,
            "source": self.source,
            "width": self.width,
            "height": self.height,
            # 冗余一列数量，便于快速读表而不用遍历 detections。
            "num_detections": self.count,
            "detections": [d.to_dict() for d in self.detections],
            "timing": {k: float(v) for k, v in self.timing.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PredictionResult":
        """从 :meth:`to_dict` 的 dict 还原 :class:`PredictionResult`。

        参数：
            data: 预测结果映射；source 缺失时用空串，detections/timing 缺失时为空。

        返回：
            新的 PredictionResult 实例（会重新校验尺寸与每个检测框）。

        异常：
            KeyError: 缺 image_id/width/height；ValueError: 尺寸或框非法。
        """
        return cls(
            image_id=str(data["image_id"]),
            # source 用 get 兜底：老版本导出的 JSON 可能没有该字段。
            source=str(data.get("source", "")),
            width=int(data["width"]),
            height=int(data["height"]),
            # 逐框反序列化；缺省为空列表。
            detections=[Detection.from_dict(d) for d in data.get("detections", [])],
            # timing 可能显式写成 null，用 or {} 归一成空 dict 再转 float。
            timing={str(k): float(v) for k, v in (data.get("timing") or {}).items()},
        )


@dataclass(frozen=True)
class InferenceOptions:
    """显式推理参数，桌面端、CLI ``predict``、基准测试都从这里取值。

    设计目的：让所有调用路径共用同一组参数，避免某条路径悄悄落回 Ultralytics
    的内置默认值，导致“同样的模型、不同的阈值”这种不可复现问题。

    参数：
        imgsz: 推理输入边长，必须是 32 的正整数倍（YOLO 下采样步长要求）。
        conf: 置信度阈值，闭区间 [0, 1]。
        iou: NMS 的 IoU 阈值，半开区间 (0, 1]（0 会让 NMS 失去意义）。
        max_det: 单图最多保留的框数，>= 1。
        device: 设备串（"cpu" / "0" / "cuda:0" / "mps"）。
        half: 是否用 FP16 推理（仅 CUDA 有意义）。
        verbose: 是否输出详细日志（不传给 Ultralytics，仅本地记录用）。

    异常：参数越界由 ``__post_init__`` 抛 ``ValueError``。
    """

    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.70
    max_det: int = 300
    device: str = "cpu"
    half: bool = False
    verbose: bool = False

    def __post_init__(self) -> None:
        """参数自检：范围与取值约束不合法即抛 ``ValueError``。

        ``verbose`` 不参与校验——它只是日志开关，不影响数值语义。
        """
        # imgsz 需为 32 的倍数：YOLO 主干共 5 次 stride=2 下采样，最小步长 32。
        if int(self.imgsz) <= 0 or int(self.imgsz) % 32 != 0:
            raise ValueError(f"imgsz must be a positive multiple of 32, got {self.imgsz}")
        # conf 取闭区间 [0, 1]：0 允许（全保留），1 表示只留满分框。
        if not (0.0 <= float(self.conf) <= 1.0):
            raise ValueError(f"conf must be within [0, 1], got {self.conf}")
        # iou 取半开区间 (0, 1]：0 会让 NMS 把所有框都判为重叠而失去筛选意义。
        if not (0.0 < float(self.iou) <= 1.0):
            raise ValueError(f"iou must be within (0, 1], got {self.iou}")
        # max_det 至少 1，否则等于“永远不要检测框”。
        if int(self.max_det) < 1:
            raise ValueError(f"max_det must be >= 1, got {self.max_det}")

    def to_ultralytics_kwargs(self) -> dict[str, Any]:
        """转成传给 ``model.predict`` / ``model.val`` 的关键字参数。

        返回：
            只含 Ultralytics 认识的 6 个键（imgsz/conf/iou/max_det/device/half）；
            显式排除 ``verbose``，避免把本地日志开关误传给上游库。

        注意：值都做了显式类型转换，防止 dataclass 被绕过构造后带进非预期类型。
        """
        return {
            "imgsz": int(self.imgsz),
            "conf": float(self.conf),
            "iou": float(self.iou),
            "max_det": int(self.max_det),
            "device": str(self.device),
            "half": bool(self.half),
        }

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        section: str = "predict",
        **overrides: Any,
    ) -> "InferenceOptions":
        """从 ``config[section]`` 构造参数，``overrides`` 中非 None 的项优先。

        参数：
            config: 完整配置 dict（``load_config`` 的产物）。
            section: 取哪个配置段，默认 ``"predict"``（CLI 推理命令即传 ``"predict"``）。
            **overrides: 命令行/调用方覆盖值；值为 None 表示“没传，用配置值”。

        返回：
            校验通过的 :class:`InferenceOptions`。

        异常：合并后参数越界时抛 ``ValueError``（来自 ``__post_init__``）。

        说明：``verbose`` 不在这里设置——它不属于配置项，由调用方显式传入。
        """
        # get(section) or {}：段缺失或为 null 时按空 dict 处理，再用下面的字面量默认值。
        block = dict(config.get(section) or {})
        values = {
            "imgsz": block.get("imgsz", 640),
            "conf": block.get("conf", 0.25),
            "iou": block.get("iou", 0.70),
            "max_det": block.get("max_det", 300),
            "device": block.get("device", "cpu"),
            "half": block.get("half", False),
        }
        # 只让“非 None”的覆盖生效，因此 argparse 的默认 None 不会覆盖掉配置文件。
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


@dataclass
class RunContext:
    """一个实验运行目录 ``outputs/<run_id>/`` 的路径句柄。

    这里只做“路径记账”；manifest 读写与阶段状态迁移放在 :mod:`uavdet.artifacts`
    （通过延迟 import 调用，避开循环依赖），这样本类可以保持在轻量模块里。

    参数：
        run_id: 运行标识（由 artifacts 在创建运行目录前用 validate_run_id 校验）。
        run_dir: 运行目录绝对路径。
        config: 已解析的完整配置（会被写进运行目录）。
        scope: ``formal`` 或 ``smoke``；为空时回落到 manifest 里记录的值。
        manifest: 已加载的 manifest 内容（新建运行时为空 dict）。

    副作用：``__post_init__`` 只做属性规范化，不创建目录（建目录见 :meth:`ensure_dirs`）。
    """

    run_id: str
    run_dir: Path
    config: dict[str, Any]
    scope: str = "formal"
    manifest: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """把 run_dir 规范成 Path，并确定最终生效的 scope。"""
        # 允许调用方传 str；统一转 Path 后各 property 才能用 / 拼接。
        self.run_dir = Path(self.run_dir)
        # scope 优先用显式值，其次读 manifest 记录（续跑旧运行时保持原 scope）。
        self.scope = str(self.scope or self.manifest.get("scope", "formal"))

    # -- 标准子目录 --------------------------------------------------------
    @property
    def audit_dir(self) -> Path:
        """数据集审计产物目录 ``<run>/audit``。"""
        return self.run_dir / "audit"

    @property
    def train_dir(self) -> Path:
        """训练产物目录 ``<run>/train``。"""
        return self.run_dir / "train"

    @property
    def evaluation_dir(self) -> Path:
        """验证/指标产物目录 ``<run>/evaluation``。"""
        return self.run_dir / "evaluation"

    @property
    def benchmark_dir(self) -> Path:
        """速度基准产物目录 ``<run>/benchmark``。"""
        return self.run_dir / "benchmark"

    @property
    def logs_dir(self) -> Path:
        """日志目录 ``<run>/logs``（事件流 events.jsonl 等）。"""
        return self.run_dir / "logs"

    def figures_dir(self, figure_tag: str = "v1") -> Path:
        """插图目录 ``<run>/figures/<tag>``。

        参数：
            figure_tag: 图表版本标签（配置项 ``figures.tag``，如 ``v1`` / ``smoke``），
                用于同一运行下并存多套不同风格的图而不互相覆盖。
        """
        # 每次调用即时拼接（不是 property），因为 tag 是参数。
        return self.run_dir / "figures" / str(figure_tag)

    # -- 文件 --------------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        """运行清单 ``manifest.json``：阶段状态、摘要与事件流。"""
        return self.run_dir / "manifest.json"

    @property
    def environment_path(self) -> Path:
        """环境快照 ``environment.json``：Python/库版本与设备信息。"""
        return self.run_dir / "environment.json"

    @property
    def resolved_config_path(self) -> Path:
        """已解析配置 ``config_resolved.yaml``：所有路径都已是绝对路径。"""
        return self.run_dir / "config_resolved.yaml"

    # -- 辅助方法 ----------------------------------------------------------
    def ensure_dirs(self) -> None:
        """幂等地创建运行目录及其五个标准子目录。

        副作用：在文件系统上创建目录（``parents=True`` 允许逐级创建，
        ``exist_ok=True`` 使重复调用安全）。不创建 ``figures/``，因为它按 tag 分目录。
        """
        for path in (
            self.run_dir,
            self.audit_dir,
            self.train_dir,
            self.evaluation_dir,
            self.benchmark_dir,
            self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def stage_status(self, stage: str) -> str:
        """读取某阶段的当前状态字符串。

        参数：
            stage: 阶段名（应在 ``STAGE_NAMES`` 内）。

        返回：
            状态字符串；manifest 里没有该阶段时返回 ``pending``（视为未开始）。
        """
        # 逐层 or {} 兜底，容忍 manifest 结构不完整（旧运行、手工编辑过的文件）。
        stage_block = (self.manifest.get("stages") or {}).get(stage) or {}
        return str(stage_block.get("status", STAGE_STATUS_PENDING))

    def stage_block(self, stage: str) -> dict[str, Any]:
        """取某阶段的状态块副本（含 status/attempts/时间戳/summary 等）。

        返回的是浅拷贝：调用方可以自由修改而不影响 manifest，除非再写回。
        """
        # dict(...) 复制一层，避免调用方无意间改到内部 dict。
        return dict((self.manifest.get("stages") or {}).get(stage) or {})

    def stage_complete(self, stage: str) -> bool:
        """该阶段是否已完成（状态等于 ``complete``）。

        用途：决定是否可以复用已有产物，或触发“重复运行已完成阶段”的报错。
        """
        return self.stage_status(stage) == STAGE_STATUS_COMPLETE

    def rel(self, path: str | Path) -> str:
        """把路径表示成相对 run_dir 的形式（posix 分隔符），便于写进 JSON。

        参数：
            path: 任意路径（绝对或相对）。

        返回：
            在 run_dir 之内时返回相对路径（如 ``train/weights/best.pt``）；
            不在其内或解析失败时退化为原路径的 posix 字符串。

        异常：无——捕获 ``ValueError``/``OSError`` 后走退化分支。
        """
        candidate = Path(path)
        try:
            # resolve() 归一化（展开符号链接/相对路径），relative_to 求相对位置。
            return candidate.resolve().relative_to(self.run_dir.resolve()).as_posix()
        except (ValueError, OSError):
            # ValueError = 不在 run_dir 内；OSError = 路径不可解析（如断链）。
            return candidate.as_posix()

    # 阶段迁移委托给 artifacts，避免 types <-> artifacts 的循环 import。
    def begin_stage(self, stage: str, allow_repeat: bool = False) -> dict[str, Any]:
        """标记阶段开始，返回更新后的阶段状态块。

        参数：
            stage: 阶段名。
            allow_repeat: 为 True 时允许重跑已完成的阶段（默认拒绝，保护既有产物）。

        异常：
            :class:`uavdet.types.RunError` —— 阶段名非法，或该阶段已完成且未允许重跑。

        说明：若 manifest 里残留上次崩溃留下的 ``running``，会先被记为
        ``interrupted`` 再开始新一次尝试。

        副作用：写 manifest 与事件日志（由 artifacts 完成）。
        """
        # 函数内 import：模块顶层 import artifacts 会形成循环依赖。
        from . import artifacts

        return artifacts.begin_stage(self, stage, allow_repeat=allow_repeat)

    def complete_stage(self, stage: str, **summary: Any) -> dict[str, Any]:
        """标记阶段成功完成，并把 ``summary`` 摘要写进状态块。

        参数：
            stage: 阶段名。
            **summary: 阶段摘要（样本数、指标路径等），会被转成 JSON 友好的值。

        异常：
            RunError: 阶段名非法；或当前状态不是 ``running``/``pending``
                （失败/中断/跳过/已完成都不能被直接读成完成）。

        副作用：写 manifest 与事件日志。
        """
        from . import artifacts

        return artifacts.complete_stage(self, stage, **summary)

    def fail_stage(self, stage: str, error: str) -> dict[str, Any]:
        """标记阶段失败并记录错误文本。

        参数：
            stage: 阶段名。
            error: 面向用户的错误描述（通常来自捕获到的异常消息）。

        异常：RunError —— 阶段名非法。

        副作用：写 manifest 与事件日志；不删除已产出的中间文件。
        """
        from . import artifacts

        return artifacts.fail_stage(self, stage, error)

    def interrupt_stage(self, stage: str, error: str) -> dict[str, Any]:
        """标记阶段被中断（如 Ctrl-C / SIGTERM），记录原因。

        参数：
            stage: 阶段名。
            error: 中断原因（存进状态块的 ``error`` 字段）。

        异常：RunError —— 阶段名非法。

        与 fail 区分：interrupted 表示“没跑完但不是逻辑失败”，下次可直接重试。

        副作用：写 manifest 与事件日志。
        """
        from . import artifacts

        return artifacts.interrupt_stage(self, stage, error)


def load_vocab(names: Sequence[str]) -> tuple[str, ...]:
    """校验并冻结类别名序列（用于配置层面的自检）。

    参数：
        names: 类别名序列（list/tuple 等）。

    返回：
        由字符串组成、长度恰为 :data:`NUM_CLASSES` 的元组（不可变）。

    异常：
        ConfigError: 数量不等于 10 时抛出（错误信息里指明是 ``data.class_names``）。

    注意：只校验数量，不校验顺序；顺序校验在 :mod:`uavdet.config` 的
    ``names`` 类型分支里完成（那里会与 ``CLASS_NAMES`` 逐项比对）。
    """
    # 逐项 str() 化，容忍非字符串输入，并冻结成 tuple 防止被下游修改。
    names = tuple(str(n) for n in names)
    if len(names) != NUM_CLASSES:
        raise ConfigError(
            f"data.class_names must contain exactly {NUM_CLASSES} names, got {len(names)}"
        )
    return names


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """计算两个 ``(x1, y1, x2, y2)`` 框的交并比 IoU。

    参数：
        a, b: 至少含 4 个数的序列；坐标单位任意但必须一致（本项目为像素）。
            函数内部只取前 4 个元素。

    返回：
        IoU ∈ [0, 1]；两框不相交或并集为 0 时返回 0.0。

    用途：评测阶段做预测框与真值框的 1-1 匹配（阈值通常 0.5）。

    异常：元素少于 4 个时 Python 解包会抛 ``ValueError``；不可转 float 时抛
    ``TypeError``/``ValueError``。

    副作用：无。
    """
    # 显式 float 化，避免 numpy 标量泄漏到后续比较/返回类型里。
    ax1, ay1, ax2, ay2 = (float(v) for v in a[:4])
    bx1, by1, bx2, by2 = (float(v) for v in b[:4])
    # 交集矩形：左/上取 max，右/下取 min。
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    # 用 max(0, ...) 把“无交集”时的负宽度/高度夹到 0。
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    # 快速路径：完全没有重叠，直接返回 0（同时避免下面出现 0/0）。
    if inter <= 0.0:
        return 0.0
    # 两个框各自面积也做 max(0, ...)，防止传入退化框时出现负面积。
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    # 并集 = 两框面积之和 - 交集（容斥）。两退化框完全重合时 union 可能为 0。
    union = area_a + area_b - inter
    # union 为 0 时按“无重叠”处理，避免除零异常。
    return float(inter / union) if union > 0 else 0.0


def iter_chunks(items: Iterable[Any], size: int) -> Iterable[list[Any]]:
    """把可迭代对象切成每块最多 ``size`` 个元素的列表，逐块产出。

    参数：
        items: 任意可迭代对象（可以是一次性生成器）。
        size: 每块最大长度；应为正数。

    返回：
        生成器，逐次产出 list；最后一块可能不足 ``size``。

    注意：
    * 本函数是惰性的，调用时不消费 ``items``；
    * ``size <= 0`` 未做防御：此时每放入一个元素 ``len(chunk) >= size`` 就成立，
      等价于逐个产出（调用方应保证传入正数）。

    副作用：无。
    """
    chunk: list[Any] = []
    for item in items:
        chunk.append(item)
        # 攒满一块就产出并重置；用 >= 而非 ==，避免 size 被传成 0/负数时攒不满。
        if len(chunk) >= size:
            yield chunk
            chunk = []
    # 收尾：最后不足一块的残余也要产出（生成器可能在任意位置耗尽）。
    if chunk:
        yield chunk
