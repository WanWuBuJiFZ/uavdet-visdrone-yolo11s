"""严格的 YAML 配置加载：路径解析、schema 校验、命令行覆盖与协议指纹。

职责：
* 读取 YAML（支持 ``extends:`` 递归继承），按 schema 逐键校验；
* 把所有相对路径解析成绝对路径（写入运行目录后可原位复现）；
* 应用命令行覆盖（优先级：命令行 > 配置文件 > 代码默认值）；
* 计算两种指纹（config / protocol），供运行目录做“同一实验”判定。

关键概念 —— 路径解析规则（设计规范 §3）：
* ``project.root`` 相对 **配置文件自身所在目录** 解析；
* 其余相对路径（output_root / data.root / init_weights 等）相对 **解析后的**
  ``project.root`` 解析；
* cwd 不参与上述解析；唯一例外是用相对路径指定配置文件本身时，cwd 决定了
  该路径指向哪个文件。

关键概念 —— 优先级与严格性：
* 优先级 = 命令行覆盖 > 配置文件 > 代码默认值（``DEFAULTS``）；
* 未知或拼错的键是**硬错误**，绝不静默忽略：配置写错一个字就应立刻失败，
  而不是悄悄用默认值跑完 300 个 epoch 才发现方法不对；
* 解析后的完整配置会被写进运行目录，因此换一台机器也能重建完全相同的路径。

关键概念 —— 两种摘要（digest）：
* ``config_digest``：解析后配置的 SHA256（忽略加载时间戳）。路径/设备变了它就变；
* ``protocol_digest``：只覆盖“训练协议”（batch/epochs/lr/数据/类别顺序等）。
  换机器导致 device/workers/权重路径变化时它应保持不变，从而允许续跑；
  而改了 batch 或 lr 就是个新实验，必须换新的 run_id。

输入 / 输出：输入 YAML 路径 + 覆盖映射；输出普通 dict（含绝对路径与 ``meta`` 块）。

与其他模块的关系：:mod:`uavdet.cli` 用它加载配置并把 argparse 参数变成覆盖项；
:mod:`uavdet.artifacts` 用两个摘要判定“能否复用运行目录”；:mod:`uavdet.types`
提供 ``CLASS_NAMES`` / ``NUM_CLASSES`` / ``ConfigError``。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from .types import CLASS_NAMES, ConfigError, NUM_CLASSES

__all__ = [
    "load_config",
    "load_config_data",
    "validate_run_id",
    "config_digest",
    "protocol_digest",
    "training_protocol",
    "write_resolved_config",
    "parse_override",
    "parse_overrides",
    "apply_overrides",
    "default_config_path",
    "DEFAULTS",
    "CONFIG_SECTIONS",
]

# 配置文件的七个“业务段”；顶层只允许这些段 + scope + 保留的 meta。
CONFIG_SECTIONS: tuple[str, ...] = (
    "project",
    "data",
    "train",
    "eval",
    "predict",
    "benchmark",
    "figures",
)

# 写入解析后配置的元数据块（只读、保留）：用户不能在 YAML 里手写它，
# 否则就可以伪造 loaded_at / config_chain，破坏审计链。
RESERVED_TOP_LEVEL: tuple[str, ...] = ("meta",)

# run_id 会直接变成目录名 outputs/<run_id>/，所以只允许安全字符：
# 禁掉 "/"、"\"、".."、空格与点号，从根本上阻断路径穿越（如 "../escape"）。
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# 设备串的白名单：cpu / mps / 单个或多个设备号（"0"、"0,1"）/ cuda / cuda:N。
# 严格匹配是为了在配置阶段就拒绝 "gpu"、"tpu"、"cuda:" 这类笔误，
# 而不是等到训练启动时才由 torch 报晦涩的错误。大小写不敏感。
_DEVICE_PATTERN = re.compile(r"^(cpu|mps|(cuda:?)?\d+(,\d+)*|cuda)$", re.IGNORECASE)


class _Spec:
    """schema 中的一条规则：Python 类型 + 默认值 + 可选的额外校验器/枚举。

    字段：
        kind: 类型标签（``str``/``int``/``float``/``bool``/``names``/
            ``str_list``/``formats``），由 ``_normalise_value`` 解释。
        default: 代码默认值；``DEFAULTS`` 由它深拷贝生成。
        check: 可选校验函数，返回 None 表示通过，返回字符串表示错误原因。
        choices: 可选枚举，值必须在其中（如 optimizer、label_repair）。

    ``__slots__`` 让实例更省内存、并禁止运行时动态加属性。
    """

    __slots__ = ("kind", "default", "check", "choices")

    def __init__(self, kind: str, default: Any, check=None, choices: Sequence[Any] | None = None):
        """保存字段的类型名、默认值、校验器与可选值（冰冻成 tuple）。"""
        self.kind = kind
        self.default = default
        self.check = check
        # 冻结成 tuple：既防篡改，也让错误信息里的 list(...) 展示稳定。
        self.choices = tuple(choices) if choices else None


def _between(low: float, high: float | None = None, *, allow_low: bool = True):
    """生成一个区间校验器（闭包），返回 ``check(value) -> str | None``。

    参数：
        low: 下界。
        high: 上界（含）；None 表示无上界。
        allow_low: True 时下界可取等号（``>= low``），
            False 时要求严格大于（``> low``）——用于 lr0 / iou 这类不能为 0 的参数。

    返回：把违规原因写成字符串的校验函数，通过时返回 None。

    副作用：无（闭包只捕获参数）。
    """

    def check(value: float) -> str | None:
        """校验单个数值；通过返回 None，违规返回原因字符串。"""
        # 严格下界：等于 low 也算错（例如 iou=0 会让 NMS 失去意义）。
        if not allow_low and value <= low:
            return f"must be > {low}, got {value}"
        # 非严格下界：允许等于 low。
        if allow_low and value < low:
            return f"must be >= {low}, got {value}"
        # 上界是含等号的（<= high），例如概率类参数不能超过 1。
        if high is not None and value > high:
            return f"must be <= {high}, got {value}"
        return None

    return check


def _positive(value):
    """要求整数 >= 1（批大小、轮数、图片数等）；返回错误串或 None。"""
    return None if value >= 1 else f"must be >= 1, got {value}"


def _non_negative(value):
    """要求整数 >= 0（workers、seed、close_mosaic 等）；返回错误串或 None。"""
    return None if value >= 0 else f"must be >= 0, got {value}"


def _img_size(value):
    """校验推理/训练输入边长：必须为正，且是 32 的整数倍。

    为什么是 32：YOLO 共 5 次 stride=2 下采样，最细特征图步长即 32；
    非 32 倍数会在 letterbox/特征对齐时被静默改写，导致尺寸与记录不一致。
    """
    if value <= 0:
        return f"must be positive, got {value}"
    # 取模不为 0 说明尺寸会被网络下采样“除不尽”，直接拒绝。
    if value % 32 != 0:
        return f"must be a multiple of 32 (YOLO stride), got {value}"
    return None


def _device(value: str):
    """校验设备串是否匹配白名单（cpu|mps|0|0,1|cuda|cuda:0）。"""
    # 空串与正则不匹配都拒绝；!r 让错误信息能看出原始写法（含大小写）。
    if not value or not _DEVICE_PATTERN.match(str(value)):
        return f"not a device string (expected cpu|mps|0|0,1|cuda:0), got {value!r}"
    return None


# schema 主体：每个段 -> {键: _Spec}。不在表里的键会被判为“未知键”并报错。
_SCHEMA: dict[str, dict[str, _Spec]] = {
    "project": {
        # 项目名只用于报告标题/运行清单，不参与路径解析。
        "name": _Spec("str", "uavdet-visdrone-yolo11s"),
        # root 相对配置文件解析，默认 ".." 即 Project/uav_detection_rebuild。
        "root": _Spec("str", ".."),
        # 以下三个目录均相对 root 解析（见 _finalise 的路径解析段）。
        "output_root": _Spec("str", "outputs"),
        "workspace_root": _Spec("str", "workspace"),
        "app_data_root": _Spec("str", "app_data"),
    },
    "data": {
        # 数据集根目录（相对 project.root）。
        "root": _Spec("str", "dataset_visdrone"),
        "train_split": _Spec("str", "train"),
        "val_split": _Spec("str", "val"),
        # 期望图片数：用来发现“数据集被截断/混入别的研究子集”的问题。
        # 6471/548 是 VisDrone2019-DET 官方 train/val 的图片数量。
        "expected_train_images": _Spec("int", 6471, _positive),
        "expected_val_images": _Spec("int", 548, _positive),
        # 审计时是否逐张解码验证（能发现损坏图片，代价是耗时）。
        "verify_image_decode": _Spec("bool", True),
        # 只实现 copy 模式：把输入复制进 workspace 视图，绝不修改原始数据。
        "view_mode": _Spec("str", "copy", choices=("copy",)),
        # 标签修复策略：strict=任何坏行都阻断；drop_degenerate_boxes=仅丢弃零面积框。
        "label_repair": _Spec("str", "strict",
                              choices=("strict", "drop_degenerate_boxes")),
        # 类别表默认取全局固定顺序；校验时还会要求与 CLASS_NAMES 完全一致。
        "class_names": _Spec("names", list(CLASS_NAMES)),
        # smoke 运行只取固定数量的图片，保证几分钟内跑完整流程。
        "smoke_train_images": _Spec("int", 20, _positive),
        "smoke_val_images": _Spec("int", 10, _positive),
    },
    "train": {
        # 起始权重（相对 project.root 解析）。
        "init_weights": _Spec("str", "weights/yolo11s.pt"),
        # 默认拒绝用已训练过的 best.pt/last.pt 作 COCO 起点，保证实验可解释。
        "allow_trained_init": _Spec("bool", False),
        "epochs": _Spec("int", 300, _positive),
        # 训练输入尺寸，必须是 32 的倍数（YOLO stride）。
        "imgsz": _Spec("int", 640, _img_size),
        "batch": _Spec("int", 16, _positive),
        # workers=0 表示在主进程加载数据，便于在受限环境复现。
        "workers": _Spec("int", 4, _non_negative),
        "device": _Spec("str", "cpu", _device),
        # optimizer 允许 auto：Ultralytics 会自行选择。
        "optimizer": _Spec("str", "SGD", choices=("SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp", "auto")),
        # lr0 必须严格大于 0（等于 0 等于不训练）。
        "lr0": _Spec("float", 0.01, _between(0.0, None, allow_low=False)),
        # lrf 是最终学习率相对 lr0 的比例，取值 [0, 1]。
        "lrf": _Spec("float", 0.01, _between(0.0, 1.0)),
        "momentum": _Spec("float", 0.937, _between(0.0, 1.0)),
        # L2 正则系数，>= 0 即可（0 表示关闭）。
        "weight_decay": _Spec("float", 0.0005, _between(0.0)),
        # warmup 轮数，允许非整数（按轮的比例插值）。
        "warmup_epochs": _Spec("float", 3.0, _between(0.0)),
        "cos_lr": _Spec("bool", False),
        "seed": _Spec("int", 0, _non_negative),
        "deterministic": _Spec("bool", True),
        "amp": _Spec("bool", True),
        # 数据增强强度，全部是概率/比例，约束在 [0, 1]。
        "mosaic": _Spec("float", 1.0, _between(0.0, 1.0)),
        # 最后 N 轮关闭 mosaic，让模型适应真实分布；0 表示全程开启。
        "close_mosaic": _Spec("int", 10, _non_negative),
        "hsv_h": _Spec("float", 0.015, _between(0.0, 1.0)),
        "hsv_s": _Spec("float", 0.7, _between(0.0, 1.0)),
        "hsv_v": _Spec("float", 0.4, _between(0.0, 1.0)),
        "translate": _Spec("float", 0.1, _between(0.0, 1.0)),
        "scale": _Spec("float", 0.5, _between(0.0, 1.0)),
        "fliplr": _Spec("float", 0.5, _between(0.0, 1.0)),
        "flipud": _Spec("float", 0.0, _between(0.0, 1.0)),
        "mixup": _Spec("float", 0.0, _between(0.0, 1.0)),
        "copy_paste": _Spec("float", 0.0, _between(0.0, 1.0)),
        "multi_scale": _Spec("bool", False),
        # early-stopping 耐心值；0 表示禁用早停。
        "patience": _Spec("int", 0, _non_negative),
        "plots": _Spec("bool", True),
        # -1 表示不按周期保存中间权重（只保留 best/last）。允许负值，故无校验器。
        "save_period": _Spec("int", -1),
    },
    "eval": {
        # 在 val 还是 test 划分上评估。
        "split": _Spec("str", "val", choices=("val", "test")),
        "imgsz": _Spec("int", 640, _img_size),
        "batch": _Spec("int", 1, _positive),
        # 评测用的低阈值：0.001 是 YOLO val 的惯例，让 PR 曲线覆盖全范围。
        "conf": _Spec("float", 0.001, _between(0.0, 1.0)),
        # NMS 的 IoU 阈值必须严格大于 0。
        "iou": _Spec("float", 0.70, _between(0.0, 1.0, allow_low=False)),
        "max_det": _Spec("int", 300, _positive),
        "device": _Spec("str", "cpu", _device),
        "plots": _Spec("bool", True),
        # 案例图（case panel）单独用更高的展示阈值，避免图上框太密。
        "case_conf": _Spec("float", 0.25, _between(0.0, 1.0)),
        "case_iou": _Spec("float", 0.50, _between(0.0, 1.0, allow_low=False)),
        "max_cases": _Spec("int", 6, _positive),
        # 用户可显式指定进案例面板的 image id（计划 02 §2：
        # “支持用户显式指定 image_id”）。为空表示完全自动挑选。
        "case_images": _Spec("str_list", []),
    },
    "predict": {
        "imgsz": _Spec("int", 640, _img_size),
        # 推理用展示阈值 0.25，比评测的 0.001 更接近实际看图习惯。
        "conf": _Spec("float", 0.25, _between(0.0, 1.0)),
        "iou": _Spec("float", 0.70, _between(0.0, 1.0, allow_low=False)),
        "max_det": _Spec("int", 300, _positive),
        "device": _Spec("str", "cpu", _device),
        # FP16 只在 CUDA 上有意义；CPU 上应保持 False。
        "half": _Spec("bool", False),
    },
    "benchmark": {
        # 基准测速取多少张图、预热多少次、正式重复几轮。
        "num_images": _Spec("int", 100, _positive),
        "warmup": _Spec("int", 5, _non_negative),
        "repeats": _Spec("int", 3, _positive),
        "batch": _Spec("int", 1, _positive),
        "half": _Spec("bool", False),
        # 固定采样种子，保证不同版本之间的图片子集一致、可比。
        "seed": _Spec("int", 0, _non_negative),
        "imgsz": _Spec("int", 640, _img_size),
        "conf": _Spec("float", 0.25, _between(0.0, 1.0)),
        "iou": _Spec("float", 0.70, _between(0.0, 1.0, allow_low=False)),
        "max_det": _Spec("int", 300, _positive),
        "device": _Spec("str", "cpu", _device),
    },
    "figures": {
        # 插图默认 300 dpi（印刷/报告级分辨率），同时导出三种格式。
        "dpi": _Spec("int", 300, _positive),
        "formats": _Spec("formats", ["png", "pdf", "svg"]),
        # 图宽（英寸）；下限 2 英寸，过窄的图在多面板排版里图例会挤在一起。
        "figure_width": _Spec("float", 7.0, _between(2.0)),
        # "auto" 表示按绘图模块的候选列表挑第一个已安装字体（兜底 DejaVu Sans）。
        "font_family": _Spec("str", "auto"),
        # 图表版本标签，用于同一运行下并存多套图（figures/<tag>/）。
        "tag": _Spec("str", "v1"),
    },
}

#: 只读的代码默认配置（每次深拷贝，绝不原地修改）。
DEFAULTS: dict[str, Any] = {
    section: {key: copy.deepcopy(spec.default) for key, spec in keys.items()}
    for section, keys in _SCHEMA.items()
}
# scope 是顶层标量（不属于任何段），缺省视为正式实验。
DEFAULTS["scope"] = "formal"

# 合法 scope：smoke=几分钟跑通的缩水流程；formal=可写进报告的真实协议。
_SCOPE_VALUES = ("formal", "smoke")
# 插图允许的导出格式（小写）。
_FORMATS_ALLOWED = ("png", "pdf", "svg")

# 训练协议指纹**不包含**的键：这些值在不同机器上续跑时合法地会变，
# 若把它们算进指纹，换台机器续跑就会被误判成“换了实验”而拒绝复用运行目录。
_PROTOCOL_EXCLUDED_TRAIN = ("device", "workers", "init_weights", "plots", "save_period")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def validate_run_id(run_id: str) -> str:
    """校验并返回 run_id；只接受 ``[A-Za-z0-9_-]{1,64}``。

    为什么这么严：run_id 会被直接拼成 ``outputs/<run_id>`` 目录名。如果允许
    ``/`` 或 ``..``，配置/命令行的笔误（甚至恶意输入）就能把产物写到运行目录
    之外，因此在这里用白名单正则一次性堵住路径分隔符与上跳。

    参数：
        run_id: 待校验的运行标识。

    返回：
        原样返回校验通过的字符串（便于链式调用）。

    异常：
        ConfigError: 非字符串、为空、超过 64 字符，或含不允许的字符。
    """
    # 先判类型（非 str 时正则 .match 会抛 TypeError，这里要给出可读错误）。
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.match(run_id):
        raise ConfigError(
            f"invalid run_id {run_id!r}: only letters, digits, '_' and '-' are allowed "
            "(1-64 characters, no path separators, no '..')"
        )
    return run_id


def _resolve_path(base: Path, value: str | os.PathLike[str]) -> Path:
    """把配置里的路径值解析成绝对路径。

    规则：先展开 ``~``；相对路径以 ``base`` 为基准拼接；最后 ``resolve()``
    归一化（消除 ``..``、解析符号链接），保证同一物理位置只有一种字符串写法，
    这样摘要稳定、日志里也不会出现两种“不同的”路径。

    参数：
        base: 相对路径的基准目录（project.root 或配置文件目录）。
        value: 配置里的原始路径字符串。

    返回：绝对 Path。
    """
    # expanduser 处理 "~/data" 这类写法；Path 化后才能判绝对/相对。
    candidate = Path(os.path.expanduser(str(value)))
    if not candidate.is_absolute():
        # 相对路径一律相对 base —— 不额外借用 cwd，保证同一 base 下结果一致。
        candidate = base / candidate
    # resolve() 做 normalize + 符号链接解析，得到唯一规范路径。
    return candidate.resolve()


def _normalise_value(spec: _Spec, key: str, value: Any, where: str) -> Any:
    """按 schema 的类型标签校验并转换一个配置值。

    参数：
        spec: 该键的规则（kind 决定走哪个分支）。
        key: 键名（只用于拼错误信息）。
        value: 用户给的值（可能来自 YAML，也可能来自命令行覆盖）。
        where: 所属段名（错误信息前缀）。

    返回：转换后的值（str/int/float/bool/list）。

    异常：
        ConfigError: 类型不符、类别表长度/顺序不对、格式非法等。

    设计说明：``int``/``float`` 分支显式排除 ``bool`` —— 因为 Python 里
    ``True`` 是 ``int`` 的实例，若不排除，``epochs: true`` 会被静默当成 1。
    """
    kind = spec.kind
    if kind == "str":
        # 不对字符串做 strip：路径/名称里的空格是用户自己的选择。
        if not isinstance(value, str):
            raise ConfigError(f"{where}.{key} must be a string, got {type(value).__name__}")
        return value
    if kind == "int":
        # 先排除 bool，再判 int：YAML 的 true/false 不能被当成 1/0。
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}.{key} must be an integer, got {value!r}")
        return int(value)
    if kind == "float":
        # 允许 int 自动扩成 float（YAML 里写 1 就是整数），但同样排除 bool。
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}.{key} must be a number, got {value!r}")
        return float(value)
    if kind == "bool":
        # 只接受真正的布尔；"true"/1 这类不做隐式转换，避免歧义。
        if not isinstance(value, bool):
            raise ConfigError(f"{where}.{key} must be true/false, got {value!r}")
        return bool(value)
    if kind == "names":
        # 类别表：数量必须正好 NUM_CLASSES，且顺序必须与全局 CLASS_NAMES 完全一致。
        # 顺序错了历史结果的 class id 含义就变了，所以这是硬错误而非警告。
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}.{key} must be a list of class names")
        names = [str(v) for v in value]
        # 长度先查：数量不对时，逐项比较报出的错误会很难读。
        if len(names) != NUM_CLASSES:
            raise ConfigError(f"{where}.{key} must have exactly {NUM_CLASSES} entries, got {len(names)}")
        # 再逐项比对顺序：等价于要求列表恰好等于 CLASS_NAMES。
        if tuple(names) != CLASS_NAMES:
            raise ConfigError(
                f"{where}.{key} must keep the VisDrone class order {list(CLASS_NAMES)}; "
                f"got {names}"
            )
        return names
    if kind == "str_list":
        # 字符串列表（如 eval.case_images）：元素逐项 str 化，不限制长度。
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}.{key} must be a list of strings")
        return [str(v) for v in value]
    if kind == "formats":
        # 导出格式：统一转小写；不去重（重复格式会被写两次，但这里是校验层）。
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}.{key} must be a list of formats")
        formats = [str(v).lower() for v in value]
        # 白名单外的格式（如 "jpg"）直接报错，避免绘图阶段才发现不支持。
        unknown = [f for f in formats if f not in _FORMATS_ALLOWED]
        if unknown:
            raise ConfigError(f"{where}.{key} supports {list(_FORMATS_ALLOWED)}, got {unknown}")
        # 空列表会让“导出插图”变成什么都不做，属于配置错误。
        if not formats:
            raise ConfigError(f"{where}.{key} must not be empty")
        return formats
    # 走到这里说明 _SCHEMA 里写了不认识的 kind（内部 bug，不是用户输入问题）。
    raise ConfigError(f"internal: unsupported schema kind {kind!r}")


def _validate_section_block(section: str, block: Any) -> dict[str, Any]:
    """校验配置里的一个段，返回“只含文件中显式给出”的已规范化键值。

    为什么只返回显式给出的键：调用方会先铺一层 ``DEFAULTS`` 再 update，
    这样“文件没写”和“文件写了等于默认值”在结果上一致，但未知键检查
    仍然只针对用户真的写下的键。

    参数：
        section: 段名（必须在 ``_SCHEMA`` 里）。
        block: 该段在 YAML 里的原始映射。

    返回：规范化后的 dict（可能为空）。

    异常：
        ConfigError: 段不是映射，或含未知键，或某个值未通过类型/枚举/校验器。
    """
    if not isinstance(block, Mapping):
        raise ConfigError(f"config section '{section}' must be a mapping")
    spec_map = _SCHEMA[section]
    # 未知键排序后一并报出：拼写错误（epoches vs epochs）必须立刻可见，
    # 所以这里不做“忽略未知键”的宽容处理。
    unknown = sorted(set(block) - set(spec_map))
    if unknown:
        raise ConfigError(
            f"unknown key(s) in section '{section}': {unknown}. "
            f"Allowed keys: {sorted(spec_map)}"
        )
    result: dict[str, Any] = {}
    # 按 schema 顺序遍历而不是按用户顺序，保证错误信息与结果顺序稳定。
    for key, spec in spec_map.items():
        if key not in block:
            continue
        value = _normalise_value(spec, key, block[key], section)
        # 枚举校验放在类型校验之后：先保证是同一种类型，才能可靠比较。
        if spec.choices is not None and value not in spec.choices:
            raise ConfigError(f"{section}.{key} must be one of {list(spec.choices)}, got {value!r}")
        # 额外校验器（区间/倍数/设备串等）返回错误串即失败。
        if spec.check is not None:
            problem = spec.check(value)
            if problem:
                raise ConfigError(f"{section}.{key} {problem}")
        result[key] = value
    return result


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """递归合并两个映射：``override`` 优先，嵌套 dict 逐层合并。

    用于 ``extends:`` 继承（子配置只写想改的键）以及默认值铺设。

    参数：
        base: 底层映射（不会被修改）。
        override: 覆盖层；标量直接替换，dict 递归合并。

    返回：全新的 dict（深拷贝，调用方修改不会影响输入）。

    副作用：无（不修改任何入参）。
    """
    # 先深拷贝 base，避免后续写入把调用方的 dict 改掉（别名 bug 常见来源）。
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        # 两边都是映射时才递归合并；否则整体替换（list 不做元素级合并）。
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    """读取并解析一个 YAML 文件，返回顶层映射。

    参数：
        path: YAML 路径。

    返回：dict；空文件（``None``）视为空 dict。

    异常：
        ConfigError: 文件不存在、YAML 语法错误，或顶层不是映射（如列表/标量）。

    副作用：只读文件。
    """
    if not path.exists():
        # 提前给出“文件不存在 + 具体路径”，比让 yaml 报底层 IO 错误更易定位。
        raise ConfigError(f"config file not found: {path}")
    try:
        # 用 safe_load：绝不执行 YAML 里的 Python 标签（安全 + 可预测）。
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - message path
        raise ConfigError(f"cannot parse YAML {path}: {exc}") from exc
    # 空文件返回 None；按“没有任何设置”处理，再由默认值兜底。
    if raw is None:
        raw = {}
    # 顶层必须是映射，否则后续按键访问会崩溃且错误信息难懂。
    if not isinstance(raw, Mapping):
        raise ConfigError(f"config file {path} must contain a YAML mapping")
    return dict(raw)


def _merge_extends(path: Path, seen: tuple[Path, ...] = ()) -> tuple[dict[str, Any], list[str]]:
    """加载配置并处理 ``extends:``（递归继承），同时返回加载链。

    参数：
        path: 当前配置文件路径。
        seen: 递归过程中已经访问过的路径元组，用于检测循环继承。

    返回：
        ``(合并后的原始 dict, 加载链)``。加载链从最底层基类到当前文件，
        会被写进 ``meta.config_chain``，便于审计“最终配置从哪几层叠出来”。

    异常：
        ConfigError: ``extends`` 成环、值不是非空字符串、文件不存在或 YAML 非法。

    副作用：只读文件。
    """
    # 先归一化路径：用 resolve() 后的路径比较，才能识别 "a.yaml" 与 "./a.yaml" 是同一文件。
    path = path.resolve()
    if path in seen:
        # 成环时把完整链条打印出来（a -> b -> a），方便一眼定位。
        chain = " -> ".join(str(p) for p in (*seen, path))
        raise ConfigError(f"circular 'extends' chain: {chain}")
    raw = _read_yaml(path)
    # pop 掉 extends：它只是继承指令，不能作为业务键残留（否则会被判未知键）。
    extends = raw.pop("extends", None)
    if extends is None:
        # 没有继承：这就是链条的根。
        return raw, [str(path)]
    # extends 必须是非空字符串；空串会让 base_path 变成目录本身，语义混乱。
    if not isinstance(extends, str) or not extends.strip():
        raise ConfigError(f"{path}: 'extends' must be a non-empty string path")
    # 父配置路径相对“当前配置文件所在目录”解析（不是 cwd）。
    base_path = (path.parent / extends).resolve()
    # 递归加载父配置；把当前 path 加进 seen 以检测环。
    base_raw, chain = _merge_extends(base_path, (*seen, path))
    # 父配置作底、当前文件作覆盖层，递归合并。
    merged = _deep_merge(base_raw, raw)
    return merged, [*chain, str(path)]


def _validate_scope(scope: Any) -> str:
    """校验 scope 只能是 formal 或 smoke，返回其字符串形式。

    异常：ConfigError（非法值）。
    """
    if scope not in _SCOPE_VALUES:
        raise ConfigError(f"scope must be one of {list(_SCOPE_VALUES)}, got {scope!r}")
    return str(scope)


def _finalise(raw: Mapping[str, Any], config_path: Path, chain: list[str]) -> dict[str, Any]:
    """把“原始合并结果”变成最终的完整配置：补默认值、校验、解析路径、写 meta。

    步骤：
    1. 顶层未知键与保留键检查；
    2. 逐段：默认值打底 + 校验用户值；
    3. 路径解析（project.root 相对配置文件，其余相对 root）；
    4. smoke 运行的合理性上限；
    5. 写入 meta（配置路径、继承链、加载时间、meta 格式版本）；
    6. 跨段一致性校验。

    参数：
        raw: ``_merge_extends`` 合并后的原始映射。
        config_path: 顶层配置文件的原始路径（用于解析路径与写 meta）。
        chain: 继承链（写进 meta）。

    返回：完整且已解析的配置 dict。

    异常：ConfigError（未知键、保留键、非法值、smoke 超限等）。

    副作用：无 I/O（只读时间戳）。
    """
    # 顶层只允许七个业务段 + scope + 保留的 meta；其余一律视为拼写错误。
    # 集合运算再排序，保证错误信息里键的顺序稳定可复现。
    unknown_top = sorted(set(raw) - set(_SCHEMA) - {"scope"} - set(RESERVED_TOP_LEVEL))
    if unknown_top:
        raise ConfigError(
            f"unknown top-level key(s): {unknown_top}. Allowed: "
            f"{sorted(set(_SCHEMA) | {'scope'})}"
        )
    # meta 由程序生成（含加载时间），用户手写会伪造审计信息，直接拒绝。
    if RESERVED_TOP_LEVEL and any(k in raw for k in RESERVED_TOP_LEVEL):
        raise ConfigError("the 'meta' block is reserved and cannot be set in a config file")

    config: dict[str, Any] = {}
    # scope 缺省取 DEFAULTS（formal）。
    scope = _validate_scope(raw.get("scope", DEFAULTS["scope"]))
    config["scope"] = scope
    for section in CONFIG_SECTIONS:
        # 先用代码默认值铺底（dict(DEFAULTS[...]) 复制一层，避免改到全局常量）。
        block = dict(DEFAULTS[section])
        # 再用“文件里显式给出的、已校验的”值覆盖；null 段按空 dict 处理。
        block.update(_validate_section_block(section, raw.get(section) or {}))
        config[section] = block

    # --- 路径解析 ---------------------------------------------------------
    # 基准目录是“配置文件所在目录”：这样无论从哪个 cwd 启动，root 的含义一致。
    base_dir = config_path.parent
    project_root = _resolve_path(base_dir, config["project"]["root"])
    # 把 root 写回成解析后的绝对路径，后续所有相对路径都以它为准。
    config["project"]["root"] = str(project_root)
    for key in ("output_root", "workspace_root", "app_data_root"):
        # 这三个目录相对 root（而非配置文件）解析。
        config["project"][key] = str(_resolve_path(project_root, config["project"][key]))
    # 数据集根与本轮起始权重同样相对 root 解析。
    config["data"]["root"] = str(_resolve_path(project_root, config["data"]["root"]))
    config["train"]["init_weights"] = str(_resolve_path(project_root, config["train"]["init_weights"]))

    # --- smoke / formal 合理性 --------------------------------------------
    if scope == "smoke":
        # smoke 只用于打通流程，绝不能被当成模型质量证据：
        # 限制轮数与批大小，防止有人用 smoke 跑出“看起来正式”的长训练。
        if config["train"]["epochs"] > 20 or config["train"]["batch"] > 8:
            raise ConfigError(
                "scope=smoke must stay a short run (epochs<=20, batch<=8); "
                "change scope to formal for the real protocol"
            )
    # meta 块：记录“这份配置从哪来、什么时候加载、meta 格式版本”。
    # schema=1 是这份 meta 自身的版本号，将来字段变更时用于兼容判断。
    config["meta"] = {
        "config_path": str(config_path.resolve()),
        "config_chain": chain,
        "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "schema": 1,
    }
    # 最后做跨段校验（需要同时看多个段的值）。
    _cross_validate(config)
    return config


def _cross_validate(config: Mapping[str, Any]) -> None:
    """执行需要同时看多个段的校验。

    目前两条：``close_mosaic <= epochs``（否则“最后 N 轮关 mosaic”永远不触发），
    以及 ``batch >= 1`` 的二次兜底（覆盖绕过 schema 直接改 dict 的路径）。

    异常：ConfigError。
    """
    if config["train"]["close_mosaic"] > config["train"]["epochs"]:
        raise ConfigError(
            "train.close_mosaic cannot exceed train.epochs "
            f"({config['train']['close_mosaic']} > {config['train']['epochs']})"
        )
    # schema 已用 _positive 校验过；这里再查一次作为防御，
    # 防住调用方绕过校验函数、直接改写 config dict 的情况。
    if config["train"]["batch"] < 1:
        raise ConfigError("train.batch must be >= 1")


def load_config_data(path: str | Path) -> dict[str, Any]:
    """读取（含 ``extends`` 继承）并校验配置，不应用任何覆盖。

    参数：
        path: 顶层 YAML 路径。

    返回：完整、已解析的配置 dict。

    异常：ConfigError（继承成环、未知键、非法值等）。

    副作用：只读配置文件。
    """
    # 注意这里保留“未 resolve 的原路径”：_finalise 用它的 parent 做相对路径基准，
    # 与用户实际传入的位置语义一致。
    config_path = Path(path)
    raw, chain = _merge_extends(config_path)
    return _finalise(raw, config_path, chain)


def apply_overrides(config: dict[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """在一份已校验配置上应用“点号键”覆盖，并重新解析路径。

    参数：
        config: ``load_config_data`` 的产物（不会被原地修改）。
        overrides: ``{"section.key": value}``（可额外含 ``"scope"``）。
            ``None`` 值会被跳过——这样 argparse 的默认 None 不会覆盖配置文件。

    返回：新的配置 dict（深拷贝后修改）。

    异常：
        ConfigError: 键格式不是 ``section.key``、段/键不存在，或新值未通过校验。

    副作用：无 I/O。
    """
    if not overrides:
        # 没有覆盖就原样返回，避免无意义的深拷贝。
        return config
    # 深拷贝：调用方通常还想保留“无覆盖”的原配置做对比/审计。
    config = copy.deepcopy(config)
    for dotted, value in overrides.items():
        # None 表示“命令行没传这个参数”，必须跳过而不是写成 null。
        if value is None:
            continue
        text = str(dotted)
        if text == "scope":
            # scope 是顶层标量，单独处理。
            config["scope"] = _validate_scope(value)
            continue
        parts = text.split(".")
        # 只支持一层点号（section.key）；更深的层级没有对应 schema。
        if len(parts) != 2:
            raise ConfigError(f"override key must be 'section.key' (or 'scope'), got {dotted!r}")
        section, key = parts
        # 覆盖键同样必须存在于 schema：不允许借覆盖项塞进新键。
        if section not in _SCHEMA or key not in _SCHEMA[section]:
            raise ConfigError(f"unknown override {dotted!r}")
        spec = _SCHEMA[section][key]
        config[section][key] = _normalise_value(spec, key, value, section)
        # 与文件加载路径一致：先枚举、再额外校验器，保证两种入口规则相同。
        if spec.choices is not None and config[section][key] not in spec.choices:
            raise ConfigError(f"{section}.{key} must be one of {list(spec.choices)}")
        if spec.check is not None:
            problem = spec.check(config[section][key])
            if problem:
                raise ConfigError(f"{section}.{key} {problem}")

    # 覆盖可能改到了路径类键（root / output_root / data.root / init_weights），
    # 因此必须按同样规则重新解析一遍，否则会残留“相对路径”字符串。
    base_dir = Path(config["meta"]["config_path"]).parent
    project_root = _resolve_path(base_dir, config["project"]["root"])
    config["project"]["root"] = str(project_root)
    for key in ("output_root", "workspace_root", "app_data_root"):
        config["project"][key] = str(_resolve_path(project_root, config["project"][key]))
    config["data"]["root"] = str(_resolve_path(project_root, config["data"]["root"]))
    config["train"]["init_weights"] = str(_resolve_path(project_root, config["train"]["init_weights"]))
    # 覆盖可能破坏跨段约束（如把 epochs 调小到 close_mosaic 之下）。
    _cross_validate(config)
    return config


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """加载、校验、解析并应用覆盖，返回最终配置。

    参数：
        path:
            YAML 文件路径；文件内的相对路径以该文件所在目录为基准解析。
        overrides:
            ``"section.key" -> 已带类型的值`` 的映射，优先级高于文件。
            ``None`` 值会被忽略，因此 argparse 的默认值不会覆盖配置文件。

    返回：
        完整配置 dict（绝对路径 + ``meta`` 块）。

    异常：
        ConfigError: 继承成环、未知键、类型/取值非法、smoke 超限等。

    副作用：只读配置文件（不写运行目录；写盘见 :func:`write_resolved_config`）。
    """
    config = load_config_data(path)
    return apply_overrides(config, overrides)


# ---------------------------------------------------------------------------
# 摘要 / 训练协议指纹
# ---------------------------------------------------------------------------
def _canonical_json(value: Any) -> str:
    """把对象序列化成“规范化”JSON 字符串，作为哈希输入的稳定形式。

    三个关键参数：
    * ``sort_keys=True``：键顺序不影响结果（否则 dict 插入顺序会改变摘要）；
    * ``separators=(",", ":")``：去掉默认的空格分隔符，使结果不受 json.dumps
      默认格式变化影响；
    * ``ensure_ascii=False``：中文按 UTF-8 原样编码，避免转义差异。

    这样同一份配置在任何机器、任何 Python 版本上都得到同一字符串。
    """
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _without_meta(config: Mapping[str, Any]) -> dict[str, Any]:
    """去掉 ``meta`` 块后的配置副本。

    为什么去掉：meta 里有 ``loaded_at`` 时间戳，每次加载都不同；
    若参与摘要，同一份配置每次加载都会得到不同指纹，无法用于复用判定。
    """
    return {k: v for k, v in config.items() if k != "meta"}


def config_digest(config: Mapping[str, Any]) -> str:
    """对解析后的配置（忽略加载时间）计算 SHA256 十六进制摘要。

    用途：判断“配置是否有任何变化”。路径、设备、覆盖项变动都会改变它，
    因此 :mod:`uavdet.artifacts` 用它决定是否需要把旧配置备份、是否记录
    “config 变更但协议未变”的 resume 事件。

    参数：
        config: 已解析配置 dict。

    返回：64 位小写十六进制字符串。

    异常：配置里有无法 JSON 序列化的对象时抛 ``TypeError``。
    """
    return hashlib.sha256(_canonical_json(_without_meta(config)).encode("utf-8")).hexdigest()


def training_protocol(config: Mapping[str, Any]) -> dict[str, Any]:
    """抽取“训练协议”子集：同一 run 续跑时不允许改变的字段。

    包含：scope、train 段（去掉机器相关键）以及 data 段里的
    期望图片数、类别表与划分名。

    为什么去掉 ``_PROTOCOL_EXCLUDED_TRAIN``：
    * device / workers：换机器续跑必然可能不同；
    * init_weights：续跑时起点变成本 run 的 last.pt；
    * plots / save_period：纯输出选项，不影响模型本身。

    参数：
        config: 已解析配置。

    返回：只含协议字段的新 dict（list 已复制，避免别名）。

    异常：配置缺段时抛 ``KeyError``（调用方应传完整配置）。
    """
    # 逐键过滤 train 段：排除机器相关/输出相关的键。
    train = {
        key: value
        for key, value in config["train"].items()
        if key not in _PROTOCOL_EXCLUDED_TRAIN
    }
    return {
        "scope": config["scope"],
        "train": train,
        "data": {
            # 只挑“会影响数据含义”的字段：期望数量、类别顺序、划分名。
            "expected_train_images": config["data"]["expected_train_images"],
            "expected_val_images": config["data"]["expected_val_images"],
            "class_names": list(config["data"]["class_names"]),
            "train_split": config["data"]["train_split"],
            "val_split": config["data"]["val_split"],
        },
    }


def protocol_digest(config: Mapping[str, Any]) -> str:
    """训练协议指纹：对 :func:`training_protocol` 的结果做 SHA256。

    语义：指纹相同 = 同一个实验（可以续跑、复用运行目录）；
    不同 = 训练协议变了，必须换新的 run_id，不能覆盖既有结果。
    """
    return hashlib.sha256(_canonical_json(training_protocol(config)).encode("utf-8")).hexdigest()


def write_resolved_config(config: Mapping[str, Any], path: str | Path) -> Path:
    """把已解析配置以 YAML 原子地写入磁盘。

    原子写：先写 ``<path>.tmp`` 再 ``os.replace`` 重命名。这样即使写入过程中
    进程被杀，也不会留下“写了一半”的配置文件；目标文件要么是旧的，要么是新的。

    参数：
        config: 已解析配置。
        path: 目标路径（通常 ``<run>/config_resolved.yaml``）。

    返回：目标 Path。

    副作用：创建父目录、创建/替换目标文件。
    """
    target = Path(path)
    # parents=True 允许首次运行时一次性创建 outputs/<run_id>。
    target.parent.mkdir(parents=True, exist_ok=True)
    # 临时文件与目标同目录，保证 os.replace 是同文件系统内的原子重命名。
    tmp = target.with_suffix(target.suffix + ".tmp")
    # sort_keys=False：保留 schema/解析顺序，读文件时更接近人类阅读习惯。
    # allow_unicode=True：中文类名/说明直接写原文，不转成 \uXXXX。
    tmp.write_text(
        yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )
    # os.replace 覆盖目标且是原子操作（POSIX 语义）。
    os.replace(tmp, target)
    return target


# ---------------------------------------------------------------------------
# 命令行风格的覆盖：例如 "train.epochs=5"、"data.root=/tmp/ds"
# ---------------------------------------------------------------------------
def parse_override(text: str) -> tuple[str, Any]:
    """把 ``section.key=value`` 解析成 ``(键, 已带类型的值)``。

    值用 ``yaml.safe_load`` 解析，因此 ``5`` 得到 int、``0.3`` 得到 float、
    ``true`` 得到 bool、``[a, b]`` 得到 list —— 与直接写在 YAML 文件里一致。

    参数：
        text: 命令行形态的覆盖串。

    返回：``("section.key", value)``。

    异常：
        ConfigError: 缺少 ``=``、键里没有 ``.``，或值不是合法 YAML。

    副作用：无。
    """
    if "=" not in text:
        raise ConfigError(f"override must look like section.key=value, got {text!r}")
    # partition 只切第一个 "="，这样值本身含 "=" 时（少见）不会被切断。
    key, _, raw_value = text.partition("=")
    key = key.strip()
    if "." not in key:
        raise ConfigError(f"override key must be 'section.key', got {key!r}")
    try:
        # safe_load 保证不执行任意 Python 标签。
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise ConfigError(f"cannot parse override value in {text!r}: {exc}") from exc
    return key, value


def parse_overrides(items: Iterable[str] | None) -> dict[str, Any]:
    """批量解析覆盖串列表，返回 ``{"section.key": value}``。

    参数：
        items: 覆盖串可迭代对象；``None``/空序列返回空 dict。

    返回：键值映射。同一键出现多次时后者覆盖前者。

    异常：ConfigError（见 :func:`parse_override`）。
    """
    overrides: dict[str, Any] = {}
    # items or () 同时处理 None 与空列表，避免对 None 迭代。
    for item in items or ():
        key, value = parse_override(item)
        overrides[key] = value
    return overrides


def default_config_path(start: str | Path | None = None) -> Path:
    """自动定位 ``configs/project.yaml``。

    查找顺序（全部找不到才报错）：
    1. ``start``（或当前工作目录）及其父目录下的 ``configs/project.yaml``；
    2. 模块文件位置下的 ``configs/project.yaml``（兜底猜测，通常不命中）；
    3. 从 ``start`` 目录逐级上溯最多 6 层（仓库内从子目录启动的常见情形）。

    参数：
        start: 搜索起点；缺省为用户当前工作目录。

    返回：第一个存在的配置文件路径（写法随 ``start`` 而定，可能是相对路径）。

    异常：
        ConfigError: 所有候选位置都不存在，提示显式传 ``--config``。

    副作用：只做文件存在性检查。
    """
    here = Path(start) if start is not None else Path.cwd()
    # 第一轮：就近探测（start 本身、其父目录、模块文件路径）。
    # 第三项拼出来的是“<模块文件>/configs/...”，通常不命中，只是兜底猜测。
    for base in (here, here.parent, Path(__file__).resolve()):
        candidate = base / "configs" / "project.yaml"
        if candidate.exists():
            return candidate
    # 第二轮：从 start 目录向上逐级找（覆盖“在 src/ 或 tests/ 里启动”的情况）。
    current = here.resolve()
    for _ in range(6):
        candidate = current / "configs" / "project.yaml"
        if candidate.exists():
            return candidate
        # 到达文件系统根（父目录等于自己）时提前结束，避免无限循环。
        if current.parent == current:
            break
        current = current.parent
    raise ConfigError(
        "cannot locate configs/project.yaml; pass --config <path> explicitly"
    )
