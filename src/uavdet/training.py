"""在已审计的 VisDrone 数据视图上训练一次 YOLO11s 检测器，并收走训练产物。

职责
----
把“训练一次 YOLO11s”做对：校验初始权重、解析 data.yaml、显式组装全部训练参数、
调用 Ultralytics 训练、把训练器**真正**写出的产物（args.yaml、results.csv、
train.log、weights/best.pt、weights/last.pt）复制进 ``outputs/<run_id>/train/``。
本模块不审计数据、不评估、不画图、不推理。

输入输出
--------
* 输入：``config``（已解析配置；``train`` 段是训练协议，``eval`` 段只借用 iou/
  max_det 给训练期验证）、``run``（RunContext：run 目录 + manifest）、可选
  ``resume`` 检查点路径、可选 ``yolo_factory``（测试注入假模型）。
* 输出：``train_model`` 返回一个摘要 dict（路径字段相对 run 目录），以及 ``train``
  目录下的产物；开始/失败/未完成/完成等事实通过 ``record_event`` 记进 manifest。

本模块强制的规则（对应 docs 内部接口约定 §3.1 与验收清单 B01-B04、B08）
-----------------------------------------------------------------------
* 初始权重最先校验：文件缺失，或“认得出来是我们训练过的检查点”（名字是
  ``best.pt``/``last.pt``、存着 10 个 VisDrone 类名、带优化器状态），在
  ``train.allow_trained_init`` 为假时一律抛 :class:`~uavdet.types.WeightError`。
  训练绝不静默退回随机初始化，也绝不悄悄从旧结果续上。
* 每个训练参数都显式传给 :meth:`ultralytics.engine.model.Model.train`，不让任何
  Ultralytics 默认值意外生效（包括老代码漏掉的 ``project``/``name``）。
* 用训练器**实际**的 ``save_dir`` 去复制 ``args.yaml``、``results.csv``、
  ``weights/`` 与 ``train.log``。run 目录是本模块唯一的输出位置。
* ``resume`` 只接受同一 run 的 ``train/weights`` 里的检查点，且绝不把已完成的轮数
  加到检查点自带的 epoch 目标上。训练后合并的 ``results.csv`` 的 epoch 列必须严格
  递增；跑不满目标轮数时产物照样保留，然后抛 :class:`~uavdet.types.RunError`——
  没跑完的 run 绝不能看起来像完成了。

关键概念
--------
* ``epochs_target``：配置要求的轮数；``epochs_done``：results.csv 里真正完成的轮数。
  只有两者相等，这次训练才算完成。
* 正式/冒烟协议的边界：本模块**不读** ``config["scope"]`` 做分支。冒烟协议
  （``configs/smoke.yaml``）只是同一套代码配更小的 epochs/batch/workers，所以
  “从官方 COCO 初始权重起步、跑满配置轮数、续训只能同 run”这些铁律对正式与冒烟
  一视同仁；scope 只影响 RunContext 的产物标记，以及下游 report 是否接受这次结果
  （冒烟结果永远不能当作模型质量证据）。

与其他模块的关系
----------------
``config.py`` 解析配置；``data.py`` 负责审计并生成 data.yaml；``devices.py`` 决定
实际可用设备；``artifacts.py`` 提供事件记录与原子写；``evaluation.py`` 之后读取本
模块写出的 ``train/weights/`` 做评估；``types.py`` 提供固定类名、RunContext 与
异常层次。
torch / ultralytics 只在需要它们的函数里 import，所以没装这些重依赖的机器上
``import uavdet.training`` 仍然可用。
"""

from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .artifacts import now_iso, record_event, sha256_file
from .devices import DeviceChoice, device_summary, resolve_device
from .types import CLASS_NAMES, NUM_CLASSES, RunContext, RunError, UAVDetError, WeightError

__all__ = [
    "check_init_weights",
    "train_model",
    "training_arguments",
    "default_yolo_factory",
    "resolve_data_yaml",
    "read_results_epochs",
    "TRAINED_WEIGHT_NAMES",
    "WEIGHT_STEMS",
]

#: Ultralytics 自己训练时写出的检查点文件名；出现这两个名字即视为“已训练”权重。
TRAINED_WEIGHT_NAMES = frozenset({"best.pt", "last.pt"})

#: 预热参数由冻结的训练协议固定，不进配置 schema（避免被随手改动后无法复现）。
FIXED_WARMUP_MOMENTUM = 0.8
FIXED_WARMUP_BIAS_LR = 0.1

#: 从训练器 save_dir 复制进 ``<run>/train`` 的普通产物清单。
COPIED_ARTIFACTS: tuple[str, ...] = ("args.yaml", "results.csv", "train.log")
#: 训练后必须存在的检查点主名（对应的文件名是 ``<stem>.pt``）。
WEIGHT_STEMS: tuple[str, ...] = ("best", "last")
#: 上面两个主名展开成的权重文件名。
COPIED_WEIGHTS: tuple[str, ...] = tuple(f"{stem}.pt" for stem in WEIGHT_STEMS)


# ---------------------------------------------------------------------------
# factories / helpers
# 工厂与解析：惰性 import YOLO、定位 data.yaml、读取检查点元数据
# ---------------------------------------------------------------------------
def default_yolo_factory(weights: Path) -> Any:
    """用官方 Ultralytics 的 ``YOLO`` 类加载给定权重（惰性导入，故意的）。

    参数：
        weights: 初始权重路径（官方 COCO 预训练文件，或本 run 的 last.pt 续训）。

    返回：
        可调用 ``.train()`` / ``.val()`` 的 Ultralytics 模型对象。

    异常：
        权重不可读、文件损坏等异常由 Ultralytics 抛出，交给调用方决定是否转换成
        :class:`~uavdet.types.WeightError`。

    副作用：
        首次调用会导入 ultralytics（很重），因此只在真正训练/评估时才付出这个代价；
        模块级 import 不需要它。
    """
    # 到这里才 import：ultralytics 很重，且没装它的机器也必须能 import 本模块。
    from ultralytics import YOLO  # noqa: PLC0415 - import-time cost + optional dependency

    return YOLO(str(weights))


def resolve_data_yaml(
    config: Mapping[str, Any],
    run: RunContext,
    data_yaml: str | Path | None = None,
) -> Path:
    """定位本次 run 所用数据视图的 data.yaml。

    查找顺序（前面的优先）：
        1. 显式参数 ``data_yaml``；
        2. run manifest 里 ``dataset_view.data_yaml`` 的记录；
        3. 用已保存的审计结果重新 ``prepare_dataset_view`` 生成视图（兜底）。

    参数：
        config: 已解析配置（重建视图时要用 data/scope 段）。
        run: 本次 run 的 RunContext（读 manifest、写视图）。
        data_yaml: 调用方直接指定的路径，默认 None。

    返回：
        data.yaml 的 :class:`pathlib.Path`。

    异常：
        显式给的路径不是文件 → :class:`~uavdet.types.UAVDetError`；manifest 无记录
        且审计读不出来 → :class:`~uavdet.types.RunError`，并提示先运行 ``check``。
        本函数拒绝凭空造一个数据集。

    副作用：最后一步会复制/生成数据视图（写入 workspace）。
    """
    # 1) 显式参数优先：调用方最清楚这次要用哪个数据视图。
    if data_yaml is not None:
        path = Path(data_yaml)
        if not path.is_file():
            raise UAVDetError(f"data.yaml not found: {path}")
        return path

    # 2) 其次看 manifest：CLI 正常流程会把视图记录在这里。
    recorded = (run.manifest.get("dataset_view") or {}).get("data_yaml")
    if recorded:
        path = Path(str(recorded))
        if path.is_file():
            return path

    # 3) 兜底：没有记录就用审计结果重建视图（函数内 import，避免 data ↔ training 循环导入）。
    from .data import load_audit, prepare_dataset_view  # noqa: PLC0415 - avoid a cycle

    # 审计读不出来时给出可执行的提示，而不是抛一个原始 FileNotFoundError。
    try:
        loaded = load_audit(run)
    except Exception as exc:  # noqa: BLE001 - re-raised with a clear message
        raise RunError(
            f"run '{run.run_id}' has no dataset view and no readable audit "
            f"({type(exc).__name__}: {exc}); run the 'check' command first"
        ) from exc
    audit = dict(loaded.get("manifest") or {})
    # 持久化的审计清单保存逐图列表，而分拆计数在 dataset_stats.json 里；重建视图两者都要。
    audit.setdefault("splits", (loaded.get("stats") or {}).get("splits") or {})
    # prepare_dataset_view 会复制/生成数据视图，并返回视图里新的 data.yaml 路径。
    return Path(prepare_dataset_view(audit, run, config))


def _read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    """尽力读取 Ultralytics ``.pt`` 的元数据（永不抛异常）。

    参数：
        path: 检查点文件路径。

    返回：
        dict，键为 ``names``（类名元组或 None）、``num_classes``、``epoch``、
        ``has_optimizer``（是否存了优化器状态）、``error``（读失败的原因或 None）。

    副作用：
        用 ``torch.load`` 读文件（``map_location="cpu"``，只读不写）。

    说明：
        读不出来不等于“就是 COCO 权重”，而是“未知”——原因写进 ``error``，由调用方
        记成告警。这里绝不编造元数据。
    """
    info: dict[str, Any] = {
        "names": None,
        "num_classes": None,
        "epoch": None,
        "has_optimizer": False,
        "error": None,
    }
    # torch 缺失只意味着“元数据无法校验”，不能让整个训练准备崩掉。
    try:
        import torch  # noqa: PLC0415 - optional dependency
    except Exception as exc:  # noqa: BLE001 - torch missing is a warning, not a crash
        info["error"] = f"torch is not importable ({exc}); the checkpoint metadata is unverified"
        return info

    # 只在 CPU 上读：这里要的是元数据，不需要把权重搬到当前设备。
    try:
        checkpoint = torch.load(str(path), map_location="cpu")
    except Exception as exc:  # noqa: BLE001 - corrupt/foreign file
        info["error"] = (
            f"cannot read {path.name} as a torch checkpoint with torch "
            f"{getattr(torch, '__version__', '?')}: {type(exc).__name__}: {exc}"
        )
        return info

    # Ultralytics 的 .pt 通常是一个 dict；不是 dict 就无法解释，只能记为“未知”。
    if not isinstance(checkpoint, Mapping):
        info["error"] = f"{path.name} does not contain a checkpoint dictionary"
        return info

    # epoch 是检查点里记录的训练进度（Ultralytics 自己维护，这里只读不算）。
    info["epoch"] = checkpoint.get("epoch")
    # 带优化器状态 = 可续训的训练检查点，这是识别“已训练权重”的证据之一。
    info["has_optimizer"] = checkpoint.get("optimizer") is not None

    # 类名可能挂在 model.names，也可能只在 model.yaml["names"] 里。
    model = checkpoint.get("model")
    raw_names = getattr(model, "names", None)
    if raw_names is None:
        yaml_block = getattr(model, "yaml", None)
        if isinstance(yaml_block, Mapping):
            raw_names = yaml_block.get("names")
    names = _normalise_names(raw_names)
    info["names"] = names
    if names is not None:
        # 有类名就以类名为准：类名个数就是类别数。
        info["num_classes"] = len(names)
    else:
        model_yaml = getattr(model, "yaml", None)
        # 没有类名时退而读 yaml 里的 nc（Ultralytics 用它记类别数）。
        num_classes = model_yaml.get("nc") if isinstance(model_yaml, Mapping) else None
        if isinstance(num_classes, int):
            info["num_classes"] = num_classes
    return info


def _normalise_names(raw_names: Any) -> tuple[str, ...] | None:
    """把 Ultralytics 的 ``names``（dict 或 list）整理成按 class id 升序的元组。

    参数：
        raw_names: 原生 ``names`` 字段，可能是 ``{0: "pedestrian", ...}``、列表或 None。

    返回：
        按 class id 升序排列的类名元组；输入为 None、类型不认识、或 dict 的键不是
        0..n-1 的连续整数时返回 None（顺序不可信就不给答案）。
    """
    if raw_names is None:
        return None
    # dict 形态：键必须正好是 0..n-1 的连续整数，否则顺序不可信。
    if isinstance(raw_names, Mapping):
        try:
            ordered = sorted(((int(key), str(value)) for key, value in raw_names.items()))
        except (TypeError, ValueError):
            return None
        if [index for index, _ in ordered] != list(range(len(ordered))):
            return None
        return tuple(name for _, name in ordered)
    if isinstance(raw_names, (list, tuple)):
        return tuple(str(name) for name in raw_names)
    return None


# ---------------------------------------------------------------------------
# start weights
# 初始权重校验：拒绝从“已训练检查点”悄悄重开一次正式训练
# ---------------------------------------------------------------------------
def check_init_weights(
    config: Mapping[str, Any],
    *,
    allow_trained: bool | None = None,
) -> dict[str, Any]:
    """训练开始前校验 ``train.init_weights``。

    参数：
        config: 已解析配置，读其中的 ``train`` 段。
        allow_trained: 显式覆盖 ``train.allow_trained_init``；为 None 时用配置值。
            给“重新校验”的 CLI 路径用，让它的判定不依赖配置开关。

    返回：
        ``{"path", "sha256", "kind", "num_classes", "warnings"}``；``kind`` 为
        ``"pretrained-coco"`` 或 ``"trained"``，``warnings`` 是所有非致命说明。

    异常：
        文件缺失/不是文件/为空，或“看起来是已训练检查点”而未被放行时，抛
        :class:`~uavdet.types.WeightError`（错误信息逐条列出命中的证据）。

    副作用：
        读文件并计算 sha256；不修改配置、不修改权重。
    """
    # 只看 train 段；配置里没有 train 段时当空字典，随后会因为 init_weights 为空报错。
    train_cfg = dict(config.get("train") or {})
    raw_path = train_cfg.get("init_weights")
    # 空值直接拒绝：正式 run 不允许“随机初始化”这种隐含回退。
    if not raw_path:
        raise WeightError(
            "train.init_weights is empty; a new formal run must start from the official "
            "YOLO11s COCO pretrained file (e.g. weights/yolo11s.pt)"
        )
    path = Path(str(raw_path))
    # 三种文件层面的不合格，逐个给清楚的错误：不存在、不是普通文件、大小为 0。
    if not path.exists():
        raise WeightError(
            f"training start weights not found: {path}. Refusing to silently start from a "
            f"random initialisation - download the official YOLO11s pretrained weights and "
            f"point train.init_weights at them."
        )
    if not path.is_file():
        raise WeightError(f"train.init_weights is not a file: {path}")
    if path.stat().st_size <= 0:
        raise WeightError(f"training start weights are empty: {path}")

    # 显式参数优先于配置；否则读 train.allow_trained_init（默认 False = 拒收）。
    allow = bool(train_cfg.get("allow_trained_init", False)) if allow_trained is None else bool(allow_trained)
    # 尽力读元数据（读失败不抛，只进 warnings）；判据 = 文件名 + 类名 + 优化器状态。
    metadata = _read_checkpoint_metadata(path)
    warnings: list[str] = []
    # 读不出来的原因原样保留：读者才知道这是“未验证”，不是“已验证为 COCO”。
    if metadata.get("error"):
        warnings.append(str(metadata["error"]))

    names = metadata.get("names")
    num_classes = metadata.get("num_classes")
    # 三条独立证据：文件名是 best.pt/last.pt、存的是我们这 10 个类名、带优化器状态。
    name_flag = path.name.lower() in TRAINED_WEIGHT_NAMES
    class_flag = names is not None and tuple(names) == CLASS_NAMES
    looks_trained = bool(name_flag or class_flag or metadata.get("has_optimizer"))

    # 命中任一证据且未放行 → 拒收，并把每条命中的原因写进错误信息。
    if looks_trained and not allow:
        reasons: list[str] = []
        if name_flag:
            # 证据 1：文件名本身就是 Ultralytics 训练检查点的命名。
            reasons.append(f"the file name '{path.name}' is an Ultralytics training checkpoint name")
        if class_flag:
            # 证据 2：权重里存着我们固定的 10 个 VisDrone 类名。
            reasons.append(f"it stores the {NUM_CLASSES} VisDrone class names {list(CLASS_NAMES)}")
        if metadata.get("has_optimizer"):
            # 证据 3：带优化器状态，说明它是个可以续训的训练检查点。
            reasons.append("it stores an optimizer state, so it is a resumable training checkpoint")
        raise WeightError(
            "refusing to start a new training run from an already trained checkpoint: "
            + "; ".join(reasons)
            + f". Point train.init_weights at the official COCO YOLO11s file, or set "
            f"train.allow_trained_init=true if continuing from '{path.name}' is really intended."
        )

    # 放行了也要留告警：这次起点不是纯粹的 COCO 预训练，报告里必须能看出来。
    if looks_trained:
        warnings.append(
            f"starting from the trained checkpoint {path.name} because "
            f"allow_trained_init/allow_trained is true"
        )

    # kind 会写进返回值与 train.log，供报告/审计追溯“从哪类权重起步”。
    kind = "trained" if looks_trained else "pretrained-coco"
    # COCO 权重声明 80 类，而我们要 10 类：检测头会被重建，这里只告警不拦。
    if num_classes is not None and not looks_trained and num_classes != NUM_CLASSES:
        warnings.append(
            f"the checkpoint declares {num_classes} classes; the detection head is "
            f"re-initialised for the {NUM_CLASSES} VisDrone classes"
        )
    # 连类别数都读不到：如实说“没验证”，不编一个默认值。
    if num_classes is None:
        warnings.append(
            f"the class metadata of {path.name} could not be verified; the file name and the "
            f"trainer will decide (no metadata is fabricated here)"
        )

    # 返回值是 train_model 与报告的事实来源；sha256 用于证明“到底是哪份权重起步”。
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "kind": kind,
        "num_classes": num_classes,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# results.csv
# 轮数校验：训练是否跑完、续训后的 epoch 列是否严格递增
# ---------------------------------------------------------------------------
def read_results_epochs(path: str | Path) -> list[int]:
    """读取 Ultralytics ``results.csv`` 的 ``epoch`` 列。

    参数：
        path: results.csv 路径。

    返回：
        按文件顺序排列的 epoch 整数列表（``"0.0"`` 这类写法也会被转成整数）。

    异常：
        文件不存在/为空、表头里找不到 epoch 列、某行 epoch 不是数字时，抛
        :class:`~uavdet.types.RunError`——这份 CSV 不可信时不做任何猜测。

    副作用：只读文件。
    """
    target = Path(path)
    if not target.is_file():
        raise RunError(f"results.csv not found: {target}")
    # utf-8-sig：容忍 Excel/Ultralytics 可能写出的 BOM，否则第一列名会带不可见字符。
    with open(target, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise RunError(f"{target} is empty; cannot verify the completed epochs") from exc
        # 表头归一化后找 epoch 列；有些渲染器会带一列无名的 DataFrame 索引。
        labels = [str(cell).strip().strip('"').lower() for cell in header]
        if "epoch" in labels:
            index = labels.index("epoch")
        # 没有 epoch 列但首列是索引列：把它当 epoch 用（这正是去掉索引后的形状）。
        elif labels and labels[0] in {"", "index", "unnamed: 0"}:
            # 画的图/表在读取时会把首列索引丢掉，这里做同样的兼容（索引列即 epoch）。
            index = 0
        else:
            raise RunError(
                f"{target} has no 'epoch' column (header: {header}); cannot verify the "
                f"completed epochs"
            )
        epochs: list[int] = []
        # 逐行读；行号从 2 开始（第 1 行是表头），用于报错定位。
        for line_number, row in enumerate(reader, start=2):
            # 跳过空行（文件末尾换行会产生一行空记录）。
            if not row or all(not str(cell).strip() for cell in row):
                continue
            if index >= len(row):
                raise RunError(f"{target}:{line_number} has no epoch value")
            raw_value = str(row[index]).strip()
            try:
                # 先 float 再 int：Ultralytics 的 epoch 列可能写成 "0.0"。
                epochs.append(int(float(raw_value)))
            except ValueError as exc:
                # 非数字说明这份 CSV 不是我们以为的那份，不能猜。
                raise RunError(
                    f"{target}:{line_number} has a non-numeric epoch value {raw_value!r}"
                ) from exc
    return epochs


def _assert_strictly_increasing(epochs: Sequence[int], path: Path) -> None:
    """拒绝重复或倒退的 epoch 列（合并后的 results.csv 必须严格递增）。

    参数：
        epochs: 从 results.csv 读出的 epoch 序列。
        path: 只用于错误信息里指出是哪份文件。

    异常：
        序列为空、出现重复值、或某一步不大于前一步时，抛
        :class:`~uavdet.types.RunError`——重复的 epoch 意味着续训把已记录的轮次又
        训了一遍，这次 run 不是干净的续训。

    副作用：无。
    """
    # 一行 epoch 都没有：训练器没报告任何完成的轮次。
    if not epochs:
        raise RunError(f"{path} has no epoch rows; the trainer reported no finished epoch")
    # 先查重复（O(n²)，这里最多几百行，够用且不引入额外依赖）。
    duplicates = sorted({value for value in epochs if list(epochs).count(value) > 1})
    if duplicates:
        raise RunError(
            f"{path} repeats the epoch(s) {duplicates} after training/resume; the same epoch "
            f"was trained twice, so the run is not a clean continuation"
        )
    # 再查单调性：每一步都必须严格大于前一步。
    for previous, current in zip(epochs, epochs[1:]):
        if current <= previous:
            raise RunError(
                f"{path} epoch column is not strictly increasing ({previous} -> {current}); "
                f"resume re-trained an epoch that was already recorded"
            )


# ---------------------------------------------------------------------------
# training
# 训练主流程：参数组装 → 续训 → 调训练器 → 复制产物 → 完成判定
# ---------------------------------------------------------------------------
def training_arguments(
    config: Mapping[str, Any],
    run: RunContext,
    data_yaml: Path,
    device: DeviceChoice,
) -> dict[str, Any]:
    """把配置里的每个训练参数显式拼成 Ultralytics 的 train 参数（B01）。

    参数：
        config: 已解析配置；``train`` 段组装训练参数，``eval`` 段的 iou/max_det 作为
            训练期验证的阈值（与评估协议保持一致）。
        run: 本次 run 的 RunContext，输出目录取 ``run.run_dir``。
        data_yaml: 本次训练使用的 data.yaml。
        device: 已经解析好的实际设备（``resolve_device`` 的结果）。

    返回：
        可直接 ``model.train(**arguments)`` 的 dict；不含任何依赖 Ultralytics 默认值
        的项，也不传 erasing/auto_augment/degrees/shear/perspective。

    副作用：无（纯组装）。
    """
    train = dict(config["train"])
    evaluation = dict(config["eval"])
    arguments: dict[str, Any] = {
        "data": str(data_yaml),  # 训练数据清单（本次 run 的数据视图）
        "epochs": int(train["epochs"]),  # 总轮数：正式 300 / 冒烟 2；跑不满不算完成
        "imgsz": int(train["imgsz"]),  # 输入分辨率（letterbox 后的正方形边长）
        "batch": int(train["batch"]),  # 每批图片数
        "workers": int(train["workers"]),  # DataLoader 进程数（0 = 主进程加载）
        "device": str(device.effective),  # 实际可用设备（已由 resolve_device 解析）
        "optimizer": str(train["optimizer"]),  # 优化器名（本项目用 SGD）
        "lr0": float(train["lr0"]),  # 初始学习率
        "lrf": float(train["lrf"]),  # 最终学习率 = lr0 * lrf（衰减终点比例）
        "momentum": float(train["momentum"]),  # SGD 动量
        "weight_decay": float(train["weight_decay"]),  # L2 权重衰减
        "warmup_epochs": float(train["warmup_epochs"]),  # 预热轮数（学习率从低爬升）
        "warmup_momentum": FIXED_WARMUP_MOMENTUM,  # 预热期的动量（冻结值 0.8）
        "warmup_bias_lr": FIXED_WARMUP_BIAS_LR,  # 预热期偏置的学习率（冻结值 0.1）
        "cos_lr": bool(train["cos_lr"]),  # 余弦学习率调度开关
        "seed": int(train["seed"]),  # 随机种子（复现用）
        "deterministic": bool(train["deterministic"]),  # 确定性算法开关（可复现优先）
        "amp": bool(train["amp"]),  # AMP 混合精度：前向/反向用 FP16 提速省显存
        "mosaic": float(train["mosaic"]),  # mosaic 四图拼接增强的概率
        "close_mosaic": int(train["close_mosaic"]),  # 最后 N 个 epoch 关闭 mosaic
        "hsv_h": float(train["hsv_h"]),  # 色相抖动幅度
        "hsv_s": float(train["hsv_s"]),  # 饱和度抖动幅度
        "hsv_v": float(train["hsv_v"]),  # 明度抖动幅度
        "translate": float(train["translate"]),  # 平移增强的最大比例
        "scale": float(train["scale"]),  # 缩放增强的幅度（±scale）
        "fliplr": float(train["fliplr"]),  # 水平翻转概率
        "flipud": float(train["flipud"]),  # 垂直翻转概率（航拍图上下翻转通常仍合理）
        "mixup": float(train["mixup"]),  # mixup 混图增强概率
        "copy_paste": float(train["copy_paste"]),  # copy-paste 实例粘贴增强概率
        # Ultralytics 这里要的是比例；配置里保留的是开关，故用 float(bool) 得 0.0/1.0。
        "multi_scale": float(bool(train["multi_scale"])),
        "patience": int(train["patience"]),  # 早停耐心；0 = 关闭早停
        "save_period": int(train["save_period"]),  # 每 N 个 epoch 存一次中间权重；<1 = 不按周期存
        "plots": bool(train["plots"]),  # 训练结束是否让 Ultralytics 画训练曲线
        # 训练器写到哪里：run 目录是唯一输出位置，name="train" 对应 <run>/train。
        "project": str(run.run_dir),
        "name": "train",
        "exist_ok": True,  # 目录已存在就复用，不另起一个 train2/
        # 训练期验证沿用冻结的评估协议阈值，训练曲线与最终评估才可比。
        "val": True,  # 每个 epoch 结束后做一次验证（Ultralytics 给指标/曲线）
        "iou": float(evaluation["iou"]),  # 验证/推理时 NMS 的 IoU 阈值（非 mAP 的 IoU）
        "max_det": int(evaluation["max_det"]),  # 每图最多保留的检测框数（密场景放宽）
        "verbose": True,  # 打印训练进度
    }
    return arguments


def _trainer_save_dir(model: Any, results: Any, arguments: Mapping[str, Any]) -> Path:
    """训练器实际写到的目录（绝不自己拼一个猜测的嵌套路径）。

    参数：
        model: 训练后的模型对象（可能带 ``trainer.save_dir``）。
        results: ``model.train()`` 的返回值（可能带 ``save_dir``）。
        arguments: 传进去的训练参数（最后一个兜底 ``project/name``）。

    返回：
        训练器真正使用的 save_dir；两个来源都拿不到时才退回 ``project/name``。
    """
    # 优先问 trainer 自己：Ultralytics 内部可能改写 save_dir，靠拼路径会猜错。
    trainer = getattr(model, "trainer", None)
    for candidate in (getattr(trainer, "save_dir", None), getattr(results, "save_dir", None)):
        if candidate:
            return Path(str(candidate))
    # 最后才退回 project/name（正常情况下不会走到这一步）。
    return Path(str(arguments["project"])) / str(arguments["name"])


def _copy_artifacts(save_dir: Path, train_dir: Path, warnings: list[str]) -> dict[str, bool]:
    """把训练器产物复制进 ``<run>/train``，并报告目标位置到底有哪些文件。

    参数：
        save_dir: 训练器实际写出产物的目录。
        train_dir: 本次 run 的 ``train`` 目录（复制目标）。
        warnings: 收集“训练器没产出某文件”这类告警的列表（原地追加）。

    返回：
        dict，键是 ``args.yaml``/``results.csv``/``train.log``/
        ``weights/best.pt``/``weights/last.pt``，值是复制后目标文件是否真的存在。

    副作用：
        创建目录并用 ``shutil.copy2`` 复制文件（保留时间戳）；源与目标是同一路径时
        跳过复制，避免自己覆盖自己。
    """
    train_dir.mkdir(parents=True, exist_ok=True)
    # present 记录“目标位置到底有没有这个文件”，是 outcome 与完成判定的依据。
    present: dict[str, bool] = {}
    for name in COPIED_ARTIFACTS:
        source = save_dir / name
        target = train_dir / name
        # 训练器没产出某个文件：只告警，绝不假装它存在。
        if not source.is_file():
            warnings.append(f"the trainer did not produce {name} in {save_dir}")
            present[name] = target.is_file()
            continue
        # 源和目标是同一个文件时不复制（save_dir 已经等于 train_dir 的情况）。
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        present[name] = target.is_file()
    # weights/ 子目录同样逐个搬运 best.pt / last.pt。
    weights_target = train_dir / "weights"
    weights_target.mkdir(parents=True, exist_ok=True)
    for name in COPIED_WEIGHTS:
        source = save_dir / "weights" / name
        target = weights_target / name
        if not source.is_file():
            warnings.append(f"the trainer did not produce weights/{name} in {save_dir}")
            present[f"weights/{name}"] = target.is_file()
            continue
        # 权重文件同样跳过“复制到自己”（路径完全相同时 copy 会报 SameFileError）。
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        present[f"weights/{name}"] = target.is_file()
    return present


def _append_train_log(train_dir: Path, lines: Sequence[str]) -> Path:
    """把本模块自己的记账行追加到 ``train/train.log``（绝不截断）。

    参数：
        train_dir: ``<run>/train`` 目录。
        lines: 要追加的行（每行自动补换行）。

    返回：
        train.log 的路径。

    副作用：
        以追加模式写文件，因此训练器自己写的日志不会被覆盖；文件不存在时创建。
    """
    target = train_dir / "train.log"
    payload = "".join(f"{line}\n" for line in lines)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(payload)
    return target


def _check_resume_checkpoint(run: RunContext, resume: Path) -> Path:
    """校验续训检查点属于**本次 run**（同一 run 布局）。

    参数：
        run: 本次 run 的 RunContext（用到 ``train_dir/weights``）。
        resume: 调用方给的检查点路径。

    返回：
        解析后的绝对路径。

    异常：
        文件不存在、或不在本 run 的 ``train/weights`` 目录里时，抛
        :class:`~uavdet.types.RunError`——跨 run 续训会混用两套训练协议。
    """
    # 本 run 的 weights 目录（绝对路径），续训检查点必须落在它里面。
    weights_dir = (run.train_dir / "weights").resolve()
    candidate = Path(resume)
    # 两种拒绝：文件不存在；文件存在但不在本 run 的 weights 目录里。
    if not candidate.exists():
        raise RunError(
            f"resume checkpoint not found: {candidate}; pass the train/weights/last.pt of "
            f"run '{run.run_id}'"
        )
    resolved = candidate.resolve()
    # 只比父目录：接受 last.pt，也接受同目录下的其它检查点；跨 run 一律拒绝。
    if weights_dir != resolved.parent:
        raise RunError(
            f"resume checkpoint {resolved} is not inside this run's weights directory "
            f"({weights_dir}); resuming across runs would mix training protocols - start a "
            f"new run instead"
        )
    return resolved


def train_model(
    config: Mapping[str, Any],
    run: RunContext,
    resume: Path | None = None,
    *,
    yolo_factory: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """训练（或续训）一次 YOLO11s，并把训练器真正写出的产物搬进 ``<run>/train``。

    参数：
        config: 已解析配置（``train`` 段是训练协议）。
        run: 本次 run 的 RunContext。
        resume: 本 run ``train/weights`` 下的检查点；None 表示从头开始训练。
        yolo_factory: 注入的模型工厂（测试用；默认 ``default_yolo_factory``）。

    返回：
        摘要 dict：status、save_dir、best_weights、last_weights、results_csv、
        args_yaml、train_log、epochs_done、epochs_target、weights_sha256、
        duration_s、resume、resumed_from、device、warnings、init_weights、
        data_yaml；其中的路径都是相对 run 目录的字符串。

    异常：
        初始权重不合格 → :class:`~uavdet.types.WeightError`；续训检查点不在本 run
        → :class:`~uavdet.types.RunError`；results.csv 的 epoch 不严格递增 →
        :class:`~uavdet.types.RunError`；跑不满目标轮数 → 先保留全部产物，再抛
        :class:`~uavdet.types.RunError`（未完成的 run 绝不能看起来像完成）。
        训练器自身抛异常时，本模块记一条 ``train_failed`` 事件后原样上抛。

    副作用：
        写 ``<run>/train`` 下的 args.yaml/results.csv/train.log/weights/，并向
        manifest 追加事件；不写 run 目录以外的任何地方。
    """
    started = time.time()  # 墙钟起点，最后换算成 duration_s（秒）
    started_at = now_iso()  # 人类可读的开始时间，写进 train.log 便于对时
    factory = yolo_factory or default_yolo_factory  # 默认真实 YOLO；测试注入假工厂
    warnings: list[str] = []  # 非致命问题都收集在这里，最后写进产物

    # 第一步永远是校验初始权重：缺失/空/已训练检查点都在这里被拦下。
    init = check_init_weights(config)
    warnings.extend(init["warnings"])  # 例如“元数据读不出来，未验证”

    # 设备：配置写 0/cuda/mps 但机器没有时会回退 CPU，并带一条告警。
    choice = resolve_device(config["train"]["device"])
    warnings.extend(choice.warnings)
    # 回退不是静默的：把 device_fallback 事件写进 manifest 留痕。
    if choice.warnings:
        record_event(
            run,
            "device_fallback",
            f"training device '{choice.requested}' is not available; using '{choice.effective}'",
            warnings=list(choice.warnings),
        )

    # data.yaml 来自 manifest 记录的视图；没有记录时用审计结果重建视图。
    data_yaml = resolve_data_yaml(config, run, None)
    # 所有训练参数显式组装（B01），不依赖任何 Ultralytics 默认值。
    arguments = training_arguments(config, run, data_yaml, choice)
    # 目标轮数：冒烟协议 2 轮、正式协议 300 轮；“训练是否完成”就靠它判定。
    epochs_target = int(arguments["epochs"])

    # ---- 续训分支：resume 给了就走续训，否则从初始权重开始 ----
    resumed_from: Path | None = None
    if resume is not None:
        # 续训只接受本 run 自己 train/weights 下的检查点（跨 run 会混协议）。
        resumed_from = _check_resume_checkpoint(run, Path(resume))
        model_weights = resumed_from  # 续训时加载的就是这个检查点本身
        # Ultralytics 的原生语义：resume=True 表示把这个检查点续到它自己记录的
        # epoch 目标上。目标绝不会因为“已完成 N 轮”而被额外加上 N（验收项 B04）。
        arguments["resume"] = True
        # 续训时真正生效的是检查点里存的旧参数；这里留告警，防止有人误读 config_resolved.yaml。
        warnings.append(
            "resume: Ultralytics restores the checkpoint's own training arguments; the "
            "configured values are still recorded in config_resolved.yaml"
        )
    else:
        # 从头训练：用刚校验过的初始权重（正式协议为官方 COCO 预训练文件）。
        model_weights = Path(init["path"])

    # 本模块唯一的输出位置：<run>/train。
    train_dir = run.train_dir
    train_dir.mkdir(parents=True, exist_ok=True)
    # 开始事件：记录初始权重及其 sha256、设备、是否续训，供事后审计。
    record_event(
        run,
        "train_start",
        f"training started from {model_weights.name} for {epochs_target} epoch(s)",
        init_weights=init["path"],
        init_sha256=init["sha256"],
        device=device_summary(choice),
        resume=bool(resumed_from),
    )

    # 加载权重失败 → WeightError（而不是一个看不出原因的 ultralytics 异常）。
    try:
        model = factory(model_weights)
    except Exception as exc:  # noqa: BLE001 - surfaced as a WeightError
        raise WeightError(
            f"cannot load the training start weights {model_weights}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    # 真正的训练在这里发生；上面组装的所有参数已显式传入。
    try:
        results = model.train(**arguments)
    except BaseException as exc:
        # 训练器已经往 save_dir 写了东西；我们自己也补一行，失败原因绝不丢。
        _append_train_log(
            train_dir,
            [
                f"[uavdet] FAILED at {now_iso()} after {round(time.time() - started, 3)}s: "
                f"{type(exc).__name__}: {exc}",
            ],
        )
        record_event(run, "train_failed", f"training failed: {type(exc).__name__}: {exc}")
        raise
    # 训练器“实际”写到哪个目录：用它，而不是自己拼一个嵌套路径。
    save_dir = _trainer_save_dir(model, results, arguments)

    # 把 args.yaml/results.csv/train.log 与 weights/ 复制进 <run>/train。
    present = _copy_artifacts(save_dir, train_dir, warnings)
    results_csv = train_dir / "results.csv"
    epochs: list[int] = []
    # 用合并后的 results.csv 做两件事：数完成轮数、确认 epoch 严格递增。
    if present.get("results.csv") and results_csv.is_file():
        epochs = read_results_epochs(results_csv)  # 只取 epoch 列
        # 重复或回退的 epoch = 续训把已训轮次又训了一遍 → RunError。
        _assert_strictly_increasing(epochs, results_csv)
    epochs_done = len(epochs)  # 实际完成的轮数

    duration = round(time.time() - started, 3)  # 本次训练耗时（秒，保留 3 位）
    # best/last 的 SHA256：下游评估与报告用它证明“评的就是这份权重”。
    weights_sha = {
        stem: (sha256_file(train_dir / "weights" / f"{stem}.pt")
               if (train_dir / "weights" / f"{stem}.pt").is_file() else None)
        for stem in WEIGHT_STEMS
    }
    # 追加到 train/train.log 的记账行（含全部告警），便于事后核对这次训练发生了什么。
    log_lines = [
        f"[uavdet] started_at={started_at} finished_at={now_iso()} duration_s={duration}",
        f"[uavdet] init_weights={init['path']} sha256={init['sha256']} kind={init['kind']}",
        f"[uavdet] data={data_yaml}",
        f"[uavdet] device requested={choice.requested} effective={choice.effective}",
        f"[uavdet] trainer_save_dir={save_dir}",
        f"[uavdet] epochs_done={epochs_done} epochs_target={epochs_target}",
        f"[uavdet] resume={bool(resumed_from)} resumed_from={resumed_from or '-'}",
    ]
    # 所有告警逐条落到日志，不要只留在内存里。
    log_lines.extend(f"[uavdet] warning: {text}" for text in warnings)
    _append_train_log(train_dir, log_lines)

    # 返回值：路径一律用 run.rel() 变成相对 run 目录的 posix 字符串。
    outcome: dict[str, Any] = {
        # 正常情况这里是 ok；未跑满轮数会在下面抛 RunError，绝不返回“完成”。
        "status": "ok",
        "save_dir": run.rel(save_dir),
        # best.pt 只在真的复制到目标位置时才给路径，否则 None（不指向不存在的文件）。
        "best_weights": (run.rel(train_dir / "weights" / "best.pt")
                         if present.get("weights/best.pt") else None),
        "last_weights": (run.rel(train_dir / "weights" / "last.pt")
                         if present.get("weights/last.pt") else None),
        "results_csv": (run.rel(results_csv) if present.get("results.csv") else None),
        "args_yaml": (run.rel(train_dir / "args.yaml") if present.get("args.yaml") else None),
        "train_log": run.rel(train_dir / "train.log"),
        "epochs_done": epochs_done,  # 实际完成轮数
        "epochs_target": epochs_target,  # 配置要求轮数
        "weights_sha256": weights_sha,
        "duration_s": duration,
        "resume": bool(resumed_from),  # 本次是否续训
        "resumed_from": run.rel(resumed_from) if resumed_from is not None else None,
        "device": device_summary(choice),  # requested/effective 两个设备串
        "warnings": warnings,  # 全部非致命问题
        "init_weights": {
            "path": init["path"],
            "sha256": init["sha256"],
            "kind": init["kind"],
        },
        "data_yaml": str(data_yaml),
    }

    # 未跑满：产物已经保留，但这次 run 不算完成 → 抛 RunError，让 CLI 把阶段标失败。
    if epochs_done < epochs_target:
        record_event(
            run,
            "train_incomplete",
            f"training stopped after {epochs_done} of {epochs_target} epoch(s)",
            epochs_done=epochs_done,
            epochs_target=epochs_target,
        )
        raise RunError(
            f"training finished only {epochs_done} of the configured {epochs_target} epoch(s); "
            f"the run is NOT complete. Artefacts were kept in {train_dir} - resume with "
            f"--resume {train_dir / 'weights' / 'last.pt'} once the cause is fixed."
        )

    # 完成事件：轮数、耗时、best.pt 的相对路径。
    record_event(
        run,
        "train_finished",
        f"training finished {epochs_done} epoch(s)",
        epochs_done=epochs_done,
        duration_s=duration,
        best_weights=outcome["best_weights"],
    )
    return outcome
