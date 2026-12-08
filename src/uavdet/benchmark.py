"""固定协议的推理测速（设计规范 §6.5，验收清单 C06）。

职责
----
在“同一份权重、同一批图片、同一套推理参数”的约束下测量单图推理耗时，产出可
复算、可比较的 ``benchmark/{image_list,timings,summary}.json|csv``。

输入输出
--------
* 输入：项目配置、:class:`~uavdet.types.RunContext`、权重路径、可选的数据 yaml。
* 输出：``run.benchmark_dir`` 下的 ``image_list.json``（测了哪些图）、
  ``timings.csv``（每次迭代的原始毫秒数）、``summary.json``（均值/P50/P95/FPS、
  硬件与协议说明）。

协议（顺序不可变）
------------------
1. 从数据视图的 ``val`` 划分里取确定性的一组图：按 image id 排序 →
   以 ``random.Random("<seed>:<split>:benchmark")`` 抽样 → 再按 id 排序；
2. 每张图在计时开始**之前**就解码完成（磁盘读取与 JPEG 解码不计入耗时）；
3. 模型在计时区外只加载一次，随后做 ``warmup`` 次不计时的预热调用；
4. 再做 ``repeats`` 轮完整遍历，批大小恒为 1，FP32；
5. 计时区间严格包住 ``preprocess -> model -> postprocess -> 结构化结果``
   （即一次 ``Detector.predict``），不含加载权重、解码、绘图与写文件；
6. GPU/MPS 在每次计时调用前后各同步一次，保证测到的是真实设备工作；
   CPU 无需同步。

关键概念
--------
* ``warmup``：不计入统计的预热轮，用来摊掉首次调用的懒加载/编译开销。
* ``repeats``：整轮重复次数，用于观察稳定性；``per_repeat`` 会按轮再统计一遍。
* P50/P95：对全部单次耗时取分位数，比均值更抗长尾抖动。
* FPS：按 ``1000 / 平均毫秒`` 换算，仅供直观比较，统计依据仍是毫秒。

与其他模块的关系
----------------
依赖 :mod:`uavdet.inference`（真实检测器）、:mod:`uavdet.data`（读取划分）、
:mod:`uavdet.training`（解析数据 yaml）、:mod:`uavdet.devices`（设备回退）、
:mod:`uavdet.artifacts`（原子写文件与事件记录）；由 :mod:`uavdet.cli` 调用，
``summary.json`` 会被 GUI 的结果页读取展示。
"""

from __future__ import annotations

# 标准库：CSV 拼装、平台指纹、随机抽样、计时
import csv
import io
import platform
import random
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# 第三方：numpy 用于分位数统计
import numpy as np

# 同包内部依赖：原子写入、事件记录、设备解析、数据 yaml 解析与类型定义
from .artifacts import now_iso, record_event, sha256_file, write_json_atomic, write_text_atomic
from .devices import resolve_device
from .training import resolve_data_yaml
from .types import (
    InferenceOptions,
    RunContext,
    RunError,
    UAVDetError,
    WeightError,
)

# 本模块对外导出的公开接口
__all__ = ["run_benchmark", "default_detector_factory"]

#: 计时区间到底包含什么，原文照抄进 summary.json 的 ``timing_scope`` 字段。
TIMING_SCOPE = (
    "decoded original image -> preprocess -> model -> postprocess -> structured result; "
    "excludes weight loading, disk read, drawing and saving"
)

#: 测速恒为批大小 1；该字段存在是为了让产出物把这件事写明。
BENCHMARK_BATCH = 1


def default_detector_factory(weights: Path, device: str) -> Any:
    """构造真实检测器（延迟导入，让 ``import uavdet.benchmark`` 保持轻量）。

    参数：
        weights: 权重文件路径。
        device: 已解析的生效设备字符串。

    返回：
        :class:`uavdet.inference.Detector` 实例（此时尚未加载权重）。
    """
    from .inference import Detector  # noqa: PLC0415 - optional/heavy dependency

    return Detector(weights, device=device)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def _sync_device(device_kind: str) -> None:
    """同步加速器，保证计时区间覆盖的是真实设备工作，而不是排队时间。

    参数：
        device_kind: :func:`uavdet.devices.resolve_device` 返回的设备类别
            （``"cuda"`` / ``"mps"`` / 其他）。

    返回值：
        无。

    副作用：
        CUDA/MPS 分支会导入 ``torch``；CPU 或其他类别下什么都不做。
    """
    if device_kind == "cuda":
        import torch  # noqa: PLC0415 - optional dependency

        if torch.cuda.is_available():
            torch.cuda.synchronize()  # CUDA 异步执行，不同步会把耗时算短
    elif device_kind == "mps":
        import torch  # noqa: PLC0415 - optional dependency

        # 老版本 torch 可能没有 mps.synchronize，取不到就跳过
        synchronise = getattr(getattr(torch, "mps", None), "synchronize", None)
        if synchronise is not None:
            synchronise()


def _decode_images(view_root: Path, entries: Sequence[Mapping[str, Any]]) -> list[np.ndarray]:
    """在计时开始前把选中的图全部解码进内存。

    参数：
        view_root: 数据视图根目录（``image_rel`` 相对它解析）。
        entries: 选中的划分条目，每项含 ``image_rel``。

    返回：
        BGR uint8 数组列表，顺序与 ``entries`` 一致。

    异常：
        :class:`~uavdet.types.UAVDetError`: 任一图像无法解码。

    副作用：
        一次性占用与图片总量相当的内存。
    """
    import cv2  # noqa: PLC0415 - optional/heavy dependency

    decoded: list[np.ndarray] = []
    for entry in entries:
        path = view_root / str(entry["image_rel"])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # 以 BGR 读入，与引擎约定一致
        if image is None:
            raise UAVDetError(f"cannot decode benchmark image: {path}")
        decoded.append(image)
    return decoded


def _select_entries(
    entries: Sequence[Mapping[str, Any]],
    *,
    limit: int,
    seed: int,
    split: str,
) -> list[Mapping[str, Any]]:
    """按固定种子挑出确定性子集：先排序、再抽样、最后仍按 id 顺序。

    参数：
        entries: 划分里的全部条目。
        limit: 期望测多少张；``>= len(entries)`` 时返回全部（已排序）。
        seed: 配置里的随机种子。
        split: 划分名，参与种子字符串，使 train/val 的抽样互不相同。

    返回：
        按 ``image_id`` 升序排列的条目子集；同样的输入必然得到同样的输出。
    """
    ordered = sorted(entries, key=lambda entry: str(entry["image_id"]))
    if limit >= len(ordered):
        return ordered  # 全量测速时无需抽样
    identifiers = [str(entry["image_id"]) for entry in ordered]
    # 固定种子 + 划分名：换机器、换进程都抽到同一批图
    generator = random.Random(f"{seed}:{split}:benchmark")
    picked = set(generator.sample(identifiers, int(limit)))
    return [entry for entry in ordered if str(entry["image_id"]) in picked]


def _stats(values: Sequence[float]) -> dict[str, float]:
    """对一组毫秒耗时算均值、P50、P95 与 FPS。

    参数：
        values: 单次调用的耗时（毫秒）。

    返回：
        空输入返回全 0；否则含 ``mean_ms``、``p50_ms``、``p95_ms``、``fps``，
        其中 FPS = 1000 / 均值（均值为 0 时记 0，避免除零）。
    """
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    mean = float(array.mean())
    return {
        "mean_ms": mean,
        "p50_ms": float(np.percentile(array, 50)),  # 中位数：抗长尾抖动
        "p95_ms": float(np.percentile(array, 95)),  # 95 分位：看最慢的那一档
        "fps": float(1000.0 / mean) if mean > 0 else 0.0,
    }


def _hardware(device: str) -> dict[str, Any]:
    """采集硬件/软件指纹，写进 ``summary.json`` 供复现实验。

    参数：
        device: 生效设备字符串，原样记录。

    返回：
        含 platform/machine/processor、torch 版本与线程数；有 CUDA 时附显卡名，
        有 MPS 时附可用性。

    异常：
        不抛出——torch 缺失时 ``torch`` 字段写 ``None``，绝不让报告失败。
    """
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "device": device,
    }
    try:
        import torch  # noqa: PLC0415 - optional dependency

        info["torch"] = str(torch.__version__)
        info["torch_threads"] = int(torch.get_num_threads())  # CPU 线程数会明显影响耗时
        if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            info["cuda_device"] = str(torch.cuda.get_device_name(0))
        mps = getattr(torch.backends, "mps", None)
        info["mps_available"] = bool(mps is not None and mps.is_available())
    except Exception:  # noqa: BLE001 - a missing torch must not break reporting
        info["torch"] = None  # 没有 torch 也要能产出摘要
    return info


# ---------------------------------------------------------------------------
# 测速主流程
# ---------------------------------------------------------------------------
def run_benchmark(
    config: Mapping[str, Any],
    run: RunContext,
    weights: Path,
    *,
    data_yaml: Path | None = None,
    detector_factory: Callable[[Path, str], Any] | None = None,
) -> dict[str, Any]:
    """按固定协议测速，并写出 ``benchmark/{image_list,timings,summary}``。

    参数：
        config: 项目配置（读取 ``benchmark.*`` 与 ``data.val_split``）。
        run: 当前运行上下文，决定输出目录与事件记录。
        weights: 权重文件路径。
        data_yaml: 可选的数据 yaml 路径；``None`` 时按配置解析。
        detector_factory: 可选检测器工厂，签名 ``(Path, str) -> Any``；测试注入
            假检测器时使用，``None`` 表示使用真实检测器。

    返回：
        与 ``summary.json`` 内容相同的字典。

    异常：
        :class:`~uavdet.types.WeightError`: 权重文件不存在。
        :class:`~uavdet.types.RunError`: 划分里没有图、选择结果为空、没有跑出
            任何计时，或检测器返回结构不符。
        :class:`~uavdet.types.UAVDetError`: 图像无法解码，或检测器被构造了
            不止一次（协议要求只构造一次）。

    副作用：
        写 ``benchmark_dir`` 下三个文件；图片不足时额外打印告警并记录事件。
    """
    weights = Path(weights)
    if not weights.is_file():
        raise WeightError(f"weights not found: {weights}")
    data_yaml_path = resolve_data_yaml(config, run, data_yaml)
    view_root = Path(data_yaml_path).resolve().parent  # image_rel 相对数据视图根目录

    benchmark_cfg = dict(config["benchmark"])
    split = str(config["data"]["val_split"])
    from .data import view_split_entries  # noqa: PLC0415 - avoid an import cycle

    entries = view_split_entries(data_yaml_path, split)
    if not entries:
        raise RunError(
            f"the dataset view at {view_root} lists no '{split}' image; run 'check' to build a "
            f"view before benchmarking"
        )
    requested_images = int(benchmark_cfg["num_images"])
    available_images = len(entries)
    chosen = _select_entries(
        entries,
        limit=requested_images,
        seed=int(benchmark_cfg["seed"]),
        split=split,
    )
    if not chosen:
        raise RunError("the benchmark image selection is empty")

    # 设备解析：请求的 cuda/mps 不可用时在这里回退到 CPU
    choice = resolve_device(benchmark_cfg["device"])
    warnings: list[str] = list(choice.warnings)
    if available_images < requested_images:
        # 图不够属于协议变更：必须大声说出来，
        # 而不是只测了 10 张却对外报“num_images=100”。
        shortfall = (
            f"benchmark.num_images={requested_images} but the '{split}' split of this dataset "
            f"view has only {available_images} image(s); {len(chosen)} image(s) were measured, "
            f"so this benchmark is smaller than the configured protocol and is not directly "
            f"comparable to a full run"
        )
        warnings.append(shortfall)  # 进入 summary.json 的 warnings
        record_event(
            run, "benchmark_shortfall", shortfall,
            requested_images=requested_images, available_images=available_images,
            measured_images=len(chosen),
        )
        print(f"[benchmark] warning: {shortfall}", flush=True)
    decoded = _decode_images(view_root, chosen)  # 全部解码都发生在计时之前

    benchmark_dir = run.benchmark_dir
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        benchmark_dir / "image_list.json",
        {
            "schema": 1,  # 产出物格式版本
            "created_at": now_iso(),
            "run_id": run.run_id,
            "split": split,
            "seed": int(benchmark_cfg["seed"]),
            "num_images": len(chosen),
            # 把抽样规则写成人类可读的一句话，事后能原样复现
            "selection": (
                f"view split '{split}' entries sorted by image_id, then a random.Random("
                f"'{int(benchmark_cfg['seed'])}:{split}:benchmark') sample, then re-sorted"
            ),
            "images": [
                {
                    "image_id": str(entry["image_id"]),
                    "image_rel": str(entry["image_rel"]),
                    "source": str(view_root / str(entry["image_rel"])),
                    "width": entry.get("width"),
                    "height": entry.get("height"),
                    "num_objects": entry.get("num_objects"),
                }
                for entry in chosen
            ],
        },
    )

    factory = detector_factory or default_detector_factory
    device_kind = choice.kind
    options = _options(config, choice.effective)  # 本次测速的推理参数（显式给全）
    warmup = int(benchmark_cfg["warmup"])
    repeats = int(benchmark_cfg["repeats"])

    factory_calls = 0  # 协议要求：检测器恰好构造一次
    raw: list[dict[str, Any]] = []  # 每次计时迭代一条原始记录
    detector = None
    try:
        factory_calls += 1
        detector = factory(weights, choice.effective)
        loader = getattr(detector, "load", None)
        if callable(loader):
            loader()  # 加载权重留在所有计时区间之外

        # 预热：不计时，只为摊掉首次调用的懒加载/编译开销
        for index in range(max(0, warmup)):
            entry = chosen[index % len(chosen)]
            detector.predict(
                decoded[index % len(decoded)], options,
                image_id=str(entry["image_id"]),
                source=str(view_root / str(entry["image_rel"])),
            )

        # 正式计时：repeats 轮 × 每张图一次，批大小恒为 1
        for repeat in range(repeats):
            for index, (entry, image) in enumerate(zip(chosen, decoded)):
                _sync_device(device_kind)  # 计时前同步：等设备真正空闲
                started = time.perf_counter()
                result = detector.predict(
                    image,
                    options,
                    image_id=str(entry["image_id"]),
                    source=str(view_root / str(entry["image_rel"])),
                )
                _sync_device(device_kind)  # 计时后再同步：把排队时间算进区间
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if result is None or not hasattr(result, "detections"):
                    # 计时区间必须覆盖完整流水线，否则这个数字没有意义
                    raise UAVDetError(
                        "the detector returned no structured PredictionResult; the timed "
                        "interval would not cover preprocessing/model/postprocessing"
                    )
                raw.append(
                    {
                        "repeat": repeat,
                        "index": index,
                        "image_id": str(entry["image_id"]),
                        "ms": elapsed_ms,
                    }
                )
    finally:
        # 无论成功、异常还是提前退出，都要释放模型
        closer = getattr(detector, "close", None) if detector is not None else None
        if callable(closer):
            closer()

    if factory_calls != 1:
        raise UAVDetError("the benchmark must build the detector exactly once")
    if not raw:
        raise RunError("no timed iteration ran; check benchmark.repeats/num_images")

    values = [row["ms"] for row in raw]
    overall = _stats(values)  # 全体样本的均值/P50/P95/FPS
    per_repeat = []
    for repeat in range(repeats):
        repeat_values = [row["ms"] for row in raw if row["repeat"] == repeat]
        repeat_stats = _stats(repeat_values)
        per_repeat.append(
            {
                "repeat": repeat,
                "mean_ms": repeat_stats["mean_ms"],
                "p50_ms": repeat_stats["p50_ms"],
                "p95_ms": repeat_stats["p95_ms"],
            }
        )  # 每轮单独统计：看轮间是否漂移

    # timings.csv 保留每次迭代的原始毫秒数，均值/P50/P95 可随时复算
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["repeat", "index", "image_id", "ms"])
    for row in raw:
        writer.writerow([row["repeat"], row["index"], row["image_id"], f"{row['ms']:.6f}"])
    write_text_atomic(benchmark_dir / "timings.csv", buffer.getvalue())

    summary: dict[str, Any] = {
        "status": "ok",
        "run_id": run.run_id,
        "weights_sha256": sha256_file(weights),  # 固定到具体权重，换权重即换数字
        "device": str(benchmark_cfg["device"]),  # 配置里请求的设备
        "effective_device": choice.effective,  # 实际生效的设备
        "imgsz": int(options.imgsz),
        "conf": float(options.conf),
        "iou": float(options.iou),
        "max_det": int(options.max_det),
        "num_images": len(chosen),
        "requested_images": requested_images,
        "available_images": available_images,
        "warmup": warmup,
        "repeats": repeats,
        "batch": BENCHMARK_BATCH,
        "half": bool(options.half),
        "mean_ms": overall["mean_ms"],
        "p50_ms": overall["p50_ms"],
        "p95_ms": overall["p95_ms"],
        "fps": overall["fps"],
        "timing_scope": TIMING_SCOPE,  # 明写计时边界，避免被误读成端到端耗时
        "hardware": _hardware(choice.effective),
        "per_repeat": per_repeat,
        "num_measurements": len(raw),
        "data_yaml": str(data_yaml_path),
        "split": split,
        "warnings": warnings,
        "created_at": now_iso(),
    }
    write_json_atomic(benchmark_dir / "summary.json", summary)
    return summary


def _options(config: Mapping[str, Any], device: str) -> InferenceOptions:
    """从配置的 ``benchmark.*`` 段构造推理参数。

    参数：
        config: 项目配置。
        device: 生效设备字符串。

    返回：
        显式带 imgsz/conf/iou/max_det/half 的
        :class:`~uavdet.types.InferenceOptions`。
    """
    benchmark_cfg = dict(config["benchmark"])
    return InferenceOptions(
        imgsz=int(benchmark_cfg["imgsz"]),
        conf=float(benchmark_cfg["conf"]),
        iou=float(benchmark_cfg["iou"]),
        max_det=int(benchmark_cfg["max_det"]),
        device=str(device),
        half=bool(benchmark_cfg["half"]),
    )
