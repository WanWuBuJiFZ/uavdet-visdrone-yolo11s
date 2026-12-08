"""uavdet 测试套件共用的夹具（fixture）。

这组夹具只负责“造素材”，不做断言：在临时目录里生成小尺寸合成 PNG、手写
YOLO 标签、伪造的 Ultralytics 模型/指标对象，以及一个磁盘布局与真实流水线
完全一致的“假运行”（fake run）。所有数字都是测试逻辑，绝不代表模型性能，
也不会写到临时目录之外。

依赖：PIL、numpy、PyYAML 与 uavdet 自身（config / artifacts / data / types）。
导入期刻意保持轻量，因此没装 torch 时也能跑测试。

运行方式（在项目根目录）：
    .venv/bin/python -m unittest discover -s tests -v
    .venv/bin/python -m unittest tests.test_data -v   # 只跑单个模块
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from uavdet import types as uav_types
from uavdet.artifacts import (
    begin_stage,
    complete_stage,
    open_run,
    write_json_atomic,
    write_text_atomic,
)
from uavdet.config import DEFAULTS, load_config
from uavdet.data import audit_dataset, save_audit
from uavdet.types import CLASS_NAMES, NUM_CLASSES, RunContext

# 仓库根目录：tests/ 的上一级，个别测试用它定位 src/ 与 configs/。
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# tiny image / label writers
# ---------------------------------------------------------------------------
def write_png(path: str | Path, width: int = 64, height: int = 48,
              colour: tuple[int, int, int] = (120, 130, 140),
              seed: int | None = None) -> Path:
    """写一张确定性的小 PNG，供数据集与图表测试使用。

    参数：
        path: 目标文件路径；父目录不存在时自动创建。
        width/height: 图像尺寸，默认 64x48（远小于真实 VisDrone 图，只为跑通流程）。
        colour: 纯色填充色；seed 为 None 时整张图就是这个颜色。
        seed: 给定时改用固定种子的随机像素，使不同调用产生不同内容
            （重复检测、哈希相关测试需要“内容不同”的图）。

    返回：写入后的 Path。
    """
    from PIL import Image

    # 统一转成 Path：调用方既可能传 str，也可能传 Path。
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 无种子：纯色图，字节可预期，靠 colour 区分不同样本。
    if seed is None:
        image = Image.new("RGB", (width, height), colour)
    else:
        # 每个 seed 一条独立随机序列，保证同一 seed 永远得到同一张图。
        rng = random.Random(seed)
        # 逐像素生成 RGB 字节串，直接交给 PIL 构造图像（不经过 numpy）。
        pixels = bytes(
            value
            for _ in range(width * height)
            for value in (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        )
        image = Image.frombytes("RGB", (width, height), pixels)
    # 按扩展名选格式保存，因此 .jpg 路径写出的是真正的 JPEG。
    image.save(target)
    return target


def write_label(path: str | Path,
                rows: Iterable[Sequence[float]] = ()) -> Path:
    """写一个 YOLO 格式的标签文件。

    参数：
        path: 目标 .txt 路径；父目录自动创建。
        rows: 每行一个标注，正常行是 (cls, cx, cy, w, h) 五元组；长度不是 5 的
            行按“原始行”原样拼接，用来构造畸形标签（负数宽高、越界类别等）。

    说明：rows 为空时写出 0 字节文件——VisDrone 里没有目标的背景帧就是空标签，
    这是合法数据而不是错误。

    返回：写入后的 Path。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        # 先摊平成 list，后面按长度区分“正常行 / 原始行”。
        values = list(row)
        # 正常标注：类别取整，坐标统一保留 6 位小数。
        if len(values) == 5:
            cls, cx, cy, w, h = values
            lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        else:  # raw line (used to create malformed labels)
            # 原始行原样写出，用来制造畸形标签（例如负的宽高）。
            lines.append(" ".join(str(v) for v in values))
    # 末尾补换行；没有任何行时写空文件（而不是只剩一个空行）。
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def default_rows(count: int = 2, class_id: int = 0, seed: int = 0) -> list[tuple[int, float, float, float, float]]:
    """生成 count 行确定性的合法标签行（(cls, cx, cy, w, h) 五元组）。

    参数：
        count: 行数。
        class_id: 起始类别；第 i 行用 (class_id + i) % NUM_CLASSES，天然落在 0-9。
        seed: 随机种子，决定框的位置与大小。

    返回：合法标签行列表；每个框都做过 clamp，保证不越出图像边界。
    """
    # 局部 Random 实例，不污染全局 random 状态。
    rng = random.Random(seed)
    rows: list[tuple[int, float, float, float, float]] = []
    for index in range(count):
        # 中心与宽高都在 0-1 归一化坐标系里随机取，范围偏保守、避开边界。
        cx = rng.uniform(0.15, 0.85)
        cy = rng.uniform(0.15, 0.85)
        w = rng.uniform(0.02, 0.15)
        h = rng.uniform(0.02, 0.15)
        # 再夹紧一次：保证整框落在 [0,1] 内并留 1% 边距（越界会被审计判非法）。
        cx = min(max(cx, w / 2 + 0.01), 1 - w / 2 - 0.01)
        cy = min(max(cy, h / 2 + 0.01), 1 - h / 2 - 0.01)
        # 类别按行递增取模，一条标签里就有多个类别，便于测 per-class 统计。
        rows.append(((class_id + index) % NUM_CLASSES, cx, cy, w, h))
    return rows


# ---------------------------------------------------------------------------
# synthetic dataset + project
# ---------------------------------------------------------------------------
def make_dataset(root: str | Path, n_train: int = 4, n_val: int = 2, *,
                 width: int = 64, height: int = 48,
                 train_rows: int = 2, val_rows: int = 2,
                 anomalies: Sequence[str] = (),
                 duplicate_across_splits: bool = False,
                 seed: int = 0) -> dict[str, Any]:
    """在 root 下造一个“VisDrone 形状”的迷你数据集。

    目录结构与真实 VisDrone2019-DET 保持一致：
        data.yaml
        VisDrone2019-DET-train/{images,labels}/
        VisDrone2019-DET-val/{images,labels}/

    参数：
        root: 数据集根目录（会被创建）。
        n_train/n_val: 每个 split 的图片数。
        width/height: 合成图尺寸。
        train_rows/val_rows: 每张图的标签行数。
        anomalies: 需要注入的缺陷清单，取值见下，用于测审计的失败分支。
        duplicate_across_splits: 把 train 的第一张图按字节复制进 val，制造数据泄漏。
        seed: 全局种子，参与图像像素与标签随机。

    anomalies 可选值：
        "corrupt_image"    — val 里放一个内容不是 JPEG 的坏图；
        "bad_box"          — 一条宽度为负的标签；
        "out_of_range_cls" — 类别 id 14（越过 0-9 范围）；
        "orphan_label"     — 有标签、没有对应图片；
        "missing_label"    — 有图片、没有对应标签文件。

    返回：描述该数据集的 dict（根目录、data.yaml、各 split 的 images/labels
    目录、图片计数、图片 stem 列表、图宽高）。
    """
    # 统一用 Path，后面所有路径都相对 base 拼接。
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    # data.yaml 与真实 VisDrone 同构：path + train/val 相对路径 + nc/names。
    data_yaml = {
        "path": ".",
        "train": "VisDrone2019-DET-train/images",
        "val": "VisDrone2019-DET-val/images",
        "nc": NUM_CLASSES,
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    # sort_keys=False 保持原始键顺序，便于人工对照真实 data.yaml。
    (base / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # 记录每个 split 实际生成的图片 stem，供注入缺陷与返回结果使用。
    created: dict[str, list[str]] = {"train": [], "val": []}
    # 两个 split 走同一套生成逻辑，只是数量与每图标签行数不同。
    for split, count, rows in (("train", n_train, train_rows), ("val", n_val, val_rows)):
        images_dir = base / f"VisDrone2019-DET-{split}" / "images"
        labels_dir = base / f"VisDrone2019-DET-{split}" / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            stem = f"{split}_{index:04d}"
            # val 用偏移量，保证两个 split 的随机种子/像素互不相同。
            split_offset = 0 if split == "train" else 500
            # 颜色里也带 split_offset，使两个 split 的图像内容肉眼可区分。
            write_png(images_dir / f"{stem}.jpg", width, height,
                      colour=(40 + index * 10, 60, 90 + split_offset // 10),
                      seed=seed * 1000 + split_offset + index)
            # 类别按图片下标轮换，让 per_class 分布大致均匀。
            write_label(labels_dir / f"{stem}.txt",
                        default_rows(rows, class_id=(index % NUM_CLASSES),
                                     seed=split_offset + index))
            created[split].append(stem)

    # 跨 split 复制同一份字节：审计应判为 error（数据泄漏）。
    if duplicate_across_splits:
        # Byte-identical image in both splits with the same label content.
        source = base / "VisDrone2019-DET-train" / "images" / f"{created['train'][0]}.jpg"
        target = base / "VisDrone2019-DET-val" / "images" / f"{created['val'][0]}.jpg"
        # copy2 保留 mtime；这里只关心内容相同，审计比对的是 sha256。
        shutil.copy2(source, target)

    # 坏图：内容只有 b"not a jpeg"，PIL 打不开。
    if "corrupt_image" in anomalies:
        bad = base / "VisDrone2019-DET-val" / "images" / "val_broken.jpg"
        bad.write_bytes(b"not a jpeg")
        # 配一个合法标签，确保失败原因只能是“图片解不开”。
        write_label(base / "VisDrone2019-DET-val" / "labels" / "val_broken.txt", default_rows(1))

    # 负宽度：标签语法正确但语义非法，审计须报 invalid_label。
    if "bad_box" in anomalies:
        write_label(base / "VisDrone2019-DET-val" / "labels" / f"{created['val'][-1]}.txt",
                    [(0, 0.5, 0.5, -0.2, 0.3)])

    # 类别 14 超出 0-9：审计应把类别越界报出来。
    if "out_of_range_cls" in anomalies:
        write_label(base / "VisDrone2019-DET-train" / "labels" / f"{created['train'][-1]}.txt",
                    [(14, 0.5, 0.5, 0.2, 0.2)])

    # 孤儿标签：只有 label 文件，没有对应图片。
    if "orphan_label" in anomalies:
        write_label(base / "VisDrone2019-DET-val" / "labels" / "orphan.txt", default_rows(1))

    if "missing_label" in anomalies:
        # 缺标签：删掉最后一张 train 图的标签，代表“无目标背景帧”。
        (base / "VisDrone2019-DET-train" / "labels" / f"{created['train'][-1]}.txt").unlink()

    # 返回轻量“数据集句柄”，测试据此直接改文件、取计数。
    return {
        "root": base,
        "data_yaml": base / "data.yaml",
        "images": {
            split: base / f"VisDrone2019-DET-{split}" / "images" for split in ("train", "val")
        },
        "labels": {
            split: base / f"VisDrone2019-DET-{split}" / "labels" for split in ("train", "val")
        },
        "counts": {"train": n_train, "val": n_val},
        "stems": created,
        "width": width,
        "height": height,
    }


def write_config(path: str | Path, *, project_root: str | Path = ".",
                 data_root: str | Path = "data", scope: str = "formal",
                 expected_train: int | None = None, expected_val: int | None = None,
                 overrides: Mapping[str, Any] | None = None) -> Path:
    """写一份“每个段都显式给出默认值”的项目 YAML。

    参数：
        path: 目标 YAML 路径（父目录自动创建）。
        project_root/data_root: 写进配置的路径字符串。
        scope: "formal" 或 "smoke"。
        expected_train/expected_val: 若给出，就写入 data.expected_*_images；
            审计会用它们核对图片数量。
        overrides: {"section.key": value} 形式的追加覆盖。

    返回：写入后的 Path。
    """
    # 用代码默认值铺底；dict(...) 复制一层（这些段里没有嵌套 dict）。
    payload = {key: dict(value) for key, value in DEFAULTS.items()
               if isinstance(value, dict)}
    # scope 是顶层标量，单独写入。
    payload["scope"] = scope
    payload["project"]["root"] = str(project_root)
    payload["data"]["root"] = str(data_root)
    if expected_train is not None:
        payload["data"]["expected_train_images"] = int(expected_train)
    if expected_val is not None:
        payload["data"]["expected_val_images"] = int(expected_val)
    # 点号覆盖只拆成 section.key 两层，与 CLI 的 --set 语法一致。
    for dotted, value in (overrides or {}).items():
        section, key = dotted.split(".", 1)
        payload[section][key] = value
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


class TempProject:
    """临时项目的句柄：一个根目录 + configs/project.yaml + data/。

    属性：
        root: 临时项目根目录。
        config_path: 写好的 configs/project.yaml。
        dataset: make_dataset 的返回值（测试可直接改动其中的文件）。
        data_root: <root>/data。
    """

    def __init__(self, root: Path, config_path: Path, dataset: dict[str, Any]):
        """记录根目录、配置文件路径与数据集句柄；不读盘。"""
        self.root = root
        self.config_path = config_path
        self.dataset = dataset
        self.data_root = root / "data"

    @property
    def outputs_dir(self) -> Path:
        """输出根目录 <root>/outputs（run 目录的上一级）。"""
        return self.root / "outputs"

    @property
    def workspace_dir(self) -> Path:
        """工作区目录 <root>/workspace（数据视图与缓存写在这里）。"""
        return self.root / "workspace"

    def config(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """重新从 YAML 加载配置，并叠加 extra 里的点号覆盖。

        为什么每次都重新加载：测试经常先改配置文件再断言；如果复用同一个
        dict，前一处的改动会静默泄漏到后一处。
        """
        # 局部导入：只有这个调用需要 apply_overrides。
        from uavdet.config import apply_overrides

        return apply_overrides(load_config(self.config_path), dict(extra or {}))


def make_project(tmp_path: str | Path, *, n_train: int = 4, n_val: int = 2,
                 anomalies: Sequence[str] = (),
                 duplicate_across_splits: bool = False,
                 scope: str = "formal",
                 overrides: Mapping[str, Any] | None = None) -> TempProject:
    """在 tmp_path 下建一份可直接跑的临时项目，返回 TempProject。

    参数：
        tmp_path: 临时项目根目录。
        n_train/n_val: 数据集规模。
        anomalies/duplicate_across_splits: 透传给 make_dataset 的缺陷开关。
        scope: "formal" 或 "smoke"。
        overrides: 额外的点号覆盖。

    说明：scope="smoke" 时会把训练参数压到很短，否则会撞上配置层
    “smoke 必须是一次短跑”的上限（epochs<=20、batch<=8）。

    返回：TempProject 句柄。
    """
    root = Path(tmp_path)
    root.mkdir(parents=True, exist_ok=True)
    # 数据集固定在 <root>/data，与写进配置的 data.root="data" 一致。
    dataset_root = root / "data"
    dataset = make_dataset(dataset_root, n_train=n_train, n_val=n_val,
                           anomalies=anomalies,
                           duplicate_across_splits=duplicate_across_splits)
    # 收集要传给 write_config 的覆盖项。
    effective: dict[str, Any] = {}
    if scope == "smoke":
        # smoke scope must stay a short run per config validation
        effective.update({"train.epochs": 2, "train.batch": 2, "train.workers": 0,
                          "train.close_mosaic": 0})
    effective.update(dict(overrides or {}))
    # project.root=".."：配置在 <root>/configs/ 里，故指回临时项目根。
    config_path = write_config(
        root / "configs" / "project.yaml",
        project_root="..",
        data_root="data",
        scope=scope,
        expected_train=n_train,
        expected_val=n_val,
        # effective 里先放 smoke 收口参数，再放调用方覆盖（后者优先）。
        overrides=effective,
    )
    return TempProject(root, config_path, dataset)


# ---------------------------------------------------------------------------
# fake Ultralytics objects
# ---------------------------------------------------------------------------
class FakeBoxes:
    """模仿 ``ultralytics.engine.results.Boxes`` 的最小接口。

    推理/评测引擎只用到 xyxy、conf、cls 三个数组和 len()，因此只实现这些；
    故意不加用不到的属性，避免夹具比真货还“全能”而掩盖问题。
    """

    def __init__(self, xyxy: Sequence[Sequence[float]], conf: Sequence[float],
                 cls: Sequence[int]):
        """把三组输入统一成 float32 numpy 数组。"""
        # reshape(-1, 4)：接受空列表或 N 行 4 列，统一成 (N, 4)。
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    def __len__(self) -> int:
        """检测框数量（与 Ultralytics 一样取行数）。"""
        return int(self.xyxy.shape[0])


class FakeResult:
    """模仿单张图片的 ``ultralytics.engine.results.Results``。

    参数：
        boxes: FakeBoxes 或 None（None 表示这张图没有结果对象可用）。
        orig_shape: 原图 (高, 宽)，默认 (48, 64)，与 make_dataset 的默认尺寸一致。
        path: 图片路径字符串；测试里不要求文件真的存在。
        names: 类别表；缺省用全局 CLASS_NAMES。
        speed: 各阶段耗时；缺省给一份非零值，便于测耗时统计。
    """

    def __init__(self, boxes: FakeBoxes | None, orig_shape: tuple[int, int] = (48, 64),
                 path: str = "image.jpg", names: Mapping[int, str] | None = None,
                 speed: Mapping[str, float] | None = None):
        """保存结果字段；names/speed 复制成独立 dict，避免共享可变默认值。"""
        self.boxes = boxes
        self.orig_shape = orig_shape
        self.path = path
        # dict(...) 复制一份：调用方后续改自己的 dict 不会影响结果对象。
        self.names = dict(names or {index: name for index, name in enumerate(CLASS_NAMES)})
        # 三段耗时都非零，方便测推理阶段的耗时统计。
        self.speed = dict(speed or {"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5})

    def plot(self):  # pragma: no cover - only used if a caller still calls plot()
        """故意抛错：uavdet 必须用自己的绘制引擎，不能调 result.plot()。"""
        raise AssertionError("uavdet must annotate with its own engine, not result.plot()")


class FakePredictModel:
    """推理引擎用的伪模型：既可调用，也提供 ``predict``。

    每次调用都把 kwargs 记进 ``calls``，测试据此断言引擎传了哪些参数
    （imgsz/conf/iou/device 等）；返回预置的 FakeResult 列表，没有预置时
    返回一张“零检测”的结果。
    """

    def __init__(self, results: Sequence[FakeResult] | None = None,
                 names: Mapping[int, str] | None = None):
        """初始化类别表、预置结果与调用记录容器。"""
        self.names = dict(names or {index: name for index, name in enumerate(CLASS_NAMES)})
        self.results = list(results or [])
        self.calls: list[dict[str, Any]] = []
        # 别名：引擎代码里两种叫法都可能出现。
        self.predict_calls = self.calls

    def predict(self, source=None, **kwargs):
        """记录本次调用参数，返回预置结果或一张空检测图。"""
        self.calls.append(dict(kwargs, source=source))
        # 有预置结果就复制成 list 返回，避免调用方改到夹具内部状态。
        if self.results:
            return list(self.results)
        # 兜底：一张没有任何框的结果，代表“这张图没检到目标”。
        return [FakeResult(FakeBoxes([], [], []))]

    __call__ = predict


class RecordingYOLO:
    """顶替 ``ultralytics.YOLO``，用于训练阶段的测试。

    ``train(**kwargs)`` 记录全部参数，并按真实 Ultralytics 的目录约定造出
    ``save_dir``（args.yaml、results.csv、weights/best.pt、weights/last.pt）；
    ``val`` 返回预置指标（缺省 FakeMetrics）；``predict`` 返回一张伪结果。

    参数：
        weights: 权重路径字符串（只用于断言传参，不会真的加载）。
        epochs: 若给出则写进返回对象，便于检查。
        fail_train: 让 train() 抛错，用于测训练失败分支。
        fail_load: 在 __init__ 里就抛错，用于测“权重加载失败”。
        metrics: val() 要返回的指标对象。
    """

    # 类级登记表：测试可断言“最后一次构造的实例收到了什么参数”。
    instances: list["RecordingYOLO"] = []

    def __init__(self, weights: str | Path = "yolo11s.pt", *, epochs: int | None = None,
                 fail_train: bool = False, fail_load: bool = False,
                 metrics: Any = None):
        """登记参数并重置各类调用记录；fail_load 时构造即失败。"""
        # 在构造阶段失败，模拟 ultralytics 加载权重时直接抛异常。
        if fail_load:
            raise RuntimeError("cannot load weights")
        # 统一存字符串，断言时不用关心传进来的是 Path 还是 str。
        self.weights = str(weights)
        self.epochs = epochs
        self.fail_train = fail_train
        self.metrics = metrics
        self.train_kwargs: dict[str, Any] = {}
        self.val_kwargs: dict[str, Any] = {}
        self.predict_kwargs: list[dict[str, Any]] = []
        self.save_dir: Path | None = None
        self.names = {index: name for index, name in enumerate(CLASS_NAMES)}
        # 真实 YOLO 有 .trainer.save_dir；这里给一个可赋值的占位对象。
        self.trainer = SimpleNamespace(save_dir=None)
        RecordingYOLO.instances.append(self)

    # -- training ---------------------------------------------------------
    def train(self, **kwargs):
        """记录训练参数，并伪造一个完整的 Ultralytics 训练输出目录。"""
        self.train_kwargs = dict(kwargs)
        # 失败模式：先记录参数再抛错，测试可验证“失败前确实发起了训练”。
        if self.fail_train:
            raise RuntimeError("synthetic training failure")
        # 复现 Ultralytics 的 save_dir = project/name 约定。
        project = Path(kwargs.get("project") or "runs")
        name = str(kwargs.get("name") or "train")
        save_dir = project / name if name else project
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "weights").mkdir(exist_ok=True)
        # 伪造 results.csv 的行数等于请求的轮数，图表测试才能对上。
        epochs = int(kwargs.get("epochs") or 3)
        write_results_csv(save_dir / "results.csv", epochs=epochs)
        (save_dir / "args.yaml").write_text(
            yaml.safe_dump({k: str(v) for k, v in kwargs.items()}, sort_keys=False),
            encoding="utf-8")
        (save_dir / "train.log").write_text("epoch 1/1 synthetic\n", encoding="utf-8")
        # 两个权重文件内容不同，便于测“最终选了哪个权重”。
        for weight_name in ("best.pt", "last.pt"):
            (save_dir / "weights" / weight_name).write_bytes(b"synthetic-weights-" + weight_name.encode())
        self.save_dir = save_dir
        # 训练结束后 trainer.save_dir 才是真路径（与真实实现一致）。
        self.trainer = SimpleNamespace(save_dir=str(save_dir))
        return SimpleNamespace(save_dir=str(save_dir), epochs=epochs)

    # -- validation -------------------------------------------------------
    def val(self, **kwargs):
        """记录验证参数并返回预置指标（缺省 FakeMetrics）。"""
        self.val_kwargs = dict(kwargs)
        return self.metrics if self.metrics is not None else FakeMetrics()

    def predict(self, **kwargs):
        """记录预测参数，返回一张固定的单框伪结果。"""
        self.predict_kwargs.append(dict(kwargs))
        # 固定的一框一类别结果：断言时不需要关心随机性。
        return [FakeResult(FakeBoxes([[1, 2, 10, 12]], [0.9], [0]))]


class FakeMetricBox:
    """``DetMetrics.box`` 的替身：逐类固定 P/R/AP。

    参数：
        num_classes: 类别数，默认 NUM_CLASSES。
        valid: 只有这些类别 id 有真值；其余类的 P/R/AP 全置 NaN，
            模拟真实 Ultralytics 对“无 GT 类别”输出 NaN 的行为。
    """

    def __init__(self, num_classes: int = NUM_CLASSES, valid: Sequence[int] | None = None):
        """生成逐类指标数组与 4 个汇总标量。"""
        # 逐类固定值：同一份夹具每次都跑出同样数字，断言才能写死。
        self.p = np.array([0.80] * num_classes, dtype=float)
        self.r = np.array([0.70] * num_classes, dtype=float)
        self.ap50 = np.array([0.60] * num_classes, dtype=float)
        self.ap = np.array([0.40] * num_classes, dtype=float)
        # 无 GT 的类给 NaN：这正是“图上必须显示 N/A 而不是 0 柱”的输入。
        if valid is not None:
            for index in range(num_classes):
                if index not in set(valid):
                    self.p[index] = np.nan
                    self.r[index] = np.nan
                    self.ap50[index] = np.nan
                    self.ap[index] = np.nan
        # all_ap 形状 (nc, 10)，对应 10 个 IoU 阈值，只用于对齐真实结构。
        self.all_ap = np.tile(np.array([0.4] * 10, dtype=float), (num_classes, 1))
        # 汇总值用 nanmean：与 Ultralytics 一致，NaN 类别不参与平均。
        self.mp = float(np.nanmean(self.p))
        self.mr = float(np.nanmean(self.r))
        self.map50 = float(np.nanmean(self.ap50))
        self.map = float(np.nanmean(self.ap))
        # f1 与 maps 也按真实字段给出，个别摘要/渲染代码会读它们。
        self.f1 = np.array([0.75] * num_classes, dtype=float)
        self.maps = np.array([self.map50, self.map, 0.3, 0.2])


class FakeConfusionMatrix:
    """``ultralytics.utils.metrics.ConfusionMatrix`` 的替身。

    矩阵形状 (nc+1, nc+1)：行是真值、列是预测，最后一行/列是 background。
    对角线上放“正确分类”，再固定写 4 个错分格，用于测矩阵方向与归一化。
    """

    def __init__(self, nc: int = NUM_CLASSES):
        """按真实布局填出 (nc+1)x(nc+1) 的整数混淆矩阵。"""
        self.nc = nc
        self.matrix = np.zeros((nc + 1, nc + 1), dtype=np.int64)
        # 对角：每类正确分类的数量（故意各不相同，便于发现行列转置）。
        for index in range(nc):
            self.matrix[index, index] = 10 + index
        # 背景判成背景：两侧都是背景，不算错分。
        self.matrix[nc, nc] = 4          # true background, predicted background
        # 固定错分样例（行=真值，列=预测）：pedestrian 被判成 people。
        self.matrix[0, 1] = 3            # pedestrian predicted as people
        self.matrix[nc, 0] = 2           # background predicted as pedestrian
        # bicycle 被漏检，判成了 background。
        self.matrix[2, nc] = 1           # bicycle missed


class FakeCurve:
    """一条原生曲线：x/y 转成 float 数组，附带坐标轴标签。"""

    def __init__(self, x: Any, y: Any, xlabel: str = "x", ylabel: str = "y"):
        """保存曲线点与轴标签；输入可以是 list，也可以是 ndarray。"""
        # asarray(dtype=float)：调用方可以传 list 或 ndarray，这里统一。
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.xlabel = xlabel
        self.ylabel = ylabel


class FakeCurves(list):
    """曲线列表 + ``names``（模拟 Ultralytics 曲线集合带类别名）。"""

    # 继承 list：真对象是 list 子类，渲染代码会直接遍历它。
    def __init__(self, curves: Iterable[FakeCurve], names: Mapping[int, str]):
        """继承 list，既能直接遍历，又带类别表属性。"""
        super().__init__(curves)
        self.names = dict(names)


class FakeMetrics:
    """``ultralytics.utils.metrics.DetMetrics`` 的替身。

    一次性提供渲染代码会用到的全部字段：names、box、speed、confusion_matrix、
    nt_per_class/nt_per_image、curves/curves_results、results_dict、save_dir。

    curves 按 Ultralytics 的顺序放四组曲线：每类的 PR 曲线（x=recall），
    以及 P/Recall/F1 随 confidence 变化的三组曲线。
    """

    def __init__(self, num_classes: int = NUM_CLASSES, valid: Sequence[int] | None = None):
        """装配整套假指标：汇总值、混淆矩阵、逐类计数与四组曲线。"""
        # 类别表用全局固定顺序，与配置校验里要求的一致。
        self.names = {index: name for index, name in enumerate(CLASS_NAMES)}
        self.box = FakeMetricBox(num_classes, valid)
        # 含 loss 字段：真实 DetMetrics.speed 里也有它。
        self.speed = {"preprocess": 1.2, "inference": 8.5, "postprocess": 0.7, "loss": 0.0}
        self.confusion_matrix = FakeConfusionMatrix(num_classes)
        # 逐类真值数量递减：测试可据此核对每类的样本数。
        self.nt_per_class = np.array([100 - 5 * index for index in range(num_classes)], dtype=int)
        # 每图目标数的分布（真实字段里是数组，这里给 3 个样本）。
        self.nt_per_image = np.array([5, 4, 3], dtype=int)
        # Native curves: PR + P/R/F1 versus confidence.
        # 曲线网格：recall 与 conf 都取 0-1 上的 50 个点。
        recall = np.linspace(0, 1, 50)
        conf = np.linspace(0, 1, 50)
        curves = []
        # 第 1 组：每类 PR 曲线（Recall -> Precision），类别越靠后整体越差。
        for class_id in range(num_classes):
            curves.append(FakeCurve(recall, recall * (0.9 - 0.01 * class_id), "Recall", "Precision"))
        # 第 2 组：每类 Precision 随 confidence 上升而下降。
        for class_id in range(num_classes):
            curves.append(FakeCurve(conf, np.clip(1.0 - conf * (0.1 + 0.01 * class_id), 0, 1),
                                    "Confidence", "Precision"))
        # 第 3 组：每类 Recall 随 confidence 上升而下降。
        for class_id in range(num_classes):
            curves.append(FakeCurve(conf, np.clip(0.95 - conf * 0.2, 0, 1), "Confidence", "Recall"))
        # 第 4 组：每类 F1 关于 confidence 的单峰曲线，峰值位置随类别右移。
        for class_id in range(num_classes):
            f1 = 2 * (0.9 - 0.01 * class_id) / (1 + (0.9 - 0.01 * class_id))
            curves.append(FakeCurve(conf, np.interp(conf, [0, 0.5 + 0.01 * class_id, 1],
                                                    [0.0, f1, 0.0]), "Confidence", "F1"))
        # FakeCurves 带 names，渲染代码可以按类别取名字。
        self.curves = FakeCurves(curves, self.names)
        # 真对象里是 list；这里留空，渲染代码不依赖它的内容。
        self.curves_results: list[Any] = []
        # 键名必须与 Ultralytics 完全一致，渲染/摘要按字符串取值。
        self.results_dict = {"metrics/precision(B)": self.box.mp,
                             "metrics/recall(B)": self.box.mr,
                             "metrics/mAP50(B)": self.box.map50,
                             "metrics/mAP50-95(B)": self.box.map}
        # 不落盘：只提供属性，避免测试写出多余目录。
        self.save_dir = ""


class FakeValidator:
    """``DetectionValidator`` 的替身：调用即返回指标对象。"""

    def __init__(self, metrics: Any = None):
        """保存指标对象；不传时现场造一份 FakeMetrics。"""
        # 允许传入自定义指标；不传则现场造一份默认 FakeMetrics。
        self.metrics = metrics if metrics is not None else FakeMetrics()

    def __call__(self, *args, **kwargs):
        """返回指标对象，模拟 validator(model=...) 的调用结果。"""
        return self.metrics


# ---------------------------------------------------------------------------
# fake run with the real on-disk schema
# ---------------------------------------------------------------------------
# results.csv 表头：必须与 Ultralytics 逐字一致，图表代码按列名取值。
RESULTS_COLUMNS = (
    "epoch", "time",
    "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "metrics/precision(B)", "metrics/recall(B)",
    "metrics/mAP50(B)", "metrics/mAP50-95(B)",
    "val/box_loss", "val/cls_loss", "val/dfl_loss",
    "lr/pg0", "lr/pg1", "lr/pg2",
)


def write_results_csv(path: str | Path, epochs: int = 12, start_epoch: int = 1,
                      seed: int = 0) -> Path:
    """写一份合成的 Ultralytics ``results.csv``：loss 单调降、指标单调升。

    参数：
        path: 目标 CSV 路径。
        epochs: 行数。
        start_epoch: 第一行的 epoch 值。
        seed: 噪声种子，固定后可复现。

    返回：写入后的 Path。
    """
    rng = random.Random(seed)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 先攒成二维列表再一次性写盘，避免留下半截文件。
    rows = []
    elapsed = 0.0
    for step in range(epochs):
        # progress 从 1/epochs 走到 1，下面所有曲线都按这个比例线性变化。
        epoch = start_epoch + step
        progress = (step + 1) / epochs
        # 累计耗时近似“每轮 45 秒 ± 抖动”。
        elapsed += 45.0 + rng.uniform(-2, 2)
        # 列顺序与 RESULTS_COLUMNS 一一对应。
        rows.append([
            epoch, round(elapsed, 3),
            # 训练 loss 随进度下降，并叠加小噪声（避免曲线完全平滑而掩盖 bug）。
            round(2.0 - 1.0 * progress + rng.uniform(-0.02, 0.02), 5),
            round(1.5 - 0.9 * progress + rng.uniform(-0.02, 0.02), 5),
            round(1.3 - 0.5 * progress + rng.uniform(-0.02, 0.02), 5),
            # 指标随进度上升：precision/recall/mAP50/mAP50-95 四条都递增。
            round(0.45 + 0.35 * progress, 5),
            round(0.35 + 0.30 * progress, 5),
            round(0.20 + 0.23 * progress, 5),
            round(0.10 + 0.15 * progress, 5),
            round(1.9 - 0.8 * progress, 5),
            round(1.4 - 0.7 * progress, 5),
            round(1.2 - 0.4 * progress, 5),
            # 学习率随进度线性衰减，最后一轮接近 0。
            0.01 * (1 - progress) + 0.0001, 0.01 * (1 - progress), 0.01 * (1 - progress),
        ])
    # newline=""：换行交给 csv 模块决定，和真实文件保持一致。
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        # 表头：epoch 之外直接复用 RESULTS_COLUMNS 的其余列。
        writer.writerow(["epoch"] + [c for c in RESULTS_COLUMNS[1:]])
        writer.writerows(rows)
    return target


def make_per_class_csv(path: str | Path, valid: Sequence[int] | None = None) -> Path:
    """写 per_class.csv：有真值的类给数值，没有真值的类写 N/A。

    参数：
        path: 目标 CSV 路径。
        valid: 有真值的类别 id 列表；None 表示全部类都有真值。

    为什么要有 N/A：真实产物里“该类无 GT”必须与“AP=0”严格区分，图表测试
    据此断言“无 GT 的类不会被画成 0 柱”。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 转成 set：下面逐类判断是否属于“有真值”的集合。
    valid_set = set(range(NUM_CLASSES) if valid is None else valid)
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        # 表头与真实产物一致，渲染代码按列名读取。
        writer.writerow(["class_id", "class_name", "num_gt", "precision", "recall", "ap50", "ap50_95"])
        for index, name in enumerate(CLASS_NAMES):
            if index in valid_set:
                # 有真值：数值随类别编号缓慢下降，方便肉眼核对。
                writer.writerow([index, name, 120 - 8 * index, f"{0.8 - 0.01 * index:.4f}",
                                 f"{0.7 - 0.02 * index:.4f}", f"{0.6 - 0.03 * index:.4f}",
                                 f"{0.4 - 0.02 * index:.4f}"])
            else:
                # 无真值：num_gt=0 且四个指标全部写 N/A（不是 0）。
                writer.writerow([index, name, 0, "N/A", "N/A", "N/A", "N/A"])
    return target


def make_curves_npz(path: str | Path, num_classes: int = NUM_CLASSES,
                    points: int = 40) -> Path:
    """写 curves.npz：每类的 PR 曲线与 P/Recall/F1-置信度曲线。

    数组形状统一为 (num_classes + 1, points)：前 num_classes 行是各类，
    最后一行是“各类平均”（渲染代码用 mean_row_index 找到它）。
    valid_classes 默认全 True。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    recall = np.linspace(0.0, 1.0, points)
    conf = np.linspace(0.0, 1.0, points)
    # 多留一行给“各类平均”，因此行数是 num_classes + 1。
    pr = np.zeros((num_classes + 1, points), dtype=float)
    f1 = np.zeros((num_classes + 1, points), dtype=float)
    p_conf = np.zeros((num_classes + 1, points), dtype=float)
    r_conf = np.zeros((num_classes + 1, points), dtype=float)
    for index in range(num_classes):
        # PR：precision 随 recall 增大而下降，类别编号越大整体越差。
        pr[index] = np.clip(0.9 - 0.01 * index - 0.3 * recall ** 2, 0, 1)
        # F1：关于 confidence 的单峰曲线，峰值约在 conf=0.5。
        f1[index] = np.clip(0.2 + 0.9 * np.sin(np.pi * conf) * (1 - 0.03 * index), 0, 1)
        # P 随 confidence 上升而下降。
        p_conf[index] = np.clip(0.95 - 0.4 * conf * (1 + 0.02 * index), 0, 1)
        # Recall 随 confidence 上升而下降。
        r_conf[index] = np.clip(0.95 - 0.6 * conf * (1 + 0.02 * index), 0, 1)
    # 最后一行放各类平均，对应 curves_meta.json 里的 mean_row_index。
    pr[num_classes] = pr[:num_classes].mean(axis=0)
    f1[num_classes] = f1[:num_classes].mean(axis=0)
    p_conf[num_classes] = p_conf[:num_classes].mean(axis=0)
    r_conf[num_classes] = r_conf[:num_classes].mean(axis=0)
    # 本夹具默认所有类都有真值；要测 N/A 时由调用方另改 per_class.csv。
    valid = np.ones(num_classes, dtype=bool)
    # 压缩存储，读回时用 np.load 即可还原数组。
    np.savez_compressed(target, recall=recall, conf=conf, pr_precision=pr, f1=f1,
                        p_conf=p_conf, r_conf=r_conf, valid_classes=valid)
    return target


def make_metrics_json(path: str | Path, *, scope: str = "formal", split: str = "val",
                      num_images: int = 2, num_instances: int = 4,
                      weights_sha256: str = "0" * 64,
                      dataset_manifest_sha256: str = "1" * 64,
                      data_view_root: str | None = None) -> dict[str, Any]:
    """写 metrics.json：字段与真实评测产物同名同义。

    包含指标本体（map50/map50_95/precision/recall）、评测参数（imgsz/conf/
    iou/max_det/FP32）、溯源哈希（权重与数据清单）、PR 定义、状态与警告，
    以及 cases 与 speed_ms 两个附加块。

    返回：写入的 payload（测试可直接复用它做断言）。
    """
    payload = {
        # run_id 从路径反推：path 形如 <run>/evaluation/metrics.json。
        "run_id": Path(path).parent.parent.name,
        "scope": scope,
        "split": split,
        "num_images": num_images,
        "num_instances": num_instances,
        # 哈希用占位串：只校验“有没有记录”，不校验真实权重。
        "weights_sha256": weights_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "evaluator_name": "ultralytics.DetectionValidator",
        "evaluator_version": "8.3.test",
        "imgsz": 640,
        "conf": 0.001,
        "iou_nms": 0.7,
        "max_det": 300,
        "precision_mode": "FP32",
        # 指标取到小数点后多位：D01 要求展示层乘 100 一次，得到 42.992。
        "map50": 0.42992,
        "map50_95": 0.25111,
        "precision": 0.78123,
        "recall": 0.65234,
        # PR 定义写清楚，报告可原样引用（英文，因为图注必须英文）。
        "pr_definition": "native Ultralytics detection validator: per-class precision/recall "
                         "curves integrated at IoU=0.70, confidence swept over the full range",
        "status": "ok",
        "warnings": [],
        "image_ids_digest": "2" * 64,
        # 可选字段；缺省为 None，用于测“图片路径回退到数据视图根目录”。
        "data_view_root": data_view_root,
        # 案例面板用的展示阈值与 TP/FP/FN 计数。
        "cases": {"conf": 0.25, "iou": 0.5, "tp": 3, "fp": 1, "fn": 1},
        # 三段耗时 + total，供性能表使用。
        "speed_ms": {"preprocess": 1.2, "inference": 8.5, "postprocess": 0.7, "total": 10.4},
    }
    write_json_atomic(path, payload)
    return payload


def make_predictions_jsonl(path: str | Path, image_paths: Sequence[Path],
                           gt_rows: Sequence[Sequence[tuple[int, tuple[float, float, float, float]]]] | None = None,
                           ) -> tuple[Path, Path]:
    """写一对 predictions.jsonl / ground_truth.jsonl。

    参数：
        path: predictions.jsonl 的路径；ground_truth.jsonl 写在同目录。
        image_paths: 图片路径列表（会真实读取宽高）。
        gt_rows: 与图片一一对应的真值框，元素是 (class_id, (x1,y1,x2,y2))。

    做法：每张图把真值框整体平移 1 像素当作预测，IoU 仍高于 0.5，因此必然
    匹配成 TP；这样定性图（F11）与指标核对都有确定的输入。

    返回：(predictions 路径, ground_truth 路径)。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 真值文件固定与预测文件同目录、同命名风格。
    gt_target = target.with_name("ground_truth.jsonl")
    pred_lines: list[dict[str, Any]] = []
    gt_lines: list[dict[str, Any]] = []
    # 延迟导入 PIL：只在真的需要读图尺寸时才付导入成本。
    from PIL import Image

    for index, image in enumerate(image_paths):
        # 允许调用方传 str。
        image = Path(image)
        # 用真实图片尺寸填充记录，保证下游裁剪/换算不会越界。
        with Image.open(image) as handle:
            width, height = handle.size
        # 超出 gt_rows 长度时给空列表，代表这张图没有真值框。
        boxes = gt_rows[index] if gt_rows is not None and index < len(gt_rows) else []
        gt_objects = [
            {"class_id": int(cls), "class_name": CLASS_NAMES[int(cls)],
             "xyxy": [float(v) for v in xyxy]}
            for cls, xyxy in boxes
        ]
        detections = []
        # 每个真值框派生一个“几乎正确”的预测框。
        for cls, xyxy in boxes:
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            # A near-perfect prediction plus a small shift keeps IoU above 0.5.
            detections.append({
                "class_id": int(cls), "class_name": CLASS_NAMES[int(cls)],
                # 置信度逐框递减，但都高于展示阈值 0.25。
                "confidence": 0.9 - 0.01 * len(detections),
                "xyxy": [x1 + 1.0, y1 + 1.0, x2 + 1.0, y2 + 1.0],
            })
        # 预测行：图片标识 + 尺寸 + 检测列表 + 单图耗时。
        pred_lines.append({
            "image_id": image.stem, "source": str(image), "source_rel": f"images/val/{image.name}",
            "width": width, "height": height, "num_detections": len(detections),
            "detections": detections,
            "timing": {"total_ms": 10.0 + index},
        })
        # 真值行：结构相近，但没有 confidence/timing。
        gt_lines.append({
            "image_id": image.stem, "source": str(image), "source_rel": f"images/val/{image.name}",
            "width": width, "height": height, "num_objects": len(gt_objects),
            "objects": gt_objects,
        })
    # 原子写：先写临时文件再改名，失败不会留半截 JSONL。
    write_text_atomic(target, "\n".join(json.dumps(row, ensure_ascii=False) for row in pred_lines) + "\n")
    write_text_atomic(gt_target, "\n".join(json.dumps(row, ensure_ascii=False) for row in gt_lines) + "\n")
    return target, gt_target


def make_cases_json(path: str | Path, image_ids: Sequence[str], failure_ids: Sequence[str] = ()) -> dict[str, Any]:
    """写 cases.json：成功案例与失败案例的选择结果。

    参数：
        path: 目标路径。
        image_ids: 选为“成功案例”的图片 id。
        failure_ids: 选为“失败案例”的图片 id；为空时退化成用第一张成功案例。

    返回：写入的 payload。

    说明：reason/selection_rules 用英文，因为它们会被渲染进图注，图注必须英文。
    """
    payload = {
        "created_at": "2026-01-01T00:00:00+0800",
        "conf": 0.25,
        "iou": 0.5,
        # 选择规则一并落盘，事后能解释“这批案例是按什么挑出来的”。
        "selection_rules": {
            "successful": "highest matched-TP count at conf>=0.25, then densest GT",
            "failure": "has false negatives or false positives at conf>=0.25",
        },
        # 成功案例：全 TP、无 FP/FN，并记录最大置信度。
        "successful": [
            {"image_id": image_id, "reason": "all GT matched at conf>=0.25", "num_gt": 3,
             "tp": 3, "fp": 0, "fn": 0, "max_conf": 0.93}
            for image_id in image_ids
        ],
        # 失败案例带 failure_kinds，渲染端据此写“可能原因”。
        "failure": [
            {"image_id": image_id, "reason": "missed small objects", "num_gt": 4,
             "tp": 2, "fp": 1, "fn": 2, "failure_kinds": ["false_negative", "false_positive"]}
            # 没给失败图片时至少放一张，保证 F12 有内容可画。
            for image_id in (failure_ids or image_ids[:1])
        ],
    }
    write_json_atomic(path, payload)
    return payload


def make_benchmark(run: RunContext, *, num_images: int = 5, repeats: int = 3) -> dict[str, Any]:
    """在 run 的 benchmark/ 下写测速产物。

    写出 timings.csv（每次重复的逐图耗时）、summary.json（统计量）与
    image_list.json（参与测速的图片 id）。

    参数：
        run: 运行上下文（目录取自 run.benchmark_dir）。
        num_images: 参与测速的图片数。
        repeats: 每张图重复测几轮。

    返回：写出的 summary dict。
    """
    benchmark_dir = run.benchmark_dir
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    # 固定种子：耗时抖动可复现，summary 里的统计值也是确定的。
    rng = random.Random(0)
    # 外层重复、内层图片，与真实测速脚本的行序一致。
    for repeat in range(repeats):
        for index in range(num_images):
            rows.append([repeat, index, f"img_{index:04d}", round(9.0 + rng.uniform(-0.8, 0.8), 4)])
    write_text_atomic(
        benchmark_dir / "timings.csv",
        "repeat,index,image_id,ms\n" + "\n".join(",".join(str(v) for v in row) for row in rows) + "\n",
    )
    # 取出第 4 列（ms），用于算 mean/p50/p95/fps。
    values = np.array([row[3] for row in rows])
    # 记录“在什么条件下测的”，避免耗时脱离上下文。
    summary = {
        "run_id": run.run_id,
        "weights_sha256": "0" * 64,
        "device": "cpu",
        "effective_device": "cpu",
        "imgsz": 640,
        "conf": 0.25,
        "iou": 0.7,
        "max_det": 300,
        "num_images": num_images,
        "warmup": 5,
        "repeats": repeats,
        "batch": 1,
        "half": False,
        # 统计量：均值、中位数、95 分位与 FPS（由均值倒数换算）。
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "fps": float(1000.0 / values.mean()),
        # 明确计时边界：从解码后原图到结构化结果，避免把预处理算重。
        "timing_scope": "decoded original image -> preprocess -> model -> postprocess -> structured result",
        "hardware": {"platform": "test", "device": "cpu"},
    }
    write_json_atomic(benchmark_dir / "summary.json", summary)
    # 记录参与测速的图片 id，保证“平均耗时对应哪批图”可查。
    write_json_atomic(benchmark_dir / "image_list.json", {"images": [f"img_{i:04d}" for i in range(num_images)]})
    return summary


def make_fake_run(project: TempProject, run_id: str = "test_run", *,
                  scope: str | None = None,
                  with_train: bool = True, with_evaluation: bool = True,
                  with_benchmark: bool = True,
                  valid_classes: Sequence[int] | None = None,
                  epochs: int = 12,
                  config_extra: Mapping[str, Any] | None = None) -> RunContext:
    """造一个布局正确、各产物 schema 正确的“假运行”。

    参数：
        project: TempProject，提供配置与数据集。
        run_id: 运行目录名。
        scope: 覆盖 config 里的 scope（None 表示沿用配置）。
        with_train/with_evaluation/with_benchmark: 只造需要的阶段，
            用于测“产物缺失”的分支。
        valid_classes: 哪些类有真值；其余类在 per_class.csv 里写 N/A。
        epochs: 伪造 results.csv 的轮数。
        config_extra: 额外的点号覆盖。

    返回：已填好产物的 RunContext。

    关键约定：audit 阶段用**真实的** audit_dataset 生成，因此统计数字与真实
    产物同源；train/evaluation/benchmark 的产物按真实 schema 手写，
    不经过训练代码。
    """
    # 先拿到（可能带覆盖的）配置，再用它打开 run 目录。
    config = project.config(config_extra)
    # 建目录 + manifest：后面各阶段都是写进真实的磁盘结构。
    run = open_run(config, run_id)

    # -- audit --------------------------------------------------------------
    # 审计阶段：真实跑一遍 audit_dataset，并把它落盘到 audit/。
    begin_stage(run, "audit")
    audit = audit_dataset(config)
    save_audit(audit, run)
    # 阶段置为 complete，并把清单摘要写进 manifest（真实阶段也会这么做）。
    complete_stage(run, "audit", status=audit["status"],
                   manifest_digest=audit["manifest_digest"],
                   num_images=audit["totals"]["num_images"])

    # -- train --------------------------------------------------------------
    # 训练阶段：只造 Ultralytics 会写的几类文件，不跑训练。
    if with_train:
        begin_stage(run, "train")
        run.train_dir.mkdir(parents=True, exist_ok=True)
        # results.csv 的行数决定图表里有多少个 epoch 点。
        write_results_csv(run.train_dir / "results.csv", epochs=epochs)
        # args.yaml 记录训练参数；这里只放几个关键键。
        (run.train_dir / "args.yaml").write_text(
            yaml.safe_dump({"epochs": epochs, "imgsz": 640, "batch": 4, "optimizer": "SGD"}),
            encoding="utf-8")
        (run.train_dir / "train.log").write_text("synthetic training log\n", encoding="utf-8")
        # best.pt/last.pt 是假字节，只用于测“有哈希、可区分”。
        (run.train_dir / "weights").mkdir(exist_ok=True)
        for name in ("best.pt", "last.pt"):
            (run.train_dir / "weights" / name).write_bytes(b"synthetic-" + name.encode())
        # 阶段摘要记录最佳权重相对路径与已完成轮数。
        complete_stage(run, "train", best_weights="train/weights/best.pt",
                       epochs_done=epochs)

    # -- evaluation ---------------------------------------------------------
    # 评测阶段：重写 val 图片，并写出一整套评测产物（指标/逐类/曲线/混淆矩阵/案例）。
    if with_evaluation:
        begin_stage(run, "evaluation")
        eval_dir = run.evaluation_dir
        eval_dir.mkdir(parents=True, exist_ok=True)
        # 排序后遍历：目录遍历顺序不稳定，排序保证产物顺序可复现。
        images = sorted(project.dataset["images"]["val"].glob("*.jpg"))
        # 用已知尺寸重写每张 val 图，让断言不依赖 make_dataset 的像素细节。
        for index, image in enumerate(images):
            width = project.dataset["width"]
            height = project.dataset["height"]
            write_png(image, width, height, colour=(30 + index * 20, 80, 120),
                      seed=100 + index)
        # 两张图分别给 2 个、1 个真值框，覆盖多框与单框两种情况。
        gt_rows = [
            [(0, (6.0, 6.0, 18.0, 18.0)), (3, (28.0, 20.0, 46.0, 36.0))],
            [(3, (4.0, 4.0, 20.0, 20.0))],
        ]
        # 预测与真值成对写出，且预测都平移 1px、必然匹配成 TP。
        make_predictions_jsonl(eval_dir / "predictions.jsonl", images, gt_rows)
        # metrics.json 里的数据清单哈希取自真实审计结果。
        make_metrics_json(eval_dir / "metrics.json", scope=scope or config["scope"],
                          num_images=len(images), num_instances=3,
                          dataset_manifest_sha256=str(audit["manifest_digest"]))
        # valid_classes 之外的类写 N/A，用于测“无 GT 不画 0 柱”。
        make_per_class_csv(eval_dir / "per_class.csv", valid=valid_classes)
        # 原生曲线数组是 F09/F10 的数据源。
        make_curves_npz(eval_dir / "curves.npz")
        # 曲线元数据：数组轴含义、单位、平均行下标与有效类别。
        write_json_atomic(eval_dir / "curves_meta.json", {
            "source": {"evaluator": "ultralytics.DetectionValidator", "version": "8.3.test"},
            "class_order": list(CLASS_NAMES),
            "mean_row_index": NUM_CLASSES,
            "smoothing": "native curves, no extra smoothing applied",
            "arrays": {
                "recall": {"axes": ["point"], "units": "fraction 0-1"},
                "conf": {"axes": ["point"], "units": "fraction 0-1"},
                "pr_precision": {"axes": ["class+mean", "recall"], "units": "fraction 0-1"},
                "f1": {"axes": ["class+mean", "conf"], "units": "fraction 0-1"},
                "p_conf": {"axes": ["class+mean", "conf"], "units": "fraction 0-1"},
                "r_conf": {"axes": ["class+mean", "conf"], "units": "fraction 0-1"},
                "valid_classes": {"axes": ["class"], "units": "bool"},
            },
            "valid_classes": [index for index in range(NUM_CLASSES)
                              if valid_classes is None or index in set(valid_classes)],
        })
        # 混淆矩阵：与 FakeConfusionMatrix 同样的固定布局（行=真值，列=预测）。
        base = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)
        for index in range(NUM_CLASSES):
            base[index, index] = 10 + index
        base[NUM_CLASSES, NUM_CLASSES] = 4
        base[0, 1] = 3
        base[NUM_CLASSES, 0] = 2
        base[2, NUM_CLASSES] = 1
        # 只存原始计数；GT 归一化留到绘图时做。
        np.savez_compressed(eval_dir / "confusion_matrix.npz", matrix=base)
        # 矩阵方向/背景下标/阈值都写清楚，图上的标注才有依据。
        write_json_atomic(eval_dir / "confusion_meta.json", {
            "true_axis": "row", "pred_axis": "column", "background_index": NUM_CLASSES,
            "class_order": list(CLASS_NAMES), "conf": 0.001, "iou": 0.7,
            "normalization": "raw integer counts; GT-normalised only at plot time",
            "source_version": "8.3.test",
        })
        # 前两张图当成功案例，第一张再当失败案例，保证 F11/F12 都有内容。
        make_cases_json(eval_dir / "cases.json",
                        [image.stem for image in images[:2]],
                        [images[0].stem] if images else [])
        # 阶段摘要里的 map50 与 metrics.json 保持一致。
        complete_stage(run, "evaluation", map50=0.42992, map50_95=0.25111,
                       num_images=len(images))

    # -- benchmark ----------------------------------------------------------
    if with_benchmark:
        begin_stage(run, "benchmark")
        # 测速产物由 make_benchmark 一次写全。
        make_benchmark(run)
        complete_stage(run, "benchmark", mean_ms=9.4)

    return run


# ---------------------------------------------------------------------------
# misc assertions used by several test modules
# ---------------------------------------------------------------------------
class TempDirTestCase(unittest.TestCase):
    """带“每个测试一个临时目录”的 unittest 基类。"""

    def setUp(self) -> None:
        """为本测试创建临时目录，并暴露成 self.tmp_path。"""
        # TemporaryDirectory 即使测试失败也会在 tearDown 时清理。
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        """清理临时目录（测试失败时也会走到这里）。"""
        # cleanup() 递归删除，避免 /tmp 里堆满测试残留。
        self._tmp.cleanup()

    def project(self, name: str = "proj", **kwargs: Any) -> TempProject:
        """在当前临时目录下建一个子项目（默认名字 proj）。"""
        return make_project(self.tmp_path / name, **kwargs)


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """把 CSV 读成 dict 行列表（键取自表头）。"""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha_tree(root: str | Path) -> dict[str, str]:
    """对 root 下每个文件算 sha256，键是相对 POSIX 路径。"""
    # 局部导入：只有做哈希断言时才需要 artifacts 模块。
    from uavdet.artifacts import sha256_file

    base = Path(root)
    return {
        # rglob("*") 递归遍历并排序，保证 dict 键顺序稳定。
        path.relative_to(base).as_posix(): sha256_file(path)
        for path in sorted(base.rglob("*"))
        if path.is_file()
    }


def assert_jsonl_parses(testcase: unittest.TestCase, path: str | Path) -> list[dict[str, Any]]:
    """逐行解析 JSONL，返回解析后的对象列表。

    说明：解析失败不抛 JSONDecodeError，而是转成 testcase.fail 并带出行号，
    这样报错信息里能直接看到是哪一行坏了。
    """
    testcase.assertTrue(Path(path).exists(), f"{path} missing")
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            # 跳过空行（末尾换行、手工编辑留下的空行）。
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:  # pragma: no cover - failure path
                testcase.fail(f"{path}:{line_no} is not valid JSON: {exc}")
    return rows


def matrix_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """转发到 uavdet.types.bbox_iou：测试与实现共用同一个 IoU 定义。"""
    return uav_types.bbox_iou(a, b)


# 导出清单：测试模块通过 tests.helpers.X 访问这些夹具。
__all__ = [
    "PROJECT_ROOT",
    "TempProject",
    "TempDirTestCase",
    "make_dataset",
    "write_config",
    "make_project",
    "write_png",
    "write_label",
    "default_rows",
    "FakeBoxes",
    "FakeResult",
    "FakePredictModel",
    "RecordingYOLO",
    "FakeMetrics",
    "FakeMetricBox",
    "FakeCurve",
    "FakeCurves",
    "FakeConfusionMatrix",
    "FakeValidator",
    "write_results_csv",
    "make_fake_run",
    "make_per_class_csv",
    "make_curves_npz",
    "make_metrics_json",
    "make_predictions_jsonl",
    "make_cases_json",
    "make_benchmark",
    "read_csv_rows",
    "sha_tree",
    "assert_jsonl_parses",
    "matrix_iou",
]
