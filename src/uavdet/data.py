"""数据集审计（只读）与可写数据视图（副本）。

职责
----
1. :func:`audit_dataset` —— 对仓库自带的 VisDrone 副本做**只读**巡检：图像/标签
   配对、图像可解码性、类别与坐标合法性、空标签、每类计数、单图目标数、目标相对
   面积分布，以及 split 内与跨 split 的**内容重复**。
2. :func:`prepare_dataset_view` —— 把审计通过的（``scope=smoke`` 时再按确定性规则
   抽样）文件复制到 ``workspace/data_views/<digest>_<scope>``，并生成指到该副本的
   ``data.yaml``。

为什么要有“数据视图”这一层
--------------------------
Ultralytics 训练时会往标签目录旁边写标签缓存（``*.cache``），也可能反过来改写文件。
原始 ``dataset_visdrone/`` 必须保持只读、可复核，因此训练库拿到的**永远是副本**：
原目录只以只读方式打开，视图是另建的拷贝目录。

输入输出
--------
* 输入：解析后的配置（``data.*`` 段、``scope``、``train.seed``、``project.workspace_root``）
  以及 :class:`~uavdet.types.RunContext`；
* 输出：一个 JSON 安全的审计 dict（由 :func:`save_audit` 落盘为
  ``audit/data_manifest.json`` / ``audit/dataset_stats.json`` / ``audit/issues.csv`` /
  ``audit/label_repairs.csv``），以及数据视图目录（``data.yaml`` + ``view_manifest.json``）。

关键概念
--------
* **YOLO 标签行**：``cls cx cy w h``，后四个坐标都是**相对图像宽高的归一化值**；
* **退化框**（degenerate）：``w <= 0`` 或 ``h <= 0``，零像素面积，没有任何目标语义；
  这是唯一允许被 ``drop_degenerate_boxes`` 修复策略删掉的行；
* **相对面积**：``w_norm * h_norm``（等价于像素面积占比），用 log10 等距分箱，
  因为无人机视角下目标面积跨越好几个数量级；
* **manifest_digest**：只对 ``(split, image_id, image_sha256, label_sha256)`` 求哈希，
  所以只要数据内容不变，digest 就不变 → 数据视图可以安全复用而不用重新拷贝。

与其他模块的关系
----------------
* :mod:`uavdet.artifacts` 提供原子写（``write_json_atomic`` 等）与 SHA256 工具；
* :mod:`uavdet.types` 提供**固定不重排**的 ``CLASS_NAMES`` / ``NUM_CLASSES`` 与
  ``DataError`` / ``RunContext``；
* figures 的 F01–F03 只读 ``dataset_stats.json`` 里的统计数字，绝不重新扫原数据集。

原始输入目录**永不写入**：审计只以只读方式打开文件，视图是独立的拷贝。
"""

from __future__ import annotations

import csv
import hashlib
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from .artifacts import (
    now_iso,
    read_json,
    sha256_file,
    write_json_atomic,
    write_text_atomic,
)
from .types import (
    CLASS_NAMES,
    NUM_CLASSES,
    DataError,
    RunContext,
)

__all__ = [
    "IMAGE_SUFFIXES",
    "LABEL_TOLERANCE",
    "audit_dataset",
    "save_audit",
    "load_audit",
    "dataset_stats",
    "prepare_dataset_view",
    "load_view_manifest",
    "view_split_entries",
    "split_dir_paths",
    "read_image_size",
    "label_row_to_xyxy",
    "normalized_box_to_pixels",
    "dataset_manifest_digest",
    "LabelLine",
    "LABEL_REPAIR_POLICIES",
]

# 允许被当作图像的后缀（统一转小写后比较，兼容 Windows 图片扩展名大小写混用）。
IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
# 归一化坐标的边界容差：浮点往返会产生 1e-17 量级的毛刺，严格 0/1 边界会误报；
# 在 2000 像素宽的图上 1e-6 只对应约 0.002 像素，足以吸收标注工具/格式转换
# 带来的舍入噪声，又不会放过真正越界的框。
LABEL_TOLERANCE = 1e-6
# 标签修复策略：
#   strict                   —— 任何问题行都算错误（默认，宁可失败也不静默改数据）；
#   drop_degenerate_boxes    —— 只额外允许删除“零宽/零高”的行，且逐行记录到
#                               repairs 里，落盘为 label_repairs.csv，可审计。
LABEL_REPAIR_POLICIES = ("strict", "drop_degenerate_boxes")
# F02 相对面积分布（w_norm * h_norm）的分箱设置：两个 split 共用同一组边界，
# 箱子边界由这个文件统一决定，作图代码只读这些数字，不再自己算边界。
AREA_BIN_COUNT = 120
AREA_MIN = 1e-7
AREA_MAX = 1.0


# ---------------------------------------------------------------------------
# split resolution
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SplitPaths:
    """一个 split 的目录三元组（不可变）。

    属性:
        split: split 名，如 ``train`` / ``val``。
        images_dir: 图像目录的绝对路径。
        labels_dir: 标签目录的绝对路径（约定是 images 的同级 ``labels``）。
    """

    split: str
    images_dir: Path
    labels_dir: Path


def _read_data_yaml(data_root: Path) -> dict[str, Any]:
    """读取数据集根目录下的 ``data.yaml``（Ultralytics 约定文件）。

    参数:
        data_root: 数据集根目录。

    返回:
        YAML 内容 dict；文件不存在或内容不是 mapping 时返回空 dict。

    异常:
        DataError: 文件存在但 YAML 语法错误（此时不能猜，必须让用户修）。

    说明:
        该文件只用于**解析路径**（``path`` + ``train``/``val`` 条目），本模块不会写它。
    """
    yaml_path = data_root / "data.yaml"
    if not yaml_path.exists():
        return {}
    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise DataError(f"cannot parse {yaml_path}: {exc}") from exc
    return raw if isinstance(raw, dict) else {}


def split_dir_paths(data_root: str | Path, split: str) -> SplitPaths:
    """解析某个 split 的 ``<split>/images`` 与 ``<split>/labels`` 目录。

    参数:
        data_root: 数据集根目录。
        split: split 名；当 ``data.yaml`` 里没有同名条目时，按
            ``VisDrone2019-DET-<split>`` 的目录约定兜底。

    返回:
        :class:`SplitPaths`（两个路径都已 ``resolve()`` 成绝对路径）。

    说明:
        1. 若 ``data.yaml`` 有 ``path`` 字段：绝对路径直接用，相对路径相对 ``data_root``；
        2. 若 ``data.yaml`` 有与 split 同名的字符串条目：同样按上面规则解析出图像目录；
        3. 否则退回 ``<base>/VisDrone2019-DET-<split>/images``；
        4. 标签目录固定取“图像目录的父目录下的 labels”——这是 VisDrone 的目录布局，
           也确保标签与图像一一对应到同一个 split。
    """
    root = Path(data_root)
    meta = _read_data_yaml(root)
    base = root
    if meta.get("path"):
        # data.yaml 的 path 可能是绝对路径，也可能是相对数据集根的相对路径。
        base = (root / str(meta["path"])).resolve() if not Path(str(meta["path"])).is_absolute() else Path(str(meta["path"]))
    entry = meta.get(split)
    if isinstance(entry, str):
        # 只有字符串才当作路径；列表（一个 split 配多个目录）不在本项目的支持范围内。
        images_dir = Path(entry)
        if not images_dir.is_absolute():
            # 相对条目按 base 展开，与 Ultralytics 的解析规则保持一致。
            images_dir = base / images_dir
    else:
        # 兜底：VisDrone2019-DET 的标准目录名约定。
        images_dir = base / f"VisDrone2019-DET-{split}" / "images"
    images_dir = images_dir.resolve()
    # labels 与 images 同级：<...>/<split>/images  ↔  <...>/<split>/labels。
    labels_dir = (images_dir.parent / "labels").resolve()
    return SplitPaths(split=split, images_dir=images_dir, labels_dir=labels_dir)


# ---------------------------------------------------------------------------
# label parsing
# ---------------------------------------------------------------------------
@dataclass
class LabelLine:
    """一条非空标签行的解析结果。

    属性:
        line_no: 该行在文件中的行号（从 1 开始，空行也占号）。
        raw: 去掉首尾空白后的原始行文本（用于问题报告与修复 CSV）。
        cls: 解析出的类别 id；行不可用时保持 ``None``。
        box: ``(cls, cx, cy, w, h)``，即原始归一化五元组；行不可用时保持 ``None``。
        problem: 人类可读的问题描述；``None`` 表示该行完全可用。
        degenerate: 该行**唯一**的缺陷是否只是零宽/零高框。这种行不可用（0 像素面积），
            并且是显式的 ``drop_degenerate_boxes`` 修复策略**唯一**被允许删掉的行。

    说明:
        ``cls`` / ``box`` 只在**全部检查通过之后**才赋值，所以“有 problem 就没有
        box”这个不变量始终成立——下游不必再做二次判断。
    """

    line_no: int
    raw: str
    cls: int | None = None
    box: tuple[int, float, float, float, float] | None = None
    problem: str | None = None
    degenerate: bool = False


def _parse_label_file(path: Path) -> list[LabelLine]:
    """把一个 YOLO 标签文件解析成逐行结果列表。

    参数:
        path: ``.txt`` 标签文件路径。

    返回:
        :class:`LabelLine` 列表；空白行被跳过（但仍计入行号），每个非空行对应一项。

    异常:
        DataError: 文件读不出来（权限/编码/IO 错误）。这时无法逐行报告，直接抛。

    说明:
        逐行校验顺序是刻意的：
        1. 恰好 5 个字段（多于/少于都无法解释）；
        2. 全为数值（``int(float(x))`` 兼容写成 ``3.0`` 的类别 id）；
        3. 坐标有限（NaN/inf 会让后续所有统计变成 NaN）；
        4. 宽高为正（否则标记 ``degenerate``）；
        5. 类别 id 在 ``0..NUM_CLASSES-1``（固定类别顺序，不许漂移）；
        6. 中心点与换算后的 xyxy 都落在 [0,1]（含 ``LABEL_TOLERANCE`` 容差）。
        任何一步失败都只把问题记在 ``problem`` 上，不中断整个文件的解析，
        这样审计能把**每一个**坏位置都报出来。
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise DataError(f"cannot read label file {path}: {exc}") from exc
    results: list[LabelLine] = []
    # start=1 让 line_no 与编辑器里看到的行号一致，修复记录才能定位到具体行。
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = LabelLine(line_no=line_no, raw=line)
        results.append(item)
        parts = line.split()
        if len(parts) != 5:
            item.problem = f"line {line_no}: expected 5 values, got {len(parts)}"
            continue
        try:
            # int(float(...)) 兼容 "3"、"3.0"、"3.00" 等写法；YOLO 导出工具常混用。
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(value) for value in parts[1:])
        except ValueError:
            item.problem = f"line {line_no}: non-numeric value(s) {line!r}"
            continue
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            # NaN/inf 会污染面积直方图与分位数统计，必须在入口拦下。
            item.problem = f"line {line_no}: NaN/inf coordinate(s)"
            continue
        if w <= 0.0 or h <= 0.0:
            # 零宽/零高 = 零像素面积，几何上没有目标；单独标记以便按策略处理。
            item.problem = f"line {line_no}: non-positive box size w={w} h={h}"
            item.degenerate = True
            continue
        if cls < 0 or cls >= NUM_CLASSES:
            item.problem = f"line {line_no}: class id {cls} outside 0-{NUM_CLASSES - 1}"
            continue
        # 归一化 cxcywh → 归一化 xyxy，用于越界检查：越界标注在裁剪/缩放到 640 后
        # 几何会失真，所以本项目要求标注完全落在图内（容差见 LABEL_TOLERANCE）。
        x1, y1 = cx - w / 2.0, cy - h / 2.0
        x2, y2 = cx + w / 2.0, cy + h / 2.0
        if (
            cx < -LABEL_TOLERANCE or cx > 1 + LABEL_TOLERANCE
            or cy < -LABEL_TOLERANCE or cy > 1 + LABEL_TOLERANCE
            or x1 < -LABEL_TOLERANCE or y1 < -LABEL_TOLERANCE
            or x2 > 1 + LABEL_TOLERANCE or y2 > 1 + LABEL_TOLERANCE
        ):
            item.problem = (
                f"line {line_no}: box outside image bounds "
                f"xyxy=({x1:.4f},{y1:.4f},{x2:.4f},{y2:.4f})"
            )
            continue
        # 全部检查通过后才落地类别与框：保证“有 box 就一定可用”的不变量。
        item.cls = cls
        item.box = (cls, cx, cy, w, h)
    return results


def _duplicate_annotation_lines(rows: Sequence[tuple[int, float, float, float, float]]) -> int:
    """统计“类别与框完全相同”的重复标注行数（按多余条数计）。

    参数:
        rows: 一个图像里已通过校验的标注五元组序列。

    返回:
        多余条数之和；例如同一框写了 3 次，这里记 2。

    说明:
        四舍五入到 4 位小数再比较：归一化坐标经过不同工具往返处理会有末位浮点
        噪声（0.5000001 vs 0.5000002），严格相等会把真重复漏掉。
        重复框本身不致命（会重复计入类别计数），所以只作 warning 报告，不判失败。
    """
    seen: Counter[tuple[int, int, int, int, int]] = Counter()
    for cls, cx, cy, w, h in rows:
        key = (cls, round(cx, 4), round(cy, 4), round(w, 4), round(h, 4))
        seen[key] += 1
    return sum(count - 1 for count in seen.values() if count > 1)


def label_row_to_xyxy(cx: float, cy: float, w: float, h: float,
                      image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """把一条 YOLO 归一化行转换成原图像素坐标下的 ``xyxy``。

    参数:
        cx, cy, w, h: 归一化的中心点与宽高（YOLO 标签里的后四个值）。
        image_width, image_height: 原图像素宽高。

    返回:
        ``(x1, y1, x2, y2)``，单位为原图像素。

    异常:
        DataError: 图像尺寸非正（说明读图环节出了问题）。

    说明:
        归一化 → 像素的约定以此函数为**唯一真源**：GT 导出与 case 图都调它。
        参考用例（测试 A06）：100x80 的图上写 ``0 .5 .5 .2 .25``，得到
        ``(40.0, 30.0, 60.0, 50.0)`` —— 宽 0.2*100=20、高 0.25*80=20，
        中心 (50, 40) 减去半个宽高即左上角 (40, 30)。
    """
    image_width = int(image_width)
    image_height = int(image_height)
    if image_width <= 0 or image_height <= 0:
        raise DataError(f"invalid image size {image_width}x{image_height}")
    box_width = float(w) * image_width
    box_height = float(h) * image_height
    centre_x = float(cx) * image_width
    centre_y = float(cy) * image_height
    return (
        centre_x - box_width / 2.0,
        centre_y - box_height / 2.0,
        centre_x + box_width / 2.0,
        centre_y + box_height / 2.0,
    )


def normalized_box_to_pixels(xyxy: Sequence[float], image_width: int,
                             image_height: int) -> tuple[float, float, float, float]:
    """把已经是 ``xyxy`` 形式的归一化框放大到原图像素坐标。

    参数:
        xyxy: 归一化的 ``(x1, y1, x2, y2)``；只用前 4 个元素。
        image_width, image_height: 原图像素宽高。

    返回:
        像素坐标的 ``(x1, y1, x2, y2)``。

    说明:
        与 :func:`label_row_to_xyxy` 的区别是输入已经是角点形式（例如模型预测
        经归一化后要还原成像素框来画图），因此这里只做一次逐轴缩放。
    """
    x1, y1, x2, y2 = (float(value) for value in xyxy[:4])
    return (x1 * float(image_width), y1 * float(image_height),
            x2 * float(image_width), y2 * float(image_height))


def read_image_size(path: Path, verify_decode: bool = True) -> tuple[int, int]:
    """解码图像并返回 ``(width, height)``。

    参数:
        path: 图像路径。
        verify_decode: 是否真正解码全部像素。``True``（默认）能发现“文件头合法但
            数据被截断”的坏图；``False`` 只读文件头，速度快但可能漏检。

    返回:
        像素宽高。

    异常:
        DataError: 图像报告的尺寸非正。
        OSError / ValueError / PIL.UnidentifiedImageError: 打不开或解码失败时由
            PIL 抛出（调用方 :func:`audit_dataset` 会把它记成 ``corrupt_image``）。

    说明:
        ``Image.verify()`` 只校验文件头，截断的 JPEG 也能通过；所以开启
        ``verify_decode`` 时会额外调用 ``image.load()`` 强制把像素读出来。
        用 ``with Image.open(...)`` 确保文件句柄及时释放。
    """
    from PIL import Image

    with Image.open(path) as image:
        if verify_decode:
            # 强制完整解码：这一步是“坏图检测”的关键，截断文件会在此抛异常。
            image.load()
        width, height = image.size
    if width <= 0 or height <= 0:
        raise DataError(f"image reports an invalid size {width}x{height}: {path}")
    return int(width), int(height)


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------
def _collect_images(images_dir: Path) -> dict[str, Path]:
    """收集图像目录下的所有图像，建 ``stem -> path`` 映射。

    参数:
        images_dir: 图像目录。

    返回:
        dict：文件名主干 → 图像路径（按键排序遍历，保证结果确定）。

    异常:
        DataError: 目录不存在；或不同子目录下出现同名不同扩展名的图像
            （标签是按 stem 匹配的，stem 重复就无法确定配对关系）。

    说明:
        递归 ``rglob("*")`` 以兼容 ``images/part1/xxx.jpg`` 这类嵌套布局；
        ``suffix.lower()`` 让 ``.JPG`` 与 ``.jpg`` 同等对待。
    """
    if not images_dir.is_dir():
        raise DataError(f"images directory not found: {images_dir}")
    found: dict[str, Path] = {}
    for path in sorted(images_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            stem = path.stem
            if stem in found:
                # 标签只能靠 stem 找到图像；同名不同图会让“图↔标签”关系有歧义，
                # 宁可报错也不随便挑一个。
                raise DataError(
                    f"duplicate image stem {stem!r} in {images_dir}: "
                    f"{found[stem].name} and {path.name}"
                )
            found[stem] = path
    return found


def _area_edges() -> list[float]:
    """生成相对面积直方图的箱边界（log10 等距）。

    返回:
        长度 ``AREA_BIN_COUNT + 1`` 的边界列表，从 ``AREA_MIN`` 到 ``AREA_MAX``。

    说明:
        面积跨多个数量级，线性分箱会把小目标全挤在靠前的几个箱子里；log10 等距
        才能让“小目标多、大目标少”的分布看得清楚。
        ``round(..., 12)`` 把浮点末尾噪声压掉，使落盘的边界在重复运行时逐字节一致
        （否则 JSON diff 会一直抖动）。
    """
    log_min, log_max = math.log10(AREA_MIN), math.log10(AREA_MAX)
    step = (log_max - log_min) / AREA_BIN_COUNT
    return [round(10 ** (log_min + step * i), 12) for i in range(AREA_BIN_COUNT + 1)]


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """在已升序排好的序列上取分位数（最近秩法，不做插值）。

    参数:
        sorted_values: 已升序排序的数值序列。
        q: 分位点，取值 ``0.0``-``1.0``。

    返回:
        序列中某个实际元素；序列为空时返回 ``NaN``。

    说明:
        ``round(q*(n-1))`` 是“最近秩”的简单实现：不需要插值，结果一定是数据里
        真实存在的值（报告里写“P95 目标数 = 37”时不会出现 36.4 这种数）。
        索引再夹到 ``[0, n-1]`` 内，保证 q=1.0 等边界不会越界。
    """
    if not sorted_values:
        return float("nan")
    index = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return float(sorted_values[index])


def audit_dataset(
    config: Mapping[str, Any],
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """只读审计 ``config['data']`` 指定的数据集。

    参数:
        config: 解析后的完整配置。用到的键：``data.root``、``data.train_split``、
            ``data.val_split``、``data.expected_train_images``、
            ``data.expected_val_images``、``data.class_names``、
            ``data.label_repair``、``data.verify_image_decode``、``scope``。
        progress: 可选进度回调，接收一句人类可读的进度文本（GUI/CLI 用）。

    返回:
        JSON 安全的审计 dict，含 ``status``（``ok``/``failed``）、``splits``
        （每 split 的统计）、``images``（逐图清单）、``issues``（问题列表）、
        ``failures``（致命问题描述）、``duplicates``、``repairs`` 与
        ``manifest_digest``。由 :func:`save_audit` 落盘。

    异常:
        DataError: 数据根目录不存在、类别名数量不等于 ``NUM_CLASSES``、
            ``label_repair`` 取值非法，或图像 stem 重复。

    副作用:
        只读原数据集（打开图像/标签文件读取），**不写任何文件**；进度文本通过
        ``progress`` 回调外发。是否算“通过”的判据：没有任何 ``error`` 级 issue
        **且** 图像数量与 ``data.expected_*`` 一致（数量不符说明数据集被换过/漏拷）。

    设计要点:
        * 空标签 / 缺标签文件按“零目标图像”处理——VisDrone 里确实有不含目标的
          背景帧，这是合法数据而不是错误；
        * 跨 split 的图像内容重复是 **error**（数据泄漏，指标会虚高），
          同 split 内的重复只是 warning；
        * 修复（删除退化框）逐行记录，且只在**派生视图**里生效，原标签文件不动。
    """
    data_cfg = config["data"]
    data_root = Path(data_cfg["root"])
    if not data_root.is_dir():
        raise DataError(f"data root not found: {data_root}")

    splits = [str(data_cfg["train_split"]), str(data_cfg["val_split"])]
    # 期望图像数来自配置：它是“数据集没被悄悄替换/漏拷”的守门值，数量不符即失败。
    expected = {
        str(data_cfg["train_split"]): int(data_cfg["expected_train_images"]),
        str(data_cfg["val_split"]): int(data_cfg["expected_val_images"]),
    }
    class_names = list(data_cfg["class_names"])
    if len(class_names) != NUM_CLASSES:
        raise DataError(f"expected {NUM_CLASSES} class names, got {len(class_names)}")

    edges = _area_edges()
    label_repair = str(data_cfg.get("label_repair", "strict"))
    if label_repair not in LABEL_REPAIR_POLICIES:
        # 策略名拼错时必须报错：静默退化成 strict 会让用户以为修复生效了。
        raise DataError(
            f"data.label_repair must be one of {list(LABEL_REPAIR_POLICIES)}, got {label_repair!r}"
        )
    repairs: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    split_stats: dict[str, dict[str, Any]] = {}
    split_paths: dict[str, dict[str, str]] = {}
    failures: list[str] = []

    # 内容哈希索引：sha256 → [(split, image_id), ...]，最后用来找内容重复。
    # 用 defaultdict(list)：同一内容出现 N 次就自然聚成一条长度为 N 的列表。
    image_sha_index: dict[str, list[tuple[str, str]]] = defaultdict(list)
    label_sha_index: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for split in splits:
        paths = split_dir_paths(data_root, split)
        # 记录实际解析出的目录，事后能确认“这份审计到底扫的是哪个路径”。
        split_paths[split] = {
            "images_dir": str(paths.images_dir),
            "labels_dir": str(paths.labels_dir),
        }
        if progress:
            progress(f"audit: scanning {split} images in {paths.images_dir}")
        images = _collect_images(paths.images_dir)
        # 标签以 stem 为键：标签目录缺省（不存在）时按空 dict 处理，后续都走“缺标签”分支。
        label_files = {
            p.stem: p
            for p in sorted(paths.labels_dir.glob("*.txt"))
            if p.is_file()
        } if paths.labels_dir.is_dir() else {}

        per_class = [0] * NUM_CLASSES
        per_image_counts: list[dict[str, Any]] = []
        areas: list[float] = []
        widths: list[int] = []
        heights: list[int] = []
        empty_label_files = 0
        missing_label_files = 0
        bad_label_files = 0
        repaired_label_files = 0
        dropped_boxes = 0

        if (len(images) != expected[split]):
            # 数量不符 → 记为 failure（status 会变成 failed），并在 issues 里留一条 error。
            failures.append(
                f"{split}: found {len(images)} images, expected {expected[split]} "
                f"(update data.expected_* only when the dataset really changed)"
            )
            issues.append({
                "split": split, "image_id": "-", "severity": "error",
                "kind": "image_count_mismatch",
                "detail": f"found {len(images)} images, expected {expected[split]}",
            })

        for index, stem in enumerate(sorted(images), start=1):
            image_path = images[stem]
            label_path = label_files.get(stem)
            # 逐图清单：路径一律存**相对数据集根**的 POSIX 路径，方便整套数据搬家后
            # 仍然能定位；同时存图像/标签的 SHA256 作为内容指纹。
            entry: dict[str, Any] = {
                "split": split,
                "image_id": stem,
                "image_rel": image_path.relative_to(data_root).as_posix(),
                "label_rel": label_path.relative_to(data_root).as_posix() if label_path else None,
                "image_sha256": sha256_file(image_path),
                "label_sha256": sha256_file(label_path) if label_path else None,
                "width": None,
                "height": None,
                "num_objects": 0,
                "empty_label": False,
            }
            if progress and index % 500 == 0:
                # 每 500 张报一次进度：训练集有几千张图，全量解码要几分钟，
                # 界面/终端不能看起来像卡死。
                progress(f"audit: {split} {index}/{len(images)}")

            try:
                # 默认强制完整解码（verify_image_decode=True），以发现截断图片。
                width, height = read_image_size(image_path, bool(data_cfg.get("verify_image_decode", True)))
            except (DataError, OSError, ValueError) as exc:
                # 坏图记为 error 级 failure；仍然把清单条目留下来（宽高为 None），
                # 这样“坏掉的图”在清单里可见，而不是凭空消失。
                failures.append(f"{split}/{image_path.name}: not a decodable image ({exc})")
                issues.append({
                    "split": split, "image_id": stem, "severity": "error",
                    "kind": "corrupt_image", "detail": str(exc),
                })
                manifest_entries.append(entry)
                per_image_counts.append({"image_id": stem, "num_objects": None})
                continue
            entry["width"], entry["height"] = width, height
            # 只收集成功解码的图像尺寸：坏图没有可信的宽高，不能混进 min/max 统计。
            widths.append(width)
            heights.append(height)

            rows: list[tuple[int, float, float, float, float]] = []
            if label_path is None:
                # 没有标签文件 == 零目标图像（VisDrone 的背景帧就是这样），
                # 因此 both missing_label_files 与 empty_label_files 各加一次。
                missing_label_files += 1
                empty_label_files += 1     # a missing label file means "zero objects"
                entry["empty_label"] = True
                issues.append({
                    "split": split, "image_id": stem, "severity": "warning",
                    "kind": "missing_label_file",
                    "detail": "no label file: treated as an image with zero objects",
                })
            else:
                try:
                    lines = _parse_label_file(label_path)
                except DataError as exc:
                    # 整个文件读不出来时，伪造一条“行号 0”的问题记录，走同一套报告路径。
                    lines = [LabelLine(line_no=0, raw="", problem=str(exc))]
                file_dropped = 0
                file_bad = False
                for item in lines:
                    if item.problem is None and item.box is not None:
                        rows.append(item.box)
                        continue
                    if item.degenerate and label_repair == "drop_degenerate_boxes":
                        # 显式、可追溯的修复：零像素面积的框不承载任何目标。
                        # 注意：这里只登记修复，原始标签文件一个字都不改，
                        # 真正的删行发生在 prepare_dataset_view 生成的副本里。
                        file_dropped += 1
                        repairs.append({
                            "split": split,
                            "image_id": stem,
                            "label_rel": label_path.relative_to(data_root).as_posix(),
                            "line_no": item.line_no,
                            "raw": item.raw,
                            "reason": item.problem,
                        })
                        issues.append({
                            "split": split, "image_id": stem, "severity": "warning",
                            "kind": "dropped_degenerate_box",
                            "detail": f"{item.problem} -> line dropped by label_repair policy",
                        })
                        continue
                    # 其余任何问题（字段数不对、越界、类别非法……）都是 error：
                    # 默认策略 strict 下，退化框也会走到这里。
                    file_bad = True
                    failures.append(f"{split}/{label_path.name}: {item.problem}")
                    issues.append({
                        "split": split, "image_id": stem, "severity": "error",
                        "kind": "invalid_label", "detail": str(item.problem),
                    })
                if file_bad:
                    bad_label_files += 1
                if file_dropped:
                    # 同一文件可能删了多行：文件数按“文件”计，行数按“行”累加。
                    repaired_label_files += 1
                    dropped_boxes += file_dropped
                if label_path.stat().st_size == 0 or not rows:
                    # 空文件，或所有行都被判无效/被修复策略删光 → 视为零目标图像。
                    empty_label_files += 1
                    entry["empty_label"] = True

            duplicates = _duplicate_annotation_lines(rows) if rows else 0
            if duplicates:
                # 重复行只告警不失败：它会小幅放大类别计数，但不破坏数据可用性。
                issues.append({
                    "split": split, "image_id": stem, "severity": "warning",
                    "kind": "duplicate_annotation",
                    "detail": f"{duplicates} repeated class+box line(s)",
                })

            for cls, _cx, _cy, w, h in rows:
                per_class[cls] += 1
                # 相对面积 = 归一化宽 × 归一化高，等价于“像素面积 / 图像面积”，
                # 与图像实际分辨率无关，可跨不同尺寸的图直接比较。
                areas.append(w * h)
            entry["num_objects"] = len(rows)
            per_image_counts.append({"image_id": stem, "num_objects": len(rows)})
            manifest_entries.append(entry)
            # 登记内容哈希，供循环外的“重复内容”分析使用。
            if entry["image_sha256"]:
                image_sha_index[entry["image_sha256"]].append((split, stem))
            if entry["label_sha256"]:
                label_sha_index[entry["label_sha256"]].append((split, stem))

        # labels without an image
        for stem, label_path in sorted(label_files.items()):
            if stem not in images:
                # 孤儿标签：标签指向不存在的图像，通常意味着漏拷图片，必须失败。
                failures.append(f"{split}/{label_path.name}: label without image")
                issues.append({
                    "split": split, "image_id": stem, "severity": "error",
                    "kind": "orphan_label",
                    "detail": f"label file {label_path.name} has no matching image",
                })

        # 单图目标数分布：先排序，后面所有分位数都在已排序序列上取。
        # 坏图的 num_objects 是 None，会在这里被过滤掉（不能当 0 混进均值）。
        counts_sorted = sorted(
            (item["num_objects"] for item in per_image_counts if item["num_objects"] is not None)
        )
        area_sorted = sorted(areas)
        hist_counts = [0] * AREA_BIN_COUNT
        # 预先取边界对数值，避免在内层循环里对每个目标重复 log10。
        log_edges = [math.log10(edge) for edge in edges]
        for area in areas:
            position = _bisect_log10(area, log_edges)
            hist_counts[position] += 1

        split_stats[split] = {
            "num_images": len(images),
            "num_instances": int(sum(per_class)),
            "num_label_files": len(label_files),
            "empty_label_images": empty_label_files,
            "missing_label_files": missing_label_files,
            "invalid_label_files": bad_label_files,
            "repaired_label_files": repaired_label_files,
            "dropped_boxes": dropped_boxes,
            # 同时给“类名 → 计数”和“按固定类别顺序的列表”两种形式：
            # 前者可读、后者便于画图时按下标取色（顺序不能变）。
            "per_class": {name: per_class[i] for i, name in enumerate(CLASS_NAMES)},
            "per_class_list": per_class,
            # 逐图目标数与图像 id 两个平行数组：figures 按 id 对齐画散点/直方图。
            "per_image_objects": [item["num_objects"] for item in per_image_counts],
            "per_image_ids": [item["image_id"] for item in per_image_counts],
            "objects_per_image": {
                "min": counts_sorted[0] if counts_sorted else 0,
                "max": counts_sorted[-1] if counts_sorted else 0,
                "mean": round(sum(counts_sorted) / len(counts_sorted), 4) if counts_sorted else 0.0,
                "median": _quantile(counts_sorted, 0.5) if counts_sorted else 0.0,
                "p95": _quantile(counts_sorted, 0.95) if counts_sorted else 0.0,
                # “零目标图”数量：衡量背景帧比例，影响空标签处理是否可信。
                "zeros": sum(1 for value in counts_sorted if value == 0),
            },
            "area_histogram": {
                "edges": edges,
                "counts": hist_counts,
                # 把分箱定义写进产物本身：作图代码只读数字，不用再猜口径。
                "definition": "relative area = (w_px / image_width) * (h_px / image_height), "
                              "log10-spaced bins at audit time",
                "binning": "log10",
                "bin_count": AREA_BIN_COUNT,
            },
            # 面积分位数（空数据一律给 0.0，避免 NaN 进 JSON——write_json_atomic
            # 的 allow_nan=False 会直接拒绝序列化）。
            "area_quantiles": {
                "min": _quantile(area_sorted, 0.0) if area_sorted else 0.0,
                "p1": _quantile(area_sorted, 0.01) if area_sorted else 0.0,
                "p5": _quantile(area_sorted, 0.05) if area_sorted else 0.0,
                "p25": _quantile(area_sorted, 0.25) if area_sorted else 0.0,
                "p50": _quantile(area_sorted, 0.50) if area_sorted else 0.0,
                "p75": _quantile(area_sorted, 0.75) if area_sorted else 0.0,
                "p95": _quantile(area_sorted, 0.95) if area_sorted else 0.0,
                "p99": _quantile(area_sorted, 0.99) if area_sorted else 0.0,
                "max": _quantile(area_sorted, 1.0) if area_sorted else 0.0,
                "mean": round(sum(area_sorted) / len(area_sorted), 12) if area_sorted else 0.0,
            },
            "image_sizes": {
                "width": {"min": min(widths) if widths else None, "max": max(widths) if widths else None},
                "height": {"min": min(heights) if heights else None, "max": max(heights) if heights else None},
                # 去重后的 (宽, 高) 组合：VisDrone 图像尺寸不统一，分辨率分布是报告要点。
                "distinct_sizes": sorted({(w, h) for w, h in zip(widths, heights)}),
            },
        }
        if progress:
            progress(f"audit: {split} done — {len(images)} images, {sum(per_class)} objects")

    # --- content duplicates -------------------------------------------------
    # 图像内容重复：按 SHA256 聚合。
    #  * 跨 split 重复 = 数据泄漏（同一张图既训练又验证），指标会虚高 → error；
    #  * 同 split 内重复 = 冗余样本（影响有限），记为 warning。
    duplicates: list[dict[str, Any]] = []
    for digest, owners in sorted(image_sha_index.items()):
        if len(owners) < 2:
            continue
        split_set = {split for split, _ in owners}
        kind = "cross_split_duplicate_image" if len(split_set) > 1 else "duplicate_image"
        duplicates.append({
            "kind": kind, "sha256": digest,
            "images": [f"{split}/{stem}" for split, stem in owners],
        })
        if kind == "cross_split_duplicate_image":
            failures.append(
                "identical image content appears in more than one split: "
                + ", ".join(f"{split}/{stem}" for split, stem in owners)
            )
        issues.append({
            "split": ",".join(sorted(split_set)), "image_id": owners[0][1],
            "severity": "error" if kind == "cross_split_duplicate_image" else "warning",
            "kind": kind,
            "detail": ", ".join(f"{split}/{stem}" for split, stem in owners),
        })
    # 标签内容重复：两个不同图像拥有完全相同的标签文件内容，通常是拷贝标注时的痕迹。
    # 只对“不同图像”报告（第一个 owner 作为被比较基准，所以从第二个开始遍历）。
    for digest, owners in label_sha_index.items():
        if len(owners) < 2:
            continue
        first_split, first_stem = owners[0]
        for split, stem in owners[1:]:
            if (split, stem) != (first_split, first_stem):
                issues.append({
                    "split": split, "image_id": stem, "severity": "warning",
                    "kind": "duplicate_label_content",
                    "detail": f"label content identical to {first_split}/{first_stem}",
                })

    status = "ok" if not failures else "failed"
    audit = {
        "schema": 1,
        "created_at": now_iso(),
        "status": status,
        "scope": str(config.get("scope", "formal")),
        "data_root": str(data_root),
        # 记录 data.yaml 是否存在（存在才有路径解析依据），不存在则为 None。
        "data_yaml": str(data_root / "data.yaml") if (data_root / "data.yaml").exists() else None,
        "class_names": class_names,
        "expected_images": expected,
        "split_paths": split_paths,
        "splits": split_stats,
        "totals": {
            "num_images": sum(s["num_images"] for s in split_stats.values()),
            "num_instances": sum(s["num_instances"] for s in split_stats.values()),
            "num_empty_label_images": sum(s["empty_label_images"] for s in split_stats.values()),
        },
        "issues": issues,
        "failures": failures,
        "duplicates": duplicates,
        "label_repair": {
            "policy": label_repair,
            # 跨 split 汇总一遍，报告里直接引用这两个数即可。
            "repaired_label_files": sum(
                block.get("repaired_label_files", 0) for block in split_stats.values()
            ),
            "dropped_boxes": sum(
                block.get("dropped_boxes", 0) for block in split_stats.values()
            ),
        },
        "repairs": repairs,
        "images": manifest_entries,
        # 把“这次审计到底检查了什么”显式写下来，避免读者误以为检查过其他项。
        "checks": {
            "image_label_pairing": True,
            "decode_all_images": bool(data_cfg.get("verify_image_decode", True)),
            "class_order": list(CLASS_NAMES),
            "label_tolerance": LABEL_TOLERANCE,
        },
    }
    # digest 必须最后算：它只依赖 images 清单（split/image_id/两个 sha），
    # 与统计数字无关，因此同样的数据永远得到同样的 digest。
    audit["manifest_digest"] = dataset_manifest_digest(audit)
    return audit


def _bisect_log10(area: float, log_edges: Sequence[float]) -> int:
    """在 log10 边界数组里二分查找 ``area`` 所属的箱号。

    参数:
        area: 相对面积（归一化面积的乘积）。
        log_edges: ``log10(edges)`` 组成的升序边界数组，长度为 ``bin_count + 1``。

    返回:
        箱号，落在 ``[0, bin_count - 1]``。

    说明:
        边界在调用方已经预先取好对数，这里只对 ``area`` 算一次 log10；
        在 log 空间二分，比较的都是已经取过对数的值。
        ``area <= 0`` 时取一个远小于 ``AREA_MIN`` 的下界（-300）兜底，
        保证零/负面积不会让 ``math.log10`` 抛 ValueError。
        最后一个箱子右端**闭区间**，即恰好等于 ``AREA_MAX`` 的目标归入最后一箱，
        否则它会掉到区间外（返回值再夹一次作为保险）。
    """
    value = math.log10(area) if area > 0 else -300.0
    low, high = 0, len(log_edges) - 1
    # log_edges has bin_count + 1 entries.
    while low < high:
        middle = (low + high) // 2
        if value < log_edges[middle]:
            high = middle
        else:
            low = middle + 1
    # low 是“第一个大于 value 的边界”的下标，减 1 得到箱号；再夹到合法区间内。
    return max(0, min(len(log_edges) - 2, low - 1))


def dataset_manifest_digest(audit: Mapping[str, Any]) -> str:
    """根据图像清单算出数据集内容摘要（只看 split/图像 id/两个内容哈希）。

    参数:
        audit: 至少含 ``images`` 列表的审计 dict（每条需有 ``split`` /
            ``image_id`` / ``image_sha256`` / ``label_sha256``）。

    返回:
        64 位十六进制 SHA256。

    说明:
        * 按 ``(split, image_id)`` 排序后再拼串，所以与目录遍历顺序无关；
        * 只覆盖内容哈希，**不覆盖**统计数字与时间戳：数据没变时 digest 就稳定，
          数据视图才能据此安全复用缓存；
        * 每行是 ``split|image_id|image_sha|label_sha``，缺失的哈希用空串占位，
          保证“有图无标签”与“有标签无图”也能得到稳定摘要。
    """
    rows = []
    for entry in sorted(
        audit.get("images", []),
        key=lambda item: (item["split"], item["image_id"]),
    ):
        rows.append(
            "|".join([
                entry["split"],
                entry["image_id"],
                str(entry.get("image_sha256") or ""),
                str(entry.get("label_sha256") or ""),
            ])
        )
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------
# issues.csv 的固定列顺序（也用于 load_audit 反解）；改这里等于改产物格式。
ISSUE_FIELDS = ("split", "image_id", "severity", "kind", "detail")


def save_audit(audit: Mapping[str, Any], run: RunContext) -> dict[str, Path]:
    """把审计结果落盘到 ``<run>/audit/`` 下的四个文件。

    参数:
        audit: :func:`audit_dataset` 的返回值（也已包含 ``manifest_digest``）。
        run: 运行上下文；目标目录是 ``run.audit_dir``。

    返回:
        ``{"data_manifest": Path, "dataset_stats": Path, "issues": Path,
        "label_repairs": Path}``。

    副作用:
        创建 ``audit/`` 目录；以原子写方式写出：``data_manifest.json``（完整清单 +
        鉴定信息）、``dataset_stats.json``（图表用的聚合统计）、``issues.csv``、
        ``label_repairs.csv``。

    说明:
        为什么拆成两个 JSON：
        * ``data_manifest.json`` 保留逐图清单——它是复现 ``manifest_digest`` 的依据；
        * ``dataset_stats.json`` 只放聚合数字——figures F01–F03 读它，体积小、结构稳。
        CSV 用字符串拼接而不是 ``csv.writer``：所有字段统一加双引号，
        并把值里的 ``"`` 换成 ``'``，这样任何内容都不会破坏“一行一条记录”。
        即使没有问题/修复，也会写出只含表头的 CSV，下游永远能打开文件。
    """
    audit_dir = run.audit_dir
    audit_dir.mkdir(parents=True, exist_ok=True)

    stats = dataset_stats(audit)
    # manifest 里只挑“清单 + 鉴定”字段：统计聚合交给 dataset_stats.json，避免重复。
    manifest = {
        key: audit[key]
        for key in ("schema", "created_at", "status", "scope", "data_root", "data_yaml",
                    "class_names", "expected_images", "split_paths", "totals",
                    "manifest_digest", "checks", "duplicates", "label_repair", "repairs")
        if key in audit
    }
    manifest["num_images_listed"] = len(audit.get("images", []))
    manifest["images"] = audit.get("images", [])

    write_json_atomic(audit_dir / "data_manifest.json", manifest)
    write_json_atomic(audit_dir / "dataset_stats.json", stats)

    issue_path = audit_dir / "issues.csv"
    if audit.get("issues"):
        lines = [",".join(ISSUE_FIELDS)]
        for issue in audit["issues"]:
            # 双引号替换成单引号：避免字段内的引号破坏 CSV 的引号包裹结构。
            values = [str(issue.get(field, "")).replace('"', "'") for field in ISSUE_FIELDS]
            lines.append(",".join(f'"{value}"' for value in values))
        write_text_atomic(issue_path, "\n".join(lines) + "\n")
    else:
        # 没有问题也写表头，保证文件总存在且可被 csv.DictReader 读取。
        write_text_atomic(issue_path, ",".join(ISSUE_FIELDS) + "\n")
    repair_path = audit_dir / "label_repairs.csv"
    repair_fields = ("split", "image_id", "label_rel", "line_no", "raw", "reason")
    lines = [",".join(repair_fields)]
    for repair in audit.get("repairs") or []:
        values = [str(repair.get(field, "")).replace('"', "'") for field in repair_fields]
        lines.append(",".join(f'"{value}"' for value in values))
    write_text_atomic(repair_path, "\n".join(lines) + "\n")
    return {
        "data_manifest": audit_dir / "data_manifest.json",
        "dataset_stats": audit_dir / "dataset_stats.json",
        "issues": issue_path,
        "label_repairs": repair_path,
    }


def load_audit(run: RunContext) -> dict[str, Any]:
    """从已落盘的产物重建完整审计 dict（供后续阶段不重扫数据集）。

    参数:
        run: 运行上下文；数据从 ``run.audit_dir`` 读取。

    返回:
        与 :func:`audit_dataset` **同一套顶层键**的 dict（``splits`` / ``images`` /
        ``repairs`` / ``failures`` ...），因此 :func:`prepare_dataset_view` 对
        新鲜审计与重载审计的行为完全一致；另外还附带原始 ``manifest`` 与 ``stats``
        两个子 dict 供直接检查。

    异常:
        DataError: ``data_manifest.json`` 或 ``dataset_stats.json`` 缺失
            （说明还没跑过 ``check`` 阶段）。

    说明:
        * ``splits`` 取自 stats（聚合数字），其余鉴定信息取自 manifest；
        * ``failures`` 由 error 级 issue 反推重建，保证重载后“是否失败”的判断不变；
        * ``issues`` 用 csv.DictReader 读回，缺失字段补空串（兼容旧 CSV）。
    """
    manifest_path = run.audit_dir / "data_manifest.json"
    stats_path = run.audit_dir / "dataset_stats.json"
    if not manifest_path.exists() or not stats_path.exists():
        raise DataError(
            f"run '{run.run_id}' has no saved audit; run the 'check' command first"
        )
    manifest = read_json(manifest_path)
    stats = read_json(stats_path)
    issues: list[dict[str, Any]] = []
    issues_path = run.audit_dir / "issues.csv"
    if issues_path.exists():
        with open(issues_path, "r", encoding="utf-8", newline="") as handle:
            # 缺失列用空串补齐，保证每行都有完整五个键。
            issues = [
                {key: (row.get(key) or "") for key in ISSUE_FIELDS}
                for row in csv.DictReader(handle)
            ]
    # 反推失败清单：CSV 里只存了 severity，靠它还原“哪些问题会让审计失败”。
    failures = [
        f"{issue['split']}/{issue['image_id']}: {issue['detail']}"
        for issue in issues
        if issue.get("severity") == "error"
    ]
    return {
        "schema": stats.get("schema", 1),
        "created_at": manifest.get("created_at"),
        "status": manifest.get("status", "failed"),
        "scope": manifest.get("scope"),
        "data_root": manifest.get("data_root"),
        "data_yaml": manifest.get("data_yaml"),
        "class_names": manifest.get("class_names"),
        "expected_images": manifest.get("expected_images"),
        "split_paths": manifest.get("split_paths"),
        "checks": manifest.get("checks"),
        "duplicates": manifest.get("duplicates") or [],
        "label_repair": manifest.get("label_repair") or stats.get("label_repair"),
        "repairs": manifest.get("repairs") or [],
        "totals": manifest.get("totals"),
        "splits": stats.get("splits") or {},
        "images": manifest.get("images") or [],
        "issues": issues,
        "failures": failures,
        "manifest_digest": manifest.get("manifest_digest"),
        # 原始子 dict 原样保留，方便调试时直接看落盘内容。
        "manifest": manifest,
        "stats": stats,
    }


def dataset_stats(audit: Mapping[str, Any]) -> dict[str, Any]:
    """从审计结果里抽取“数据特征”统计块（figures F01–F03 的输入）。

    参数:
        audit: 审计 dict。

    返回:
        只含聚合统计的 JSON 安全 dict：标识信息 + ``totals`` + 每 split 的
        计数/分布/尺寸统计 + 标签修复汇总 + 问题计数。

    说明:
        这里是**白名单抽取**：只有列在元组里的键会被带过去。这样新增的审计字段
        不会自动泄漏进图表数据文件，产物的字段集合是稳定、可预期的。
        逐图 id 与目标数（``per_image_objects`` / ``per_image_ids``）保留下来，
        是因为 F01 要按图画分布，但不重新读图像。
    """
    return {
        "schema": 1,
        "created_at": audit.get("created_at"),
        "status": audit.get("status"),
        "scope": audit.get("scope"),
        "data_root": audit.get("data_root"),
        "class_names": audit.get("class_names"),
        "manifest_digest": audit.get("manifest_digest"),
        "totals": audit.get("totals"),
        "splits": {
            split: {
                key: block[key]
                for key in (
                    "num_images", "num_instances", "num_label_files",
                    "empty_label_images", "missing_label_files", "invalid_label_files",
                    "repaired_label_files", "dropped_boxes",
                    "per_class", "per_class_list", "per_image_objects", "per_image_ids",
                    "objects_per_image", "area_histogram", "area_quantiles", "image_sizes",
                )
                if key in block
            }
            for split, block in (audit.get("splits") or {}).items()
        },
        "label_repair": audit.get("label_repair"),
        "issue_counts": _issue_counts(audit.get("issues") or []),
    }


def _issue_counts(issues: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """按 ``severity:kind`` 统计问题条数。

    参数:
        issues: 问题 dict 序列。

    返回:
        排序后的 ``{"error:invalid_label": 3, "warning:duplicate_annotation": 1, ...}``。

    说明:
        用“级别:种类”做复合键，报告里既能看总量，也能按类别拆开；
        ``sorted`` 让输出顺序确定（便于 diff 与快照测试）。
    """
    counts: Counter[str] = Counter()
    for issue in issues:
        counts[f"{issue.get('severity', 'info')}:{issue.get('kind', 'unknown')}"] += 1
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# dataset view
# ---------------------------------------------------------------------------
def _selection(
    split: str,
    entries: Sequence[Mapping[str, Any]],
    limit: int | None,
    seed: int,
) -> list[Mapping[str, Any]]:
    """确定性地挑出某个 split 要复制的图像子集。

    参数:
        split: split 名（参与随机种子，保证 train/val 抽到不同的子集）。
        entries: 该 split 的全部清单条目。
        limit: 最多保留多少张；``None`` 或大于等于总数时全要。
        seed: 全局随机种子（来自 ``train.seed``）。

    返回:
        按 ``image_id`` 升序排列的条目子列表。

    说明:
        三步保证可复现：
        1. 先按 ``image_id`` 排序，消除文件系统遍历顺序的影响；
        2. 用 ``Random(f"{seed}:{split}")`` 抽样——同一个 seed+split 永远抽出同一批
           图（与进程、机器无关），且不污染全局 random 状态；
        3. 抽完再按原顺序过滤，使结果顺序稳定。
        因为抽样只依赖 id 集合，配置不变时视图 digest 也不变 → 缓存可复用。
    """
    ordered = sorted(entries, key=lambda item: item["image_id"])
    if limit is None or limit >= len(ordered):
        return list(ordered)
    ids = [item["image_id"] for item in ordered]
    rng = random.Random(f"{seed}:{split}")
    picked = set(rng.sample(ids, limit))
    return [item for item in ordered if item["image_id"] in picked]


def view_digest(audit: Mapping[str, Any], selection: Mapping[str, Sequence[Mapping[str, Any]]],
                scope: str) -> str:
    """算出“这个数据视图内容”的摘要，作为视图目录名与复用判据。

    参数:
        audit: 审计 dict（此处未直接使用，保留以统一签名）。
        selection: split → 被选中条目列表。
        scope: 运行范围（``formal`` / ``smoke``），参与哈希，避免两种范围共用目录。

    返回:
        64 位十六进制 SHA256。

    说明:
        按 split 名排序、split 内按条目原有顺序（已由 :func:`_selection` 排序）
        拼接 ``split|image_id|image_sha|label_sha``；因此“同一份数据 + 同一个 seed
        + 同一个 scope”必得同一 digest，视图目录命中即可跳过拷贝。
    """
    rows = [f"scope={scope}"]
    for split in sorted(selection):
        for entry in selection[split]:
            rows.append(
                f"{split}|{entry['image_id']}|{entry.get('image_sha256') or ''}|"
                f"{entry.get('label_sha256') or ''}"
            )
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def prepare_dataset_view(
    audit: Mapping[str, Any],
    run: RunContext,
    config: Mapping[str, Any] | None = None,
) -> Path:
    """把审计过的文件复制成可写数据视图，返回该视图的 ``data.yaml`` 路径。

    参数:
        audit: :func:`audit_dataset` / :func:`load_audit` 的结果；``status`` 必须是
            ``"ok"``，否则拒绝建视图。
        run: 运行上下文；视图信息会写进它的 manifest。
        config: 解析后的配置；省略时用 ``run.config``。

    返回:
        视图目录里的 ``data.yaml`` 路径。

    异常:
        DataError: 审计未通过；smoke 视图的输入不是全量数据集；磁盘空间不足。

    副作用:
        在 ``<workspace_root>/data_views/<digest16>_<scope>/`` 下创建
        ``images/<split>/``、``labels/<split>/``，复制图像与标签（按需删掉已登记的
        退化框行），写 ``view_manifest.json``、``.readonly-source-marker`` 与
        ``data.yaml``，并把 ``dataset_view`` 信息写回 run 的 manifest。
        命中缓存时只读校验、不复制、不重建文件。

    为什么要复制而不是软链:
        训练库会在标签目录旁写缓存文件，软链会让这些写入落到原始数据集上，
        破坏“原目录只读”的约定；独立副本的代价是一次性磁盘拷贝，
        换来的是源数据始终可复核。
    """
    config = config or run.config
    if audit.get("status") != "ok":
        # 审计失败时绝不建视图：在坏数据上训练出的指标没有意义，宁可现在报错。
        raise DataError(
            "dataset audit did not pass; refusing to build a training view "
            f"({len(audit.get('failures') or [])} failure(s), see audit/issues.csv)"
        )
    data_cfg = config["data"]
    scope = str(config.get("scope", run.scope))
    seed = int(config["train"]["seed"])
    data_root = Path(audit["data_root"])
    workspace_root = Path(config["project"]["workspace_root"])

    train_split = str(data_cfg["train_split"])
    val_split = str(data_cfg["val_split"])
    limits: dict[str, int | None] = {train_split: None, val_split: None}
    if scope == "smoke":
        limits[train_split] = int(data_cfg["smoke_train_images"])
        limits[val_split] = int(data_cfg["smoke_val_images"])
        # 抽样必须从“完整审计过的全量数据集”里进行：若配置的期望数量与审计到的
        # 图像数不一致，说明输入本身不是全量数据，抽出来的子集规模/内容都不可信，
        # 因此这里直接拒绝（绝不静默地拿一个残缺子集去“冒烟训练”）。
        if int(data_cfg["expected_train_images"]) != audit["splits"][train_split]["num_images"]:
            raise DataError("smoke view requires the full audited dataset as input")

    # 被修复策略删掉的行：按 (split, image_id) 聚成行号集合，
    # 复制标签时按行号过滤——只在副本里生效，源文件保持原样。
    repairs_by_image: dict[tuple[str, str], set[int]] = defaultdict(set)
    for repair in audit.get("repairs") or []:
        repairs_by_image[(str(repair["split"]), str(repair["image_id"]))].add(
            int(repair["line_no"])
        )

    # 按 split 分组，便于对每个 split 独立抽样。
    by_split: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for entry in audit["images"]:
        by_split[entry["split"]].append(entry)
    selection = {
        split: _selection(split, by_split[split], limits[split], seed)
        for split in (train_split, val_split)
    }
    digest = view_digest(audit, selection, scope)
    # 目录名带 scope 后缀：同一份数据在 formal / smoke 下是两个独立视图，
    # 避免冒烟运行把正式视图的目录内容当成自己的。
    view_root = workspace_root / "data_views" / f"{digest[:16]}_{scope}"
    view_manifest_path = view_root / "view_manifest.json"
    data_yaml_path = view_root / "data.yaml"

    # 先估算要拷贝多少字节（只 stat，不读内容），供磁盘空间检查使用。
    total_bytes = 0
    for split, entries in selection.items():
        for entry in entries:
            total_bytes += (data_root / entry["image_rel"]).stat().st_size
            if entry["label_rel"]:
                total_bytes += (data_root / entry["label_rel"]).stat().st_size

    if view_manifest_path.exists() and data_yaml_path.exists():
        # 缓存复用：只有“摘要与 scope 都对得上”才敢直接返回已有视图。
        # 仅凭目录存在就复用是危险的——目录可能被删了一半或被手工改过。
        previous = read_json(view_manifest_path)
        if previous.get("digest") == digest and previous.get("scope") == scope:
            run.manifest["dataset_view"] = dict(
                digest=digest, scope=scope, root=str(view_root),
                data_yaml=str(data_yaml_path), reused=True,
            )
            # 这里直接原子写 manifest（而不是走 artifacts 的私有辅助函数），
            # dataset_view 只是附属信息：不追加事件，也不刷新 updated_at。
            write_json_atomic(run.run_dir / "manifest.json", run.manifest)
            return data_yaml_path

    workspace_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(workspace_root).free
    # 需求估算：数据量 × 1.15（文件系统块对齐/元数据开销）+ 64 MiB 余量，
    # 宁可提前失败，也不要拷到一半磁盘满留下半成品视图。
    required = int(total_bytes * 1.15) + (64 << 20)
    if free < required:
        raise DataError(
            f"not enough free space for the dataset view: need ~{required / 2**20:.0f} MiB, "
            f"have {free / 2**20:.0f} MiB on {workspace_root}"
        )

    view_root.mkdir(parents=True, exist_ok=True)
    copied_bytes = 0
    split_records: dict[str, dict[str, Any]] = {}
    for split, entries in selection.items():
        # 与 Ultralytics 的 data.yaml 约定一致：images/<split> 与 labels/<split> 平级。
        (view_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (view_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        records = []
        bytes_for_split = 0
        for entry in entries:
            source_image = data_root / entry["image_rel"]
            target_image = view_root / "images" / split / source_image.name
            # copy2 保留 mtime/mode：万一需要对照原图时间戳，信息不丢。
            shutil.copy2(source_image, target_image)
            bytes_for_split += target_image.stat().st_size
            label_name = None
            dropped_lines = repairs_by_image.get((split, entry["image_id"]), set())
            if entry["label_rel"]:
                source_label = data_root / entry["label_rel"]
                target_label = view_root / "labels" / split / source_label.name
                if dropped_lines:
                    # 只在派生副本里应用已登记的修复：按行号过滤后重写，
                    # 源标签文件保持一字不改（审计记录仍能对回原行）。
                    original = source_label.read_text(encoding="utf-8").splitlines()
                    kept = [
                        line for index, line in enumerate(original, start=1)
                        if index not in dropped_lines
                    ]
                    # 保留结尾换行；若一行不剩（文件被清空）则不写多余空行。
                    target_label.write_text(
                        "\n".join(kept) + ("\n" if kept else ""), encoding="utf-8"
                    )
                else:
                    shutil.copy2(source_label, target_label)
                bytes_for_split += target_label.stat().st_size
                label_name = source_label.name
            else:
                # 源数据没有标签文件（背景帧）：显式建一个空标签文件。
                # 这样训练库看到的是“0 个目标”，而不是“缺标签”而自行猜测。
                target_label = view_root / "labels" / split / f"{entry['image_id']}.txt"
                target_label.write_text("", encoding="utf-8")
                label_name = target_label.name
            # 视图内一律记录视图自己的相对路径，并保留源内容哈希，
            # 以后可以核对“视图里的这张图确实来自那次审计”。
            records.append({
                "image_id": entry["image_id"],
                "image_rel": f"images/{split}/{source_image.name}",
                "label_rel": f"labels/{split}/{label_name}",
                "image_sha256": entry.get("image_sha256"),
                "label_sha256": entry.get("label_sha256"),
                "num_objects": entry.get("num_objects"),
                "width": entry.get("width"),
                "height": entry.get("height"),
                "dropped_label_lines": sorted(dropped_lines),
            })
        copied_bytes += bytes_for_split
        split_records[split] = {"count": len(records), "bytes": bytes_for_split, "entries": records}

    # 视图清单：digest 是复用判据，source_manifest_digest 把视图与那次审计绑定，
    # seed 记录抽样依据，任何一项不同都说明不能盲目复用。
    view_manifest = {
        "schema": 1,
        "digest": digest,
        "scope": scope,
        "created_at": now_iso(),
        "source_root": str(data_root),
        "source_manifest_digest": audit.get("manifest_digest"),
        "seed": seed,
        "bytes_copied": copied_bytes,
        "class_names": list(data_cfg["class_names"]),
        "label_repair": dict(audit.get("label_repair") or {"policy": "strict"}),
        "splits": split_records,
    }
    write_json_atomic(view_manifest_path, view_manifest)
    # 放一个说明文件：告诉手动翻目录的人“这里是生成物，改它没有意义”。
    write_text_atomic(
        view_root / ".readonly-source-marker",
        "This directory is a generated copy. The source dataset is never modified.\n",
    )

    # data.yaml 里的 path 用绝对路径：训练库会以它为根解析 train/val，
    # 相对路径会依赖调用时的工作目录，换个目录启动就找不到数据。
    data_yaml = {
        "path": str(view_root.resolve()),
        "train": f"images/{train_split}",
        "val": f"images/{val_split}",
        "nc": NUM_CLASSES,
        "names": {index: name for index, name in enumerate(data_cfg["class_names"])},
    }
    # 用 yaml.safe_dump + allow_unicode：类名保持可读中文/英文，不转义成 \uXXXX。
    write_text_atomic(
        data_yaml_path,
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True, default_flow_style=False),
    )
    # 把这次视图的信息写回 run manifest：reused=False 表明是真拷贝，
    # splits 记录每个 split 的样本数，报告里可直接引用。
    run.manifest["dataset_view"] = dict(
        digest=digest, scope=scope, root=str(view_root), data_yaml=str(data_yaml_path),
        splits={split: rec["count"] for split, rec in split_records.items()},
        bytes_copied=copied_bytes, reused=False,
    )
    write_json_atomic(run.run_dir / "manifest.json", run.manifest)
    return data_yaml_path


def load_view_manifest(data_yaml_path: str | Path) -> dict[str, Any]:
    """读取与 ``data.yaml`` 同目录的 ``view_manifest.json``。

    参数:
        data_yaml_path: 视图 ``data.yaml`` 的路径。

    返回:
        视图清单 dict。

    异常:
        DataError: 同目录没有 ``view_manifest.json``（说明给的不是生成视图）。
        json.JSONDecodeError: 清单损坏。

    说明:
        视图清单是判断“这批文件从哪来、抽样依据是什么”的唯一依据，
        因此拿不到就直接报错，而不是返回空 dict 让调用方误判。
    """
    path = Path(data_yaml_path)
    manifest_path = path.parent / "view_manifest.json"
    if not manifest_path.exists():
        raise DataError(f"no view_manifest.json next to {path}")
    return read_json(manifest_path)


def view_split_entries(data_yaml_path: str | Path, split: str) -> list[dict[str, Any]]:
    """取出数据视图里某个 split 的条目列表（含相对路径、哈希、目标数）。

    参数:
        data_yaml_path: 视图 ``data.yaml`` 路径。
        split: split 名。

    返回:
        条目 dict 列表；该 split 不存在时返回空列表。

    说明:
        评估/作图阶段靠它拿到“视图里到底有哪些图”，而不必重新扫目录；
        条目里带的 ``width``/``height``/``num_objects`` 也免去再次解码图像的代价。
    """
    manifest = load_view_manifest(data_yaml_path)
    # 两层兜底：没有 splits 或没有该 split 时给空 dict，再取 entries 全空。
    block = (manifest.get("splits") or {}).get(split) or {}
    return list(block.get("entries") or [])
