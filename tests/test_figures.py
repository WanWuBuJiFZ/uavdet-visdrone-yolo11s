"""报告插图渲染器的测试（F01-F12）。

全部素材都来自 tests.helpers 的合成夹具，建在临时目录里：这些数字只是测试
逻辑，绝不是模型性能证据，也不会写到临时目录之外。

覆盖内容：
* 每张适用的图都能渲染出来（文件真的存在、PNG 能用 PIL 打开、约 300 dpi、
  不是空白图，PDF/SVG 非空）；
* 图上画的数字与 dataset_stats.json / results.csv / per_class.csv /
  confusion_matrix.npz 逐一相等（计划 03 的 D03）；
* 百分比换算只做一次（D01：0.42992 -> 42.992）；
* 没有真值的类显式显示 N/A，绝不画成 0 高度的柱子；
* 输入缺失时给 missing 记录、且不留下任何文件（D02）；
* 记录携带输入哈希、样式/软件版本与中性图注；
* 渲染过程不 import torch/ultralytics。

运行方式（在项目根目录）：
    .venv/bin/python -m unittest tests.test_figures -v
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# 仓库根目录：tests/ 的上一级。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 把 src/ 放进 sys.path，使测试无需安装也能 import uavdet。
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from uavdet.artifacts import read_json, read_jsonl, sha256_file
from uavdet.plotting import cases as cases_plots
from uavdet.plotting import dataset as dataset_plots
from uavdet.plotting import evaluation as evaluation_plots
from uavdet.plotting import training as training_plots
from uavdet.plotting.style import (
    CLASS_COLORS,
    LOSS_COLORS,
    METRIC_COLORS,
    STYLE_VERSION,
    to_percent,
)
from uavdet.report import FIGURE_META, MODULE_FIGURES
from uavdet.types import CLASS_NAMES, NUM_CLASSES, RunContext
from tests import helpers

# 四个绘图模块：顺序与 report 里的模块顺序一致。
FIGURE_MODULES = (dataset_plots, training_plots, evaluation_plots, cases_plots)
# figure id -> 输出文件基名（取自 report.FIGURE_META 的第一项）。
BASENAMES = {figure_id: meta[0] for figure_id, meta in FIGURE_META.items()}
# 本夹具里“有真值”的类：故意把第 7 类排除在外。
VALID_CLASSES = (0, 1, 2, 3, 4, 5, 6, 8, 9)   # awning-tricycle (7) has no GT


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def make_project(tmp_path: Path, **kwargs: Any) -> helpers.TempProject:
    """项目夹具：在临时目录里写 configs/project.yaml 与 data/。"""
    # 直接转发给共享夹具，测试里只关心关键字参数。
    return helpers.make_project(tmp_path, **kwargs)


def render_all(run: RunContext, out_dir: Path) -> list[dict]:
    """依次调用四个绘图模块的 render，拼成一张完整的记录列表。

    参数：
        run: 运行上下文（各模块只读它目录里的产物）。
        out_dir: 图片与 source_data 的输出目录。

    返回：12 条图记录（每张图一条）。
    """
    records: list[dict] = []
    # 固定顺序遍历，让记录顺序稳定、可复现。
    for module in FIGURE_MODULES:
        records.extend(module.render(run, out_dir))
    return records


def by_id(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """把记录列表按 figure id 建索引，便于测试里按 id 取。"""
    return {str(record["figure_id"]): record for record in records}


def source_npz(record: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """读回一张图对应的 source_data npz 数组。

    说明：source_data_paths 里混有 npz/csv/json，这里只挑 npz；
    读不到就直接失败，而不是返回空 dict 让断言“假通过”。
    """
    # source_data_paths 混有 npz/csv/json，这里只挑 npz。
    paths = [path for path in record.get("source_data_paths") or [] if path.endswith(".npz")]
    if not paths:
        raise AssertionError(f"{record['figure_id']} has no source_data npz")
    # npz 里每个键一个数组；转成普通 dict 后返回。
    with np.load(paths[0]) as loaded:
        return {key: np.asarray(loaded[key]) for key in loaded.files}


def source_csv(record: Mapping[str, Any]) -> list[dict[str, str]]:
    """读回一张图对应的 source_data CSV（字段名 -> 字符串值）。"""
    paths = [path for path in record.get("source_data_paths") or [] if path.endswith(".csv")]
    if not paths:
        raise AssertionError(f"{record['figure_id']} has no source_data csv")
    return helpers.read_csv_rows(paths[0])


def source_meta(record: Mapping[str, Any]) -> dict[str, Any]:
    """读回一张图对应的 source_data meta JSON（单位、变换等说明）。"""
    paths = [path for path in record.get("source_data_paths") or [] if path.endswith(".json")]
    if not paths:
        raise AssertionError(f"{record['figure_id']} has no source_data meta json")
    return read_json(paths[0])


def png_size(path: str | Path) -> tuple[int, int, float, int]:
    """读 PNG 的宽、高、dpi 与不同颜色数。

    返回：(width, height, dpi, colours)。dpi 从 PNG 元数据里读，
    缺省当 0 处理；colours 用来判断图是不是空白。
    """
    from PIL import Image

    # 打开后必须 load()，否则某些格式读不到 dpi 元数据。
    with Image.open(path) as image:
        image.load()
        # dpi 存在 info 里；(0,0) 兜底避免 KeyError。
        dpi = float(image.info.get("dpi", (0, 0))[0])
        # 统计不同颜色数：只有 1 种颜色说明图基本是空的。
        colours = len(image.convert("RGB").getcolors(maxcolors=100000) or [])
        return image.size[0], image.size[1], dpi, colours


def assert_no_blank_png(testcase: unittest.TestCase, path: str | Path) -> None:
    """断言一张 PNG 不是空图。

    参数：
        testcase: 借它的断言方法，失败信息里会带文件路径。
        path: 待检查的 PNG。

    检查项都是“宽松下限”：尺寸 >=600x300、dpi 约 300、颜色数 >1、
    文件 >4096 字节。它们只为拦住空白图/只画了坐标轴的空面板。
    """
    # 一次性取出尺寸、dpi 与颜色数。
    width, height, dpi, colours = png_size(path)
    testcase.assertGreaterEqual(width, 600, f"{path} is implausibly narrow")
    testcase.assertGreaterEqual(height, 300, f"{path} is implausibly short")
    # 300 dpi 是印刷/报告级分辨率（style 的默认值）。
    testcase.assertAlmostEqual(dpi, 300.0, delta=1.0, msg=f"{path} is not 300 dpi")
    testcase.assertGreater(colours, 1, f"{path} looks blank (only one colour)")
    # 文件太小通常意味着什么都没画。
    testcase.assertGreater(Path(path).stat().st_size, 4096, f"{path} is suspiciously small")


def write_results_csv(path: Path, rows: Iterable[Sequence[Any]]) -> Path:
    """写一份列名正确、数值手选的 results.csv。

    参数：
        path: 目标路径。
        rows: 数据行（列顺序必须与 helpers.RESULTS_COLUMNS 一致）。

    返回：写入后的 Path。
    """
    target = Path(path)
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        # 表头复用共享常量，保证与真实产物列名一致。
        writer.writerow(list(helpers.RESULTS_COLUMNS))
        writer.writerows(rows)
    return target


class RenderedRun(unittest.TestCase):
    """为一整个测试类只渲染一次假运行（快、只读）。

    setUpClass 负责建临时项目、造 fake run、渲染 12 张图并索引记录；
    各测试方法只读这些结果，因此多写几个断言也不会重复付出渲染时间。
    """

    @classmethod
    def setUpClass(cls) -> None:
        """建临时目录、合成项目、假 run，并一次性渲染全部插图。"""
        # 类级临时目录：整个类的测试共用一份渲染结果。
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmp.name)
        # 合成项目 + 数据集，全部落在临时目录内。
        cls.project = make_project(cls.tmp_path / "proj")
        # 造出各阶段产物齐全的假 run；第 7 类故意没有 GT。
        cls.run_ctx = helpers.make_fake_run(cls.project, valid_classes=VALID_CLASSES)
        cls.out_dir = cls.tmp_path / "figures"
        # 记下渲染前的模块集合，用来断言没 import torch。
        cls.modules_before = set(sys.modules)
        # 12 张图一次性渲染完。
        cls.records = render_all(cls.run_ctx, cls.out_dir)
        # 按 figure id 建索引，测试里按 id 取记录。
        cls.by_id = by_id(cls.records)

    @classmethod
    def tearDownClass(cls) -> None:
        """类结束时清理临时目录。"""
        # 即使测试失败也会执行到这里。
        cls._tmp.cleanup()

    def record(self, figure_id: str) -> Mapping[str, Any]:
        """按 figure id 取记录；取不到时给出清晰的断言失败。"""
        # 先断言存在：失败信息比裸 KeyError 清楚。
        self.assertIn(figure_id, self.by_id)
        return self.by_id[figure_id]


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
class TestRenderAllFigures(RenderedRun):
    """12 张图的整体契约：数量、状态、文件、溯源、图注与数据一致性。"""
    def test_one_record_per_figure(self) -> None:
        """每张图恰好一条记录：记录数等于 FIGURE_META 的图数，id 集合相同。"""
        # 12 张图就是 12 条记录，不多不少。
        self.assertEqual(len(self.records), len(FIGURE_META))
        self.assertEqual(set(self.by_id), set(FIGURE_META))

    def test_every_figure_is_ok_and_files_exist(self) -> None:
        """每张图状态都是 ok，且 PNG/PDF/SVG 三个文件都真的写出来了。

        期望：data_status=="ok"；title 与 manuscript_section 取自 FIGURE_META；
        output_paths 恰好 3 个且非空；PNG 文件名等于 BASENAMES 里的基名，
        并且通过“不是空白图”的检查。
        """
        for figure_id, record in self.by_id.items():
            # 用 subTest：一张图失败不影响其他图的断言输出。
            with self.subTest(figure_id=figure_id):
                # 失败时把 reason/warnings 一起打印，便于定位。
                self.assertEqual(record["data_status"], "ok",
                                 f"{figure_id}: {record.get('reason') or record.get('warnings')}")
                self.assertEqual(record["figure_tag"], "figures")
                # 标题与章节必须来自唯一权威表 FIGURE_META。
                self.assertEqual(record["title"], FIGURE_META[figure_id][1])
                self.assertEqual(record["manuscript_section"], FIGURE_META[figure_id][2])
                paths = record["output_paths"]
                # 默认导出 png+pdf+svg，所以恰好三个文件。
                self.assertEqual(len(paths), 3)
                self.assertTrue(any(path.endswith(".png") for path in paths))
                self.assertTrue(any(path.endswith(".pdf") for path in paths))
                self.assertTrue(any(path.endswith(".svg") for path in paths))
                for path in paths:
                    # 每个文件都必须存在。
                    self.assertTrue(Path(path).is_file(), path)
                    # 且非空（0 字节说明根本没写进去）。
                    self.assertGreater(Path(path).stat().st_size, 0, path)
                # PNG 再单独做“不是空白图”的检查。
                for path in paths:
                    if path.endswith(".png"):
                        # 文件名由 figure id 决定，不能各模块自己起名。
                        self.assertEqual(Path(path).name, f"{BASENAMES[figure_id]}.png")
                        assert_no_blank_png(self, path)

    def test_module_basenames_match_report_meta(self) -> None:
        """各绘图模块里的 FIGURE_META 副本必须与 report.FIGURE_META 一致。

        为什么需要：渲染模块为了不 import report，各自抄了一份表；一旦有人
        只改一边，文件名/标题就会在 manifest 与索引里对不上，这里把副本钉住。
        """
        for module in FIGURE_MODULES:
            for figure_id, entry in module.FIGURE_META.items():
                # 逐条比对（基名、标题、章节）三元组。
                with self.subTest(figure_id=figure_id):
                    self.assertEqual(entry, FIGURE_META[figure_id])
            # 模块覆盖的 figure id 集合也要与 report 的反向索引一致。
            self.assertEqual(
                tuple(module.FIGURE_META),
                tuple(MODULE_FIGURES[module.__name__.rsplit(".", 1)[-1]]),
            )

    def test_records_carry_full_provenance(self) -> None:
        """每条记录都带完整溯源：输入哈希、变量、单位、类别顺序与版本。

        期望：input_paths 非空；input_sha256 里每个哈希都能重新算出来；
        variables/units/filters/transforms/normalization 结构合法且非空；
        class_order 等于全局类别顺序；sample_count 非负；样式与软件版本齐全；
        科学/视觉复核状态为 pending（还没人复核过）。
        """
        for figure_id, record in self.by_id.items():
            with self.subTest(figure_id=figure_id):
                # 每张图都要说清“用了哪些输入文件”。
                self.assertTrue(record["input_paths"])
                self.assertTrue(record["input_sha256"])
                # 哈希按“相对 run 目录的路径”记录，搬家后仍可定位。
                for rel_path, digest in record["input_sha256"].items():
                    # external/ 前缀表示图用的是数据集里的图片，不在 run 目录内。
                    if rel_path.startswith("external/"):
                        # portable label: resolve by file name inside the dataset
                        name = rel_path.split("/", 1)[1]
                        # 先按文件名在 val 图里找。
                        matches = list(self.project.dataset["images"]["val"].glob(name))
                        if not matches:
                            # 找不到就退到整个数据集里递归找。
                            matches = list(self.project.data_root.rglob(name))
                        self.assertTrue(matches, f"{figure_id}: {rel_path}")
                        absolute = matches[0]
                    else:
                        # run 内的文件：直接拼 run_dir 并核对存在。
                        absolute = self.run_ctx.run_dir / rel_path
                        self.assertTrue(absolute.is_file(), f"{figure_id}: {rel_path}")
                    # 重算哈希，必须与记录一致（防止记录了错的哈希）。
                    self.assertEqual(sha256_file(absolute), digest)
                # 这五个字段是溯源契约的一部分，结构和内容都要对。
                for key in ("variables", "units", "filters", "transforms", "normalization"):
                    self.assertIsInstance(record[key], list if key != "units" else dict)
                # 变量/单位/过滤/归一化说明不能为空，否则图注无法解释数字。
                self.assertTrue(record["variables"], figure_id)
                self.assertTrue(record["units"], figure_id)
                self.assertTrue(record["filters"], figure_id)
                self.assertTrue(record["normalization"], figure_id)
                # 类别顺序全局固定，图上的类名才有确定含义。
                self.assertEqual(record["class_order"], list(CLASS_NAMES))
                # 样本数必须非负且存在。
                self.assertTrue(record["sample_count"], figure_id)
                self.assertTrue(all(value >= 0 for value in record["sample_count"].values()))
                # 样式版本用于复现同一套视觉规范。
                self.assertEqual(record["style_version"], STYLE_VERSION)
                # 软件版本要齐套：报告里要写清用什么画出来的。
                versions = record["software_versions"]
                for key in ("uavdet", "python", "matplotlib", "numpy", "style"):
                    self.assertIn(key, versions)
                # 复核状态必须是 pending，不能自己给自己盖章。
                self.assertEqual(record["scientific_review"], "pending")
                self.assertEqual(record["visual_review"], "pending")
                # 图注不能为空（空图注等于没有解释）。
                self.assertTrue(record["notes"].strip())

    def test_captions_stay_neutral(self) -> None:
        """图注保持中性：不得出现“显著更好/最优”这类结论性措辞。

        做法：把 notes 转成小写后逐个检查禁用词表。
        为什么需要：图注只描述画了什么，结论必须由正文依据数字给出。
        """
        # 禁用词表：图注里出现即视为“擅自下结论”。
        banned = ("significant", "significantly", "best", "outperform", "optimal",
                  "superior", "state-of-the-art")
        for figure_id, record in self.by_id.items():
            with self.subTest(figure_id=figure_id):
                # 大小写不敏感地检查。
                text = str(record["notes"]).lower()
                for word in banned:
                    self.assertNotIn(word, text, f"{figure_id} caption claims '{word}'")

    def test_source_data_is_finite_and_parses(self) -> None:
        """source_data 必须可解析且为有限值：不允许 NaN/inf 混进画图数据。

        期望：source_data_paths 里的文件都存在；npz 里的浮点数组全部 finite；
        meta json 是 dict 且含 units。
        """
        for figure_id, record in self.by_id.items():
            with self.subTest(figure_id=figure_id):
                self.assertTrue(record["source_data_paths"])
                for path in record["source_data_paths"]:
                    self.assertTrue(Path(path).is_file(), path)
                # 读回这张图绘图时用的数组。
                arrays = source_npz(record)
                self.assertTrue(arrays)
                for key, values in arrays.items():
                    # 只看浮点数组：整数矩阵不会出现 NaN。
                    if np.issubdtype(values.dtype, np.floating):
                        # 出现 NaN/inf 会让曲线断开或坐标轴失真，必须拦住。
                        self.assertTrue(np.all(np.isfinite(values)),
                                        f"{figure_id}:{key} contains NaN/inf")
                meta = source_meta(record)
                self.assertIsInstance(meta, dict)
                # meta 必须声明单位，否则读者不知道轴上的数字是什么。
                self.assertIn("units", meta)

    def test_percent_conversion_happens_once(self) -> None:
        """D01：0.42992 必须变成 42.992，绝不能是 0.42992% 或 4299.2%。

        做法：从 results.csv 取真实 mAP50 序列，与 F05 的 source_data 对比：
        map50_0to1 原样等于输入；map50_percent 恰好等于 to_percent(输入)；
        末点等于 42.992；并排除“没乘”与“乘了 10000”两种典型错误。
        """
        # 读回训练曲线的原始数值。
        frame = helpers.read_csv_rows(self.run_ctx.train_dir / "results.csv")
        # 取出 mAP50 一列，作为“唯一真值来源”。
        stored = np.asarray([float(row["metrics/mAP50(B)"]) for row in frame])
        # F05 = mAP 曲线图的数据。
        arrays = source_npz(self.record("F05"))
        # 0-1 版本必须与 CSV 逐一相等（不许四舍五入/平滑）。
        self.assertEqual(arrays["map50_0to1"].shape, stored.shape)
        np.testing.assert_allclose(arrays["map50_0to1"], stored, rtol=0, atol=0)
        # 百分比版本只能由 0-1 版本乘 100 得到。
        np.testing.assert_allclose(arrays["map50_percent"], to_percent(stored), rtol=0, atol=1e-9)
        # 末点 = 0.42992 * 100 = 42.992。
        self.assertAlmostEqual(float(arrays["map50_percent"][-1]), stored[-1] * 100.0, places=9)
        # 反向排除：确实乘了 100（不是漏乘）。
        self.assertFalse(np.allclose(arrays["map50_percent"], stored))          # not 0-1
        # 也没有多乘 100 倍。
        self.assertFalse(np.allclose(arrays["map50_percent"], stored * 10000))  # not x10000
        meta = source_meta(self.record("F05"))
        # meta 里要写清展示变换（含 100）。
        self.assertIn("100", meta["display_transform"])
        # CSV 里的两列也要彼此自洽。
        csv_rows = source_csv(self.record("F05"))
        self.assertAlmostEqual(float(csv_rows[-1]["map50_percent"]), stored[-1] * 100.0, places=9)
        self.assertAlmostEqual(float(csv_rows[-1]["map50_0to1"]), stored[-1], places=12)

    def test_figure_colour_semantics(self) -> None:
        """颜色语义固定：每个指标/损失有唯一颜色，类别色表覆盖全部 10 类。

        期望：METRIC_COLORS/LOSS_COLORS 的色值与约定一致；CLASS_COLORS 有
        NUM_CLASSES 项；F04/F05 的 meta 记录的配色与常量相同。
        """
        # 这些色值属于图表规范：改色等于改图，必须显式确认。
        self.assertEqual(METRIC_COLORS["map50"], "#0072B2")
        self.assertEqual(METRIC_COLORS["map50_95"], "#009E73")
        self.assertEqual(METRIC_COLORS["precision"], "#E69F00")
        self.assertEqual(METRIC_COLORS["recall"], "#D55E00")
        self.assertEqual(LOSS_COLORS["box"], "#0072B2")
        self.assertEqual(LOSS_COLORS["cls"], "#009E73")
        self.assertEqual(LOSS_COLORS["dfl"], "#E69F00")
        # 10 个类别都要有颜色，不能有类没画。
        self.assertEqual(len(CLASS_COLORS), NUM_CLASSES)
        # F04 的 meta 记录损失配色与 train/val 线型。
        meta = source_meta(self.record("F04"))
        self.assertEqual(meta["loss_colors"]["box"], LOSS_COLORS["box"])
        self.assertEqual(meta["reference_lines"], {"train": "solid", "val": "dashed"})
        # F05 的 meta 记录指标配色。
        m05 = source_meta(self.record("F05"))
        self.assertEqual(m05["metric_colors"]["map50"], METRIC_COLORS["map50"])

    def test_dataset_figures_match_audit(self) -> None:
        """F01-F03 画的数字必须与 dataset_stats.json 完全一致。

        期望：F01 的每类实例数等于 audit 的 per_class_list；F02 的直方图
        counts/edges 与 audit 相同；F03 的逐图目标数与图片数对得上，
        bin 边界与最大目标数（上限 25）一致。
        """
        # dataset_stats.json 是审计阶段落盘的权威统计。
        stats = read_json(self.run_ctx.audit_dir / "dataset_stats.json")
        # F01：每 split 每类的真值实例数。
        arrays = source_npz(self.record("F01"))
        for split in ("train", "val"):
            expected = np.asarray(stats["splits"][split]["per_class_list"], dtype=np.int64)
            # 图上画的必须逐一等于 audit 里的数字。
            np.testing.assert_array_equal(arrays[f"{split}_gt_instances"], expected)
        # every instance lands in exactly one area bin, per split
        # F02：面积直方图的计数与边界。
        areas = source_npz(self.record("F02"))
        for split in ("train", "val"):
            histogram = stats["splits"][split]["area_histogram"]
            np.testing.assert_array_equal(areas[f"{split}_counts"],
                                          np.asarray(histogram["counts"], dtype=np.int64))
            # 直方图边界也必须与 audit 一致。
            np.testing.assert_allclose(areas["bin_edges"], np.asarray(histogram["edges"]))
        # F03：逐图目标数数组。
        per_image = source_npz(self.record("F03"))
        np.testing.assert_array_equal(
            per_image["train_objects_per_image"],
            np.asarray(stats["splits"]["train"]["per_image_objects"], dtype=np.int64))
        # 数组长度必须等于图片数。
        self.assertEqual(int(per_image["train_objects_per_image"].size),
                         int(stats["splits"]["train"]["num_images"]))
        self.assertEqual(int(per_image["val_objects_per_image"].size),
                         int(stats["splits"]["val"]["num_images"]))
        # bin 上限取 25：目标数超过 25 的并进最后一格。
        highest = int(max(per_image["train_objects_per_image"].max(),
                          per_image["val_objects_per_image"].max()))
        # n 个 bin 对应 n+1 个边界。
        self.assertEqual(len(per_image["bin_edges"]), min(highest, 25) + 1)

    def test_training_figures_match_results_csv(self) -> None:
        """D03：F04-F06 的数值与 results.csv 逐点相等（抽查第 3/7/12 轮）。

        期望：box/dfl 损失、mAP50-95、precision/recall 在抽查轮次上与 CSV 一致。
        """
        # 按 epoch 建索引，便于按轮次抽查。
        frame = {int(row["epoch"]): row for row in
                 helpers.read_csv_rows(self.run_ctx.train_dir / "results.csv")}
        # 抽查三个轮次：前期、中期、末尾。
        epochs = (3, 7, 12)
        loss = source_npz(self.record("F04"))
        for epoch in epochs:
            # 在数组里定位该轮次。
            index = int(np.where(loss["epoch"] == epoch)[0][0])
            row = frame[epoch]
            # F04：训练/验证损失必须与 CSV 同值（9 位小数内）。
            self.assertAlmostEqual(float(loss["train_box_loss"][index]),
                                   float(row["train/box_loss"]), places=9)
            self.assertAlmostEqual(float(loss["val_box_loss"][index]),
                                   float(row["val/box_loss"]), places=9)
            self.assertAlmostEqual(float(loss["val_dfl_loss"][index]),
                                   float(row["val/dfl_loss"]), places=9)
        # F05/F06：mAP 与 precision/recall 同样逐点核对。
        map_arrays = source_npz(self.record("F05"))
        pr_arrays = source_npz(self.record("F06"))
        for epoch in epochs:
            index = int(np.where(map_arrays["epoch"] == epoch)[0][0])
            row = frame[epoch]
            # mAP50-95 保持 0-1，不换算百分比。
            self.assertAlmostEqual(float(map_arrays["map50_95_0to1"][index]),
                                   float(row["metrics/mAP50-95(B)"]), places=9)
            self.assertAlmostEqual(float(pr_arrays["precision_0to1"][index]),
                                   float(row["metrics/precision(B)"]), places=9)
            # recall 在图上用百分比，所以 CSV 值 *100。
            self.assertAlmostEqual(float(pr_arrays["recall_percent"][index]),
                                   float(row["metrics/recall(B)"]) * 100.0, places=6)

    def test_per_class_ap_matches_csv(self) -> None:
        """F07 的逐类 AP 与 per_class.csv 相同；无 GT 的类在两边都是 N/A。

        期望：抽查 0/4/9 三类的 ap50、ap50_95、num_gt 与 CSV 一致；class 7
        的 valid_mask 为 False，CSV 与 source_data 里都写 "N/A"，
        不会被悄悄当成 0。
        """
        # 按 class_id 建索引。
        rows = {int(row["class_id"]): row
                for row in helpers.read_csv_rows(self.run_ctx.evaluation_dir / "per_class.csv")}
        arrays = source_npz(self.record("F07"))
        # 抽三个类：首、中、尾。
        for class_id in (0, 4, 9):
            # 有真值的类：数值必须与 CSV 相同。
            row = rows[class_id]
            self.assertTrue(arrays["valid_mask"][class_id])
            self.assertAlmostEqual(float(arrays["ap50_0to1"][class_id]),
                                   float(row["ap50"]), places=12)
            self.assertAlmostEqual(float(arrays["ap50_95_percent"][class_id]),
                                   float(row["ap50_95"]) * 100.0, places=6)
            self.assertEqual(int(arrays["num_gt"][class_id]), int(row["num_gt"]))
        # the N/A class is not silently zeroed anywhere
        # 第 7 类（awning-tricycle）在该夹具里没有 GT。
        na_index = 7
        # N/A 类不能被任何地方静默零填充。
        self.assertFalse(bool(arrays["valid_mask"][na_index]))
        self.assertEqual(rows[na_index]["ap50"], "N/A")
        csv_rows = source_csv(self.record("F07"))
        # source_data 的 CSV 里也必须是 N/A。
        self.assertEqual(csv_rows[na_index]["ap50_0to1"], "N/A")
        self.assertEqual(csv_rows[na_index]["valid"], "False")

    def test_confusion_matrix_orientation_and_normalisation(self) -> None:
        """F08：矩阵方向（行=真值、列=预测）、计数与 GT 归一化都要对。

        期望：source_data 的 counts 与 confusion_matrix.npz 相同；几个固定的
        错分样例落在预期格子里；row_sums 等于按行求和；normalised 是按真值行
        归一化的结果；meta 写明行列含义、背景下标与标签顺序；图注写清 conf/IoU。
        """
        # 直接读原始 npz 作基准。
        with np.load(self.run_ctx.evaluation_dir / "confusion_matrix.npz") as loaded:
            raw = np.asarray(loaded["matrix"], dtype=np.int64)
        arrays = source_npz(self.record("F08"))
        # 计数必须原样复制，不能重算/平滑。
        np.testing.assert_array_equal(arrays["counts"], raw)
        # (row=true, column=pred): pedestrian predicted as people
        # 三个固定错分格：验证行列方向没搞反。
        self.assertEqual(int(arrays["counts"][0, 1]), 3)
        # background row predicted as pedestrian
        self.assertEqual(int(arrays["counts"][NUM_CLASSES, 0]), 2)
        # bicycle missed into background
        self.assertEqual(int(arrays["counts"][2, NUM_CLASSES]), 1)
        # 行和 = 每个真值类的样本数。
        np.testing.assert_array_equal(arrays["row_sums"], raw.sum(axis=1))
        # 归一化按真值行做：第 0 行各列之和为 1。
        expected = (raw[0] / raw[0].sum())
        np.testing.assert_allclose(arrays["normalised"][0], expected)
        self.assertAlmostEqual(float(arrays["normalised"][0, 1]), 3.0 / raw[0].sum(), places=12)
        meta = source_meta(self.record("F08"))
        self.assertEqual(meta["true_axis"], "row")
        self.assertEqual(meta["pred_axis"], "column")
        self.assertEqual(meta["background_index"], NUM_CLASSES)
        # 最后一类是 background，标签里不能重复出现。
        self.assertEqual(meta["labels"][NUM_CLASSES], "background")
        self.assertEqual(meta["labels"][:NUM_CLASSES], list(CLASS_NAMES))
        self.assertEqual(meta["labels"].count("background"), 1)
        # the caption must state the conf / IoU this matrix was built with
        # 图注必须说明矩阵的构造阈值，否则不可比。
        notes = str(self.record("F08")["notes"])
        self.assertIn("conf=0.001", notes)
        self.assertIn("IoU=0.7", notes)

    def test_curves_match_npz_and_mask(self) -> None:
        """F09/F10：PR 曲线与 F1-置信度曲线取自原生曲线数组。

        期望：recall、逐类 precision、平均 precision 与 curves.npz 相同；平均
        F1 与峰值位置对得上；meta 说明峰值“只描述本验证集”；PR 值保持 0-1，
        不换算成百分比。
        """
        # 一次读出 npz 里所有数组作基准。
        with np.load(self.run_ctx.evaluation_dir / "curves.npz") as loaded:
            stored = {key: np.asarray(loaded[key]) for key in loaded.files}
        pr = source_npz(self.record("F09"))
        # F09 的 PR 数组逐项等于 npz。
        np.testing.assert_array_equal(pr["recall"], stored["recall"])
        np.testing.assert_array_equal(pr["per_class_precision"], stored["pr_precision"][:NUM_CLASSES])
        np.testing.assert_array_equal(pr["mean_precision"], stored["pr_precision"][NUM_CLASSES])
        f1 = source_npz(self.record("F10"))
        # F10 用最后一行（各类平均）的 F1。
        np.testing.assert_array_equal(f1["mean_f1"], stored["f1"][NUM_CLASSES])
        # 峰值下标必须等于 argmax 的结果。
        self.assertEqual(int(f1["mean_peak_index"][0]), int(np.argmax(stored["f1"][NUM_CLASSES])))
        meta = source_meta(self.record("F10"))
        # 峰值只对本验证集成立，不能写成通用阈值。
        self.assertIn("validation set only", meta["mean_peak"]["scope"])
        # PR values are never re-scaled to percent
        # PR 值必须保持 0-1，不能被再乘 100。
        self.assertLessEqual(float(np.max(pr["per_class_precision"])), 1.0)
        self.assertEqual(pr["per_class_precision"].shape[1], stored["recall"].size)

    def test_qualitative_cases_use_recorded_predictions(self) -> None:
        """F11/F12 只用 cases.json 里登记过的图片，绝不自己另挑。

        期望：F11 渲染的案例数与 successful 列表一致、顺序一致；展示阈值 0.25；
        裁剪框落在原图画幅内；F12 每行的原因来自 failure 条目；两张图的
        warnings 里不能出现“图片路径无法解析”。
        """
        cases_payload = read_json(self.run_ctx.evaluation_dir / "cases.json")
        # 成功案例数。
        expected = len(cases_payload["successful"])
        f11 = self.record("F11")
        # 渲染数必须等于登记数，不能多也不能少。
        self.assertEqual(f11["sample_count"]["cases_rendered"], expected)
        rows = source_csv(f11)
        # 顺序也要一致：图上的案例顺序要能对上 JSON。
        self.assertEqual([row["image_id"] for row in rows],
                         [entry["image_id"] for entry in cases_payload["successful"]])
        meta = source_meta(f11)
        # 展示阈值来自 eval.case_conf（默认 0.25）。
        self.assertAlmostEqual(float(meta["display_threshold"]), 0.25)
        # 所有 val 图的文件名集合，用来确认引用的都是本数据集的图。
        val_images = {image.name for image in self.project.dataset["images"]["val"].glob("*.jpg")}
        for row in rows:
            self.assertIn(Path(row["image_path"]).name, val_images)
            # boxes are original-image pixels inside the frame
            # 裁剪框是原图像素坐标，必须落在画幅内。
            self.assertLessEqual(float(row["crop_x2"]), float(row["width"]))
            self.assertLessEqual(float(row["crop_y2"]), float(row["height"]))
        f12 = self.record("F12")
        failure_rows = source_csv(f12)
        # F12 的行数等于 failure 条目数。
        self.assertEqual(len(failure_rows), len(cases_payload["failure"]))
        reasons = {entry["image_id"]: entry["reason"]
                   for entry in cases_payload["failure"]}
        for row in failure_rows:
            # 图上写的原因必须与 JSON 里的一字不差。
            self.assertEqual(row["reason"], reasons[row["image_id"]])
        # 图注说明原因是“可能的”，不是已验证的因果。
        self.assertIn("possible", str(f12["notes"]).lower())
        for figure_id in ("F11", "F12"):
            for warning in self.record(figure_id)["warnings"]:
                # 不允许出现“图片找不到”的告警：那说明回退逻辑坏了。
                self.assertNotIn("could not be resolved", warning)

    def test_rendering_imports_no_torch_or_ultralytics(self) -> None:
        """渲染过程不允许 import torch/ultralytics/cv2（出图必须能离线复现）。

        做法：比较 setUpClass 前后的 sys.modules 增量。
        """
        # 三个重依赖都不该出现在“只画图”的路径上。
        for module_name in ("torch", "ultralytics", "cv2"):
            # 只看渲染期间新增的模块。
            self.assertNotIn(module_name, set(sys.modules) - self.modules_before)

    def test_importing_renderers_is_light(self) -> None:
        """在干净子进程里 import 四个绘图模块，确认没有重依赖被拖进来。

        做法：起独立 Python 进程 import 渲染模块，再打印残留的重依赖名单。
        期望：退出码 0，输出为空字符串。
        为什么需要：父进程的 sys.modules 已被其他测试污染，子进程才是干净证据。
        """
        # 子进程代码：加 src 到 sys.path 后 import 四个绘图模块，再筛重依赖。
        code = (
            "import sys; sys.path.insert(0, %r);"
            "import uavdet.plotting.dataset, uavdet.plotting.training,"
            " uavdet.plotting.evaluation, uavdet.plotting.cases;"
            "bad=[m for m in ('torch','ultralytics','cv2','PyQt6') if m in sys.modules];"
            "print(','.join(bad))"
        ) % str(SRC_DIR)
        # check=False：自己断言退出码，失败时还能打印 stderr。
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                check=False, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        # 输出为空才说明没有重依赖被拖进来。
        self.assertEqual(result.stdout.strip(), "", "renderers imported heavy modules")


# ---------------------------------------------------------------------------
# D01 — explicit 0.42992 -> 42.992 check with a hand-written results.csv
# ---------------------------------------------------------------------------
class TestPercentConversion(unittest.TestCase):
    """D01：用手写 results.csv 把 0.42992 → 42.992 这一步钉死。

    setUp 先造完整 fake run，再用三行手选数据覆盖 train/results.csv，
    这样期望值全部可手算（末轮 mAP50=0.42992、mAP50-95=0.25111）。
    """
    def setUp(self) -> None:
        """造 fake run，并把 results.csv 换成三行手选数据。"""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        # 合成项目。
        project = make_project(self.tmp_path / "proj")
        # 先造齐 12 张图需要的全部产物。
        self.run_ctx = helpers.make_fake_run(project, valid_classes=VALID_CLASSES)
        # 三行手选数据：末轮 mAP50=0.42992、mAP50-95=0.25111，方便手算。
        rows = [
            [1, 45.0, 2.0, 1.5, 1.3, 0.45, 0.35, 0.20000, 0.10000,
             1.9, 1.4, 1.2, 0.01, 0.01, 0.01],
            [2, 90.0, 1.9, 1.4, 1.2, 0.50, 0.40, 0.25000, 0.12000,
             1.8, 1.3, 1.1, 0.009, 0.009, 0.009],
            [3, 135.0, 1.8, 1.3, 1.1, 0.60, 0.50, 0.42992, 0.25111,
             1.7, 1.2, 1.0, 0.008, 0.008, 0.008],
        ]
        # 覆盖 results.csv：F04-F06 之后只读这份数据。
        write_results_csv(self.run_ctx.train_dir / "results.csv", rows)

    def tearDown(self) -> None:
        """清理临时目录。"""
        self._tmp.cleanup()

    def test_map50_percent_is_multiplied_exactly_once(self) -> None:
        """mAP50 只在展示层乘一次 100：0.42992 → 42.992。

        期望：map50_0to1 末点仍是 0.42992；map50_percent 末点 42.992；
        mAP50-95 末点 25.111；被画出去的数字都不等于那几种“乘错”的结果。
        """
        out_dir = self.tmp_path / "figures"
        records = by_id(training_plots.render(self.run_ctx, out_dir))
        record = records["F05"]
        # 状态必须是 ok：数据是专门为这张图准备的。
        self.assertEqual(record["data_status"], "ok")
        arrays = source_npz(record)
        # 原始值必须原样保留。
        self.assertEqual(float(arrays["map50_0to1"][-1]), 0.42992)
        # 展示值 = 0.42992 * 100。
        self.assertAlmostEqual(float(arrays["map50_percent"][-1]), 42.992, places=9)
        self.assertAlmostEqual(float(arrays["map50_95_percent"][-1]), 25.111, places=9)
        # 把两条曲线上的所有数字并起来检查。
        drawn = np.concatenate([arrays["map50_percent"], arrays["map50_95_percent"]])
        # 漏乘、多除、多乘 10、乘 10000 都不允许出现。
        for wrong in (0.42992, 4.2992, 429.92, 4299.2):
            self.assertFalse(np.any(np.isclose(drawn, wrong)), f"drawn {wrong}")

    def test_map50_is_drawn_in_percent(self) -> None:
        """不只 source_data 对，真正送进 matplotlib 的 y 值也必须是 42.992。

        做法：临时替换 Axes.plot 做间谍，记录每次绘制的 y 数组，再断言其中
        出现 42.992；结束后恢复原方法，避免影响其他测试。
        """
        import matplotlib.axes

        # 间谍收集每次 plot 的 y 数组。
        captured: list[np.ndarray] = []
        # 保存原方法，finally 里恢复。
        original = matplotlib.axes.Axes.plot

        # 间谍：只取第 2 个位置参数作 y 值，非数值（如标签）跳过。
        def spy(self, *args, **kwargs):
            """间谍：只取第 2 个位置参数作 y 值，非数值（如标签）跳过。"""
            for value in args[1:2]:
                try:
                    captured.append(np.asarray(value, dtype=float))
                except (TypeError, ValueError):
                    pass
            return original(self, *args, **kwargs)

        # 只渲染训练模块，并且必须在替换期间执行。
        out_dir = self.tmp_path / "figures_plot"
        # 换上间谍。
        matplotlib.axes.Axes.plot = spy
        try:
            training_plots.render(self.run_ctx, out_dir)
        finally:
            # 一定要恢复原方法，否则会破坏后续测试的画图行为。
            matplotlib.axes.Axes.plot = original
        # 本图的 epoch 列有 3 个点，用长度快速筛出曲线数据。
        arrays = [array for array in captured if array.size == 3]
        flattened = np.array([value for array in arrays for value in array.tolist()])
        # 断言 42.992 真的被画出来了，而不只是中间数组算过。
        self.assertTrue(np.any(np.isclose(flattened, 42.992)),
                        f"42.992 was not drawn; saw {sorted(set(np.round(flattened, 4)))}")


# ---------------------------------------------------------------------------
# D01/planning-02: N/A class is never drawn as a zero bar
# ---------------------------------------------------------------------------
class TestMissingGroundTruthClass(unittest.TestCase):
    """无 GT 的类必须画成 N/A，不能画成高度 0 的柱子。

    为什么需要：0 柱子会被读成“AP=0（效果极差）”，而事实是“这一类没有
    真值、指标无从计算”；两者在报告里含义完全不同。
    """
    def setUp(self) -> None:
        """造 fake run，并指定“有真值”的类别集合。"""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        project = make_project(self.tmp_path / "proj")
        # 第 7 类没有 GT，正好用来测 N/A。
        self.run_ctx = helpers.make_fake_run(project, valid_classes=VALID_CLASSES)

    def tearDown(self) -> None:
        """清理本用例的临时目录。"""
        self._tmp.cleanup()

    def test_na_class_gets_marker_and_zero_bar_is_absent(self) -> None:
        """第 7 类（无 GT）画 N/A 文本，且不产生 0 宽度柱子。

        做法：间谍记录每次 barh 的宽度与每次 text 的内容。
        期望：宽度列表里没有 0.0；出现 "N/A" 文本；sample_count 记录 1 个
        无 GT 类；valid_mask 之和等于有 GT 的类数；柱数 = 2 × 有效类别数。
        """
        import matplotlib.axes

        # 收集柱宽与文本内容。
        widths: list[float] = []
        texts: list[str] = []
        # 保存原方法，测试结束恢复。
        original_barh = matplotlib.axes.Axes.barh
        original_text = matplotlib.axes.Axes.text

        # 间谍：记录宽度后交给原方法继续画。
        def spy_barh(self, y, width, *args, **kwargs):
            """间谍：记录柱宽后交给原方法继续画。"""
            widths.append(float(width))
            return original_barh(self, y, width, *args, **kwargs)

        # 间谍：记录文本内容（N/A 就是靠它画出来的）。
        def spy_text(self, x, y, text, *args, **kwargs):
            """间谍：记录文本内容，用来断言 N/A 标记是否画出。"""
            texts.append(str(text))
            return original_text(self, x, y, text, *args, **kwargs)

        # 替换 → 渲染 → 无论成败都恢复。
        matplotlib.axes.Axes.barh = spy_barh
        matplotlib.axes.Axes.text = spy_text
        try:
            records = by_id(evaluation_plots.render(self.run_ctx, self.tmp_path / "figures"))
        finally:
            matplotlib.axes.Axes.barh = original_barh
            matplotlib.axes.Axes.text = original_text

        # F07 = 逐类 AP 柱状图。
        record = records["F07"]
        self.assertEqual(record["data_status"], "ok")
        self.assertTrue(widths)
        # 关键：没有任何一根柱子宽度为 0。
        self.assertNotIn(0.0, widths, "a class without GT was drawn as a zero bar")
        # 无 GT 的类是画了 N/A 文本，而不是 0 柱。
        self.assertIn("N/A", texts)
        # 记录里统计了 1 个无 GT 类。
        self.assertEqual(record["sample_count"]["classes_without_gt"], 1)
        arrays = source_npz(record)
        # valid_mask 只对 9 个有 GT 的类为 True。
        self.assertEqual(int(arrays["valid_mask"].sum()), len(VALID_CLASSES))
        self.assertFalse(bool(arrays["valid_mask"][7]))
        # only the classes with GT contribute bars (2 bars each)
        # 每个有效类两根柱：AP50 与 AP50-95。
        self.assertEqual(len(widths), 2 * len(VALID_CLASSES))


# ---------------------------------------------------------------------------
# D02 — missing inputs produce missing records and no files
# ---------------------------------------------------------------------------
class TestMissingInputs(unittest.TestCase):
    """D02：输入缺失时给 missing 记录，并且一个文件都不许留下。

    每个用例只删掉一份输入产物，然后断言对应图变成 missing（带 reason 与
    missing_inputs），且输出目录里没有半个残留文件——绝不能画空白图充数。
    """
    def setUp(self) -> None:
        """造 fake run，供各用例按需删掉某一份输入。"""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        project = make_project(self.tmp_path / "proj")
        self.run_ctx = helpers.make_fake_run(project, valid_classes=VALID_CLASSES)

    def tearDown(self) -> None:
        """清理本用例的临时目录。"""
        self._tmp.cleanup()

    def _assert_missing(self, records: Sequence[Mapping[str, Any]], figure_ids: Sequence[str],
                        out_dir: Path) -> None:
        """断言这些 figure id 都是 missing，且没有留下任何输出文件。

        参数：
            records: 一次渲染返回的记录列表。
            figure_ids: 期望为 missing 的图 id。
            out_dir: 输出目录（用来确认没有残留文件）。
        """
        # 按 id 索引，失败信息里能直接看到图号。
        indexed = by_id(records)
        for figure_id in figure_ids:
            with self.subTest(figure_id=figure_id):
                record = indexed[figure_id]
                # 状态必须是 missing（既不是 ok，也不是 not_applicable）。
                self.assertEqual(record["data_status"], "missing")
                self.assertTrue(record["reason"])
                # 给出缺失输入清单，报告里才能解释。
                self.assertTrue(record.get("missing_inputs"), record.get("missing_inputs"))
                # 关键：连一个文件都不许留，避免空白图被当成正式图。
                self.assertFalse(list(out_dir.glob(f"{BASENAMES[figure_id]}.*")),
                                 f"{figure_id} left a file behind despite missing inputs")

    def test_missing_results_csv(self) -> None:
        """删掉 results.csv：F04/F05/F06 全部变成 missing。

        期望：三张图都 missing、reason 里出现 "results.csv"，且没有留下
        loss_curves 的 source_data 文件。
        """
        # 删掉训练曲线唯一的输入。
        (self.run_ctx.train_dir / "results.csv").unlink()
        out_dir = self.tmp_path / "figures"
        records = training_plots.render(self.run_ctx, out_dir)
        # 三张训练图都依赖它。
        self._assert_missing(records, ("F04", "F05", "F06"), out_dir)
        # 失败原因要点名缺失的文件。
        for record in records:
            self.assertIn("results.csv", record["reason"])
        # 连 source_data 都不该写出来。
        self.assertFalse(list((out_dir / "source_data").glob("loss_curves*"))
                         if (out_dir / "source_data").exists() else [])

    def test_missing_curves_npz(self) -> None:
        """删掉 curves.npz：只影响 F09/F10，F07/F08 仍然可用。

        期望：F09/F10 missing；F07/F08 仍是 ok（它们不依赖这份曲线数据）。
        """
        # 只删曲线数据。
        (self.run_ctx.evaluation_dir / "curves.npz").unlink()
        out_dir = self.tmp_path / "figures"
        records = evaluation_plots.render(self.run_ctx, out_dir)
        # 只有画曲线的两张图受影响。
        self._assert_missing(records, ("F09", "F10"), out_dir)
        indexed = by_id(records)
        # 其余评测图不受影响：缺什么才影响什么。
        self.assertEqual(indexed["F07"]["data_status"], "ok")
        self.assertEqual(indexed["F08"]["data_status"], "ok")

    def test_missing_confusion_matrix(self) -> None:
        """删掉 confusion_matrix.npz：只有 F08 变成 missing。"""
        # 只删混淆矩阵数据。
        (self.run_ctx.evaluation_dir / "confusion_matrix.npz").unlink()
        out_dir = self.tmp_path / "figures"
        records = evaluation_plots.render(self.run_ctx, out_dir)
        self._assert_missing(records, ("F08",), out_dir)

    def test_missing_predictions_jsonl(self) -> None:
        """删掉 predictions.jsonl：定性图 F11/F12 变成 missing。"""
        # 定性图依赖预测文件。
        (self.run_ctx.evaluation_dir / "predictions.jsonl").unlink()
        out_dir = self.tmp_path / "figures"
        records = cases_plots.render(self.run_ctx, out_dir)
        self._assert_missing(records, ("F11", "F12"), out_dir)

    def test_missing_dataset_stats(self) -> None:
        """删掉 dataset_stats.json：F01/F02/F03 变成 missing。"""
        # 三张数据集图都读这份聚合统计。
        (self.run_ctx.audit_dir / "dataset_stats.json").unlink()
        out_dir = self.tmp_path / "figures"
        records = dataset_plots.render(self.run_ctx, out_dir)
        self._assert_missing(records, ("F01", "F02", "F03"), out_dir)

    def test_no_successful_case_is_reported_not_invented(self) -> None:
        """cases.json 里没有成功案例时，F11 报“找不到满足条件的图”，而不是编一张。

        做法：把 cases.json 的 successful 清空后再渲染。
        期望：F11 missing 且 reason 含 "no image meets"；不存在
        successful_cases.* 文件；F12 仍然 ok（失败案例还在）。
        """
        cases_path = self.run_ctx.evaluation_dir / "cases.json"
        # 读回案例清单。
        payload = read_json(cases_path)
        # 清空成功案例列表。
        payload["successful"] = []
        # 写回（测试不校验原子性）。
        cases_path.write_text(json.dumps(payload), encoding="utf-8")
        out_dir = self.tmp_path / "figures"
        records = by_id(cases_plots.render(self.run_ctx, out_dir))
        # 必须明说“没有图满足条件”，而不是画一张空图。
        self.assertEqual(records["F11"]["data_status"], "missing")
        self.assertIn("no image meets", records["F11"]["reason"])
        # 不能留下任何成功案例的文件。
        self.assertFalse(list(out_dir.glob("successful_cases.*")))
        # 失败案例不受影响。
        self.assertEqual(records["F12"]["data_status"], "ok")


# ---------------------------------------------------------------------------
# image resolution: source -> data_view_root/source_rel fallback
# ---------------------------------------------------------------------------
class TestCaseImageResolution(unittest.TestCase):
    """定性图的图片路径解析：原图路径失效时回退到数据视图根。

    真实场景：评测在数据视图（复制出来的副本）上跑，predictions 里记的
    source 可能是另一台机器的绝对路径；此时必须能按
    data_view_root + source_rel 找回图片。
    """
    def setUp(self) -> None:
        """造 fake run，并留下 self.project 供用例读写数据集。"""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.project = make_project(self.tmp_path / "proj")
        self.run_ctx = helpers.make_fake_run(self.project, valid_classes=VALID_CLASSES)

    def tearDown(self) -> None:
        """清理本用例的临时目录。"""
        self._tmp.cleanup()

    def test_falls_back_to_data_view_root(self) -> None:
        """原图绝对路径不存在时，按 data_view_root + source_rel 找到图片。

        做法：把 val 图复制到一个假视图目录；把 metrics.data_view_root 指过去，
        并把 predictions 里的 source 改成不存在的路径。
        期望：F11 状态 ok；CSV 里 image_path 只剩文件名（相对视图根）。
        """
        # 局部导入：只有这里要复制图片。
        import shutil

        # 假的数据视图根目录。
        view_root = self.tmp_path / "view"
        images = sorted(self.project.dataset["images"]["val"].glob("*.jpg"))
        for image in images:
            # 按 images/val/<name> 的结构复制，模拟真实视图布局。
            target = view_root / "images" / "val" / image.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target)
        metrics_path = self.run_ctx.evaluation_dir / "metrics.json"
        metrics = read_json(metrics_path)
        # 让 metrics.json 指向这个视图根。
        metrics["data_view_root"] = str(view_root)
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        # 把预测里的绝对路径改坏，逼渲染走回退逻辑。
        predictions_path = self.run_ctx.evaluation_dir / "predictions.jsonl"
        rows = read_jsonl(predictions_path)
        for row in rows:
            # 一个肯定不存在的绝对路径。
            row["source"] = f"/nonexistent/elsewhere/{row['image_id']}.jpg"
            row["source_rel"] = f"images/val/{Path(row['source_rel']).name}"
        predictions_path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8")

        out_dir = self.tmp_path / "figures"
        # 渲染定性图并索引记录。
        records = by_id(cases_plots.render(self.run_ctx, out_dir))
        # 回退成功：状态 ok。
        self.assertEqual(records["F11"]["data_status"], "ok",
                         records["F11"].get("reason") or records["F11"]["warnings"])
        for row in source_csv(records["F11"]):
            name = Path(row["image_path"]).name
            # CSV 里记录的是相对视图根的文件名。
            self.assertEqual(Path(row["image_path"]).as_posix(), name)
            # 且该文件确实在视图里。
            self.assertTrue((view_root / "images" / "val" / name).is_file(), name)


# ---------------------------------------------------------------------------
# crowded scenes (real VisDrone has 40-90 GT objects per image)
# ---------------------------------------------------------------------------
class TestCrowdedCaseLayout(unittest.TestCase):
    """密集场景（真实 VisDrone 每图 40-90 个目标）也要看得清。

    做法：给一张 40 个 GT 目标的图（其中 20 个被“检出”），改写评测产物后
    渲染。期望：不出现逐框类别/置信度文本；改画类别颜色图例；裁剪窗不超过
    画幅 35%，且裁剪区域里确实含真值框。
    """

    def setUp(self) -> None:
        """造密集场景：40 个 GT、20 个检出，并改写评测产物。"""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.project = make_project(self.tmp_path / "proj")
        self.run_ctx = helpers.make_fake_run(self.project, valid_classes=VALID_CLASSES)
        # 取第一张 val 图作为密集场景的载体。
        self.image = sorted(self.project.dataset["images"]["val"].glob("*.jpg"))[0]
        from PIL import Image

        # 读真实宽高：后面要按比例断言裁剪尺寸。
        with Image.open(self.image) as handle:
            self.width, self.height = handle.size
        # 造 40 个排成网格的真值框。
        self.gt_objects = self._dense_objects(40)
        # 用这份密集数据覆盖评测产物。
        self._rewrite_products()

    def tearDown(self) -> None:
        """清理本用例的临时目录。"""
        self._tmp.cleanup()

    def _dense_objects(self, count: int) -> list[dict[str, Any]]:
        """造 count 个排成 8 列网格的小框（模拟密集小目标）。

        参数：count 个目标；格间距 7.5x8 像素、框 5x6 像素、类别轮换 0-3。
        返回：与 predictions/ground_truth 行同构的目标 dict 列表。
        """
        objects = []
        # 每行放 8 个框，避免互相重叠太多。
        columns = 8
        for index in range(count):
            # 第几个 → (行, 列)。
            row, column = divmod(index, columns)
            x1 = 1.0 + column * 7.5
            y1 = 1.0 + row * 8.0
            objects.append({
                # 类别轮换：确保图例里出现多个类。
                "class_id": index % 4,
                "class_name": CLASS_NAMES[index % 4],
                "xyxy": [x1, y1, x1 + 5.0, y1 + 6.0],
            })
        return objects

    def _rewrite_products(self) -> None:
        """把评测产物改写成“一张密集图”：40 个 GT、其中 20 个被检出。

        同时清空 cases.json 的 successful，并把这张图登记为失败案例。
        """
        # 评测产物目录。
        evaluation = self.run_ctx.evaluation_dir
        image_id = self.image.stem
        # 预测与真值共用的基础字段。
        row_base = {
            "image_id": image_id, "source": str(self.image),
            "source_rel": f"images/val/{self.image.name}",
            "width": self.width, "height": self.height,
        }
        # 真值行：40 个目标。
        ground_truth = dict(row_base, num_objects=len(self.gt_objects),
                            objects=self.gt_objects)
        # 预测：只取前 20 个目标，整体偏移 0.5 像素仍能匹配成 TP。
        detections = [
            {"class_id": obj["class_id"], "class_name": obj["class_name"],
             "confidence": 0.9 - 0.01 * index,
             "xyxy": [value + 0.5 for value in obj["xyxy"]]}
            for index, obj in enumerate(self.gt_objects[:20])
        ]
        prediction = dict(row_base, num_detections=len(detections),
                          detections=detections, timing={"total_ms": 12.0})
        # 覆盖成单行 JSONL。
        (evaluation / "ground_truth.jsonl").write_text(
            json.dumps(ground_truth) + "\n", encoding="utf-8")
        (evaluation / "predictions.jsonl").write_text(
            json.dumps(prediction) + "\n", encoding="utf-8")
        # 登记为失败案例（有 FN），并清空成功案例。
        payload = read_json(evaluation / "cases.json")
        payload["failure"] = [{
            "image_id": image_id, "reason": "dense scene", "num_gt": len(self.gt_objects),
            "tp": 20, "fp": 0, "fn": len(self.gt_objects) - 20,
            "failure_kinds": ["false_negative"],
        }]
        payload["successful"] = []
        (evaluation / "cases.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_dense_case_is_cropped_and_unlabelled(self) -> None:
        """密集场景用裁剪面板展示，且照片上不画逐框标签。

        做法：间谍记录所有 text 与 Figure.legend 调用。
        期望：任何文本都不是类别名，也不是“数字.数字”式框标签；类别图例存在；
        裁剪窗 ≤ 画幅 35%、面积 < 50%，且区域里至少含一个真值框；meta 里
        写明裁剪规则与“无逐框文本”。
        """
        import matplotlib.axes
        import matplotlib.figure

        # 收集文本与图例调用。
        texts: list[str] = []
        legends: list[int] = []
        # 保存原方法，测试结束恢复。
        original_text = matplotlib.axes.Axes.text
        original_legend = matplotlib.figure.Figure.legend

        # 间谍：记录每次文本绘制。
        def spy_text(self, x, y, text, *args, **kwargs):
            """间谍：记录每次文本绘制。"""
            texts.append(str(text))
            return original_text(self, x, y, text, *args, **kwargs)

        # 间谍：记录图例是否被画过。
        def spy_legend(self, *args, **kwargs):
            """间谍：记录图例是否被画过。"""
            legends.append(1)
            return original_legend(self, *args, **kwargs)

        # 替换 → 渲染 → 恢复。
        matplotlib.axes.Axes.text = spy_text
        matplotlib.figure.Figure.legend = spy_legend
        try:
            records = by_id(cases_plots.render(self.run_ctx, self.tmp_path / "figures"))
        finally:
            matplotlib.axes.Axes.text = original_text
            matplotlib.figure.Figure.legend = original_legend

        # F12 = 失败案例图。
        record = records["F12"]
        self.assertEqual(record["data_status"], "ok",
                         record.get("reason") or record["warnings"])
        # no per-box class/confidence labels anywhere on the photo panels
        # 照片面板上不允许出现类别名或 “0.93” 这类逐框标签。
        for text in texts:
            self.assertNotIn(text, CLASS_NAMES)
            self.assertFalse(text[:1].isdigit() and "." in text,
                             f"a numeric box label was drawn: {text!r}")
        # the class-colour key must exist instead
        # 改成类别颜色图例，否则读者不知道颜色含义。
        self.assertTrue(legends, "the class-colour legend was not drawn")

        rows = source_csv(record)
        # 行数等于失败案例数（这里 1 行）。
        self.assertEqual(len(rows), 1)
        row = rows[0]
        crop_width = float(row["crop_x2"]) - float(row["crop_x1"])
        crop_height = float(row["crop_y2"]) - float(row["crop_y1"])
        # 裁剪窗不超过画幅 35%。
        self.assertLessEqual(crop_width, 0.35 * self.width)
        self.assertLessEqual(crop_height, 0.35 * self.height)
        # 面积不到一半：保证面板看得清。
        self.assertLess(crop_width * crop_height, 0.5 * self.width * self.height)
        # the crop must contain annotation so the panel is not empty
        x1, y1 = float(row["crop_x1"]), float(row["crop_y1"])
        x2, y2 = float(row["crop_x2"]), float(row["crop_y2"])
        # 裁剪区域里必须真有真值框，否则面板是空图。
        inside = [obj for obj in self.gt_objects
                  if x1 <= (obj["xyxy"][0] + obj["xyxy"][2]) / 2 <= x2
                  and y1 <= (obj["xyxy"][1] + obj["xyxy"][3]) / 2 <= y2]
        self.assertTrue(inside, "the crop contains no ground-truth box")
        # meta 记录裁剪规则与“无逐框文本”，供报告解释。
        meta = source_meta(record)
        self.assertIn("densest window", meta["crop_rule"])
        self.assertIn("no per-box text", meta["labels"])


# ---------------------------------------------------------------------------
# real zeros versus N/A in F07
# ---------------------------------------------------------------------------
class TestPerClassZeroVersusNa(unittest.TestCase):
    """F07 里“真实 0 分”与“N/A”必须区分开：0 要画，缺 GT 不能画。

    做法：class 3 改成真实 0 AP（有 GT），class 5 改成 num_gt=0 但 AP 数值
    还在。期望：class 3 仍 valid 且画出 0 柱；class 5 判为 N/A、给出
    num_gt=0 告警，source_data 里也写 N/A。
    """
    def setUp(self) -> None:
        """造 fake run，并指定“有真值”的类别集合。"""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        project = make_project(self.tmp_path / "proj")
        self.run_ctx = helpers.make_fake_run(project, valid_classes=VALID_CLASSES)

    def tearDown(self) -> None:
        """清理本用例的临时目录。"""
        self._tmp.cleanup()

    def test_zero_ap_is_drawn_and_zero_gt_class_is_na(self) -> None:
        """真实 0 分照样画柱；num_gt=0 却带数值 AP 的类按 N/A 处理并告警。

        为什么需要：产物自相矛盾时（无真值却有 AP）不能悄悄采信，必须降级为
        N/A 并留下 warning，报告里才能解释这一处不一致。
        """
        import matplotlib.axes

        # 一个真实 0 分，一个自相矛盾（无 GT 却有 AP）。
        # class 3: real 0 % AP with real GT. class 5: num_gt=0 but numeric AP.
        path = self.run_ctx.evaluation_dir / "per_class.csv"
        rows = helpers.read_csv_rows(path)
        for row in rows:
            # class 3：真实 0 分，仍然有效。
            if int(row["class_id"]) == 3:
                row["ap50"] = "0.000000"
                row["ap50_95"] = "0.000000"
            # class 5：无 GT 但 AP 仍有数值。
            if int(row["class_id"]) == 5:
                row["num_gt"] = "0"
                row["ap50"] = "0.500000"
                row["ap50_95"] = "0.400000"
        with open(path, "w", newline="", encoding="utf-8") as handle:
            # 用 DictWriter 写回，保持表头顺序。
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        widths: list[float] = []
        texts: list[str] = []
        original_barh = matplotlib.axes.Axes.barh
        original_text = matplotlib.axes.Axes.text

        def spy_barh(self, y, width, *args, **kwargs):
            """间谍：记录柱宽后交给原方法继续画。"""
            widths.append(float(width))
            return original_barh(self, y, width, *args, **kwargs)

        def spy_text(self, x, y, text, *args, **kwargs):
            """间谍：记录文本内容。"""
            texts.append(str(text))
            return original_text(self, x, y, text, *args, **kwargs)

        matplotlib.axes.Axes.barh = spy_barh
        matplotlib.axes.Axes.text = spy_text
        try:
            records = by_id(evaluation_plots.render(self.run_ctx, self.tmp_path / "figures"))
        finally:
            matplotlib.axes.Axes.barh = original_barh
            matplotlib.axes.Axes.text = original_text

        arrays = source_npz(records["F07"])
        # class 3 是真实 0 分：仍然 valid。
        self.assertTrue(bool(arrays["valid_mask"][3]), "a real 0 % AP was treated as N/A")
        self.assertEqual(float(arrays["ap50_0to1"][3]), 0.0)
        # 0 柱必须被画出来。
        self.assertIn(0.0, widths, "the real 0 % bar was not drawn")
        # class 5 无 GT：按 N/A 处理。
        self.assertFalse(bool(arrays["valid_mask"][5]), "a zero-GT class was treated as numeric AP")
        self.assertIn("N/A", texts)
        # 必须留下 num_gt=0 的告警，说明产物自相矛盾。
        self.assertTrue(any("num_gt=0" in warning for warning in records["F07"]["warnings"]))
        csv_rows = source_csv(records["F07"])
        # source_data 的 CSV 同样区分 N/A 与 0。
        self.assertEqual(csv_rows[5]["ap50_0to1"], "N/A")
        self.assertEqual(float(csv_rows[3]["ap50_0to1"]), 0.0)


# ---------------------------------------------------------------------------
# custom figure config (formats/dpi/width) is honoured
# ---------------------------------------------------------------------------
class TestFigureConfig(unittest.TestCase):
    """图表配置（dpi/宽度/格式）必须真的生效，而不是被硬编码。

    setUp 用 overrides 把 dpi 设为 200、图宽 6 英寸，并把导出格式改成
    png+pdf。
    """
    def setUp(self) -> None:
        """建带非默认图表配置的项目与 fake run。"""
        # 每个测试独立临时目录。
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        # 通过 overrides 注入非默认图表配置。
        project = make_project(self.tmp_path / "proj",
                               overrides={"figures.dpi": 200, "figures.figure_width": 6.0})
        self.run_ctx = helpers.make_fake_run(project, valid_classes=VALID_CLASSES)
        # run.config 是副本，直接改它即可影响本次渲染。
        self.run_ctx.config["figures"]["formats"] = ["png", "pdf"]
        self.run_ctx.config["figures"]["dpi"] = 200

    def tearDown(self) -> None:
        """清理本用例的临时目录。"""
        self._tmp.cleanup()

    def test_config_formats_and_dpi_are_used(self) -> None:
        """输出格式跟随 figures.formats，PNG 的 dpi 跟随 figures.dpi。

        期望：F01 的输出后缀恰好是 .pdf 与 .png；PNG 的 dpi 约等于 200。
        """
        out_dir = self.tmp_path / "figures"
        records = by_id(dataset_plots.render(self.run_ctx, out_dir))
        record = records["F01"]
        self.assertEqual(record["data_status"], "ok")
        # 只导出 png+pdf，因此后缀集合恰好是这两个。
        suffixes = sorted(Path(path).suffix for path in record["output_paths"])
        self.assertEqual(suffixes, [".pdf", ".png"])
        png = [path for path in record["output_paths"] if path.endswith(".png")][0]
        # PNG 里的 dpi 元数据应为配置里的 200。
        _width, _height, dpi, _colours = png_size(png)
        self.assertAlmostEqual(dpi, 200.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()


class EnglishOnlyFigureOutputTests(unittest.TestCase):
    """绘图代码与所有面向图的字符串都必须是英文。

    为什么需要：图会直接进报告，混入中文会破坏排版；而 ``#`` 注释是给
    维护者看的、允许中文，所以检查前先把注释剥掉。
    """

    # 汉字正则：基本区（4E00-9FFF）与扩展 A 区（3400-4DBF）。
    HAN = __import__("re").compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

    @staticmethod
    def _without_comments(text: str) -> str:
        """返回剥掉 ``#`` 注释后的源码（docstring 与字符串字面量保留）。

        做法：用 tokenize 生成 token 流，丢弃 COMMENT 类型的 token 后重新拼接。
        这样“中文只写在注释里”的源码可以通过，而字符串里出现中文仍会被抓出来。
        """
        import io
        import tokenize

        try:
            # 逐 token 读取整段源码。
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            # 丢弃注释 token；字符串与 docstring 原样保留。
            return " ".join(tok.string for tok in tokens
                            if tok.type != tokenize.COMMENT)
        # 源码语法不完整时退回原文，让后面的断言去报错。
        except (tokenize.TokenError, IndentationError):
            return text

    def test_plotting_source_has_no_chinese(self):
        """绘图相关源码里不允许出现中文（注释除外）。

        范围：src/uavdet/plotting/*.py、src/uavdet/report.py 与 mplstyle 样式
        文件。做法：先自检剥离逻辑本身正确（注释样例应通过、字符串样例应被
        抓到），再逐个文件检查。
        """
        import pathlib

        # 仓库根目录。
        root = pathlib.Path(__file__).resolve().parents[1]
        # 目标：绘图包的全部模块 + report.py。
        targets = sorted((root / "src" / "uavdet" / "plotting").glob("*.py")) + [
            root / "src" / "uavdet" / "report.py",
        ]
        # 自检：中文注释允许，但中文出现在字符串/docstring 里仍然报错
        # 自检：证明剥离逻辑只放过注释里的中文。
        sample_comment = "x = 1  # 中文注释\n"
        # 而字符串里的中文仍会被抓到。
        sample_string = "label = '中文'\n"
        self.assertIsNone(self.HAN.search(self._without_comments(sample_comment)))
        self.assertIsNotNone(self.HAN.search(self._without_comments(sample_string)))

        # 样式文件不是 Python，单独按纯文本检查。
        style_file = (root / "src" / "uavdet" / "plotting" / "assets"
                      / "sci-report.mplstyle")
        for path in targets + [style_file]:
            text = path.read_text(encoding="utf-8", errors="ignore")
            # .py 先剥注释，样式文件直接查。
            if path.suffix == ".py":
                text = self._without_comments(text)
            self.assertIsNone(self.HAN.search(text), f"non-English text in {path}")

    def test_rendered_records_and_index_have_no_chinese_even_in_a_cjk_project_path(self):
        """即使项目路径含中文，渲染出的图与索引也必须是纯英文。

        做法：把项目放在“课程资料/proj”这样含中文的临时目录下，造 fake run
        并渲染，然后检查 figure_index.md 与 figure_manifest.json 里所有
        面向读者的字段。
        """
        import pathlib
        import re
        import tempfile

        from tests import helpers
        from uavdet import artifacts, report

        han = self.HAN
        # 临时目录里再造一层中文目录名。
        with tempfile.TemporaryDirectory() as tmp:
            # The project lives under a directory whose name contains Chinese:
            # the index must still come out English-only.
            # 路径含中文：最容易把中文泄漏进图注的场景。
            project = helpers.make_project(pathlib.Path(tmp) / "课程资料" / "proj")
            # 造齐产物。
            run = helpers.make_fake_run(project)
            # 渲染整批图并检查状态。
            result = report.build_figures(run, "english_only")
            self.assertEqual(result["status"], "ok")

            figure_dir = run.figures_dir("english_only")
            # 索引 markdown 必须零汉字。
            text = (figure_dir / "figure_index.md").read_text(encoding="utf-8")
            self.assertIsNone(han.search(text), "figure_index.md contains non-English text")

            manifest = artifacts.read_json(figure_dir / "figure_manifest.json")
            # 每张图面向读者的字段都要检查。
            for record in manifest["figures"]:
                for field in ("title", "manuscript_section", "notes", "warnings"):
                    value = record.get(field)
                    text_value = " ".join(value) if isinstance(value, list) else str(value or "")
                    self.assertIsNone(han.search(text_value),
                                      f"{record['figure_id']}.{field} contains non-English text")
                # 结构化字段（变量/单位/类别顺序等）同样检查。
                for field in ("variables", "units", "filters", "transforms", "normalization",
                              "class_order"):
                    value = record.get(field)
                    text_value = " ".join(str(item) for item in (value or []))
                    self.assertIsNone(han.search(text_value),
                                      f"{record['figure_id']}.{field} contains non-English text")
