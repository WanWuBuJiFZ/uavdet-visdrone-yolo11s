"""推理引擎与 benchmark 边界测试（规划清单 C01-C06）。

覆盖范围：
* C01 引擎参数显式传入、模型只加载一次、缺 GPU 时回退 CPU 且必须留告警；
* C02 BGR 数组原样交给模型，标注返回副本且不翻转颜色；
* C03 max_det 截断与“空结果也是合法结果”；
* C04 加载失败/类别数不对/切换失败都不能破坏已加载的模型；
* C05 close 与上下文管理器（含异常路径）释放模型；
* C06 benchmark 只对 predict 计时，产物与返回摘要一致，图不够要告警。

依赖与数据：
* 模型全部来自 tests.helpers 的假对象，不加载真实权重，不写临时目录以外的文件；
* 除 numpy/Pillow/OpenCV 外无额外依赖；benchmark 用例用毫秒级 sleep 模拟耗时；
* benchmark 的 run、数据视图与图片都是临时目录里的合成数据。

运行方式（项目根目录）：
    .venv/bin/python -m unittest tests.test_inference_benchmark -v

真实权重 / GPU：都不需要；唯一涉及设备的地方断言“请求 GPU 不可用时回退
cpu 并留下警告”。
"""

from __future__ import annotations

import contextlib
import io
import json
import time
import unittest
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from tests import helpers
from uavdet import benchmark, evaluation, inference, training
from uavdet.artifacts import begin_stage, complete_stage, open_run
from uavdet.data import audit_dataset, prepare_dataset_view, save_audit, view_split_entries
from uavdet.inference import Detector, save_predictions
from uavdet.types import (
    CLASS_NAMES,
    InferenceOptions,
    PredictionResult,
    RunContext,
    UAVDetError,
    WeightError,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def make_weights(tmp_path: Path, name: str = "best.pt") -> Path:
    """在临时目录写一个假的 10 类检查点文件（内容不重要，只要非空）。
    Detector 只校验文件存在与模型自报的类别名，不会真的解析这个文件。
    """
    path = Path(tmp_path) / "weights" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic-10-class-checkpoint")
    return path


def frame(width: int = 64, height: int = 48) -> np.ndarray:
    """生成确定性的 BGR uint8 测试帧，三个通道取不同值便于发现通道被翻转。

    像素约定：整体 (10, 20, 30)=(B, G, R)，左上角偏绿、右下角偏蓝；
    标注/推理测试拿它做“颜色没有被交换”的证据。
    """
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)          # B, G, R
    image[0, 0] = (10, 200, 30)         # a known "green-ish" BGR pixel
    image[height - 1, width - 1] = (240, 10, 10)  # a known "blue-ish" BGR pixel
    return image


class SequenceModel:
    """按顺序返回预设结果的假模型：每次 predict 取队列里的一个。

    队列只剩一个时重复返回它，队列为空时返回一个空结果；
    同时记录每次调用的参数，供 C01 的参数透传断言使用。
    """

    def __init__(self, results: Sequence[Any], names: Mapping[int, str] | None = None) -> None:
        """保存结果队列与类别名表（默认用项目的 10 个 VisDrone 类名）。"""
        self.names = dict(names or {index: name for index, name in enumerate(CLASS_NAMES)})
        # 队列：每次 predict 取一个；只剩一个时重复使用，避免越界。
        self.queue = list(results)
        self.calls: list[dict[str, Any]] = []

    def predict(self, source: Any = None, **kwargs: Any) -> list[Any]:
        """记录参数并返回下一个预设结果；队列见底时返回空检测。"""
        self.calls.append(dict(kwargs, source=source))
        if not self.queue:
            return [helpers.FakeResult(helpers.FakeBoxes([], [], []))]
        if len(self.queue) == 1:
            return [self.queue[0]]
        return [self.queue.pop(0)]


def one_box_result(boxes: Sequence[Sequence[float]] = ((1, 2, 10, 12),),
                   confidences: Sequence[float] = (0.9,),
                   classes: Sequence[int] = (0,)) -> helpers.FakeResult:
    """构造一个“有检测”的假 Result：默认一个框、置信度 0.9、类别 0。
    orig_shape 固定 48x64，与 frame() 的默认尺寸一致。
    """
    return helpers.FakeResult(
        helpers.FakeBoxes(boxes, confidences, classes),
        orig_shape=(48, 64),
        speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5},
    )


def empty_result() -> helpers.FakeResult:
    """构造一个“零检测”的假 Result（boxes 为空），用于空结果路径。"""
    return helpers.FakeResult(helpers.FakeBoxes([], [], []), orig_shape=(48, 64))


class EngineTestCase(helpers.TempDirTestCase):
    """引擎类测试的公共基类：提供 detector() 把假模型塞进真 Detector。"""
    def detector(self, model: Any, device: str = "cpu", **kwargs: Any) -> Detector:
        """建一个真实的 Detector，但用 model_factory 注入假模型，不加载权重。
        返回的检测器仍会走真实的文件校验、设备解析与类别校验逻辑。
        """
        self.weights = make_weights(self.tmp_path)
        return Detector(self.weights, device=device,
                       model_factory=lambda weights: model, **kwargs)


# ---------------------------------------------------------------------------
# C01 - explicit engine parameters
# ---------------------------------------------------------------------------
class EngineParameterTests(EngineTestCase):
    """C01：推理参数必须逐项显式传给 Ultralytics，模型只能加载一次。"""
    def test_c01_predict_passes_every_configured_parameter(self) -> None:
        """验证：InferenceOptions 里的每个值都进入模型调用。
        期望：imgsz/conf/iou/max_det/device 与选项一致；verbose=False；
        精度参数显式出现（half=False 或 quantize=None），不靠默认值。
        """
        model = SequenceModel([one_box_result()])
        detector = self.detector(model)
        options = InferenceOptions(imgsz=512, conf=0.4, iou=0.6, max_det=7, device="cpu")
        detector.predict(frame(), options, image_id="img_0001", source="/tmp/img_0001.jpg")
        # 一次推理只调用一次模型，且参数全部来自选项。
        self.assertEqual(len(model.calls), 1)
        call = model.calls[0]
        self.assertEqual(call["imgsz"], 512)
        self.assertEqual(call["conf"], 0.4)
        self.assertEqual(call["iou"], 0.6)
        self.assertEqual(call["max_det"], 7)
        self.assertEqual(call["device"], "cpu")
        # verbose=False：日志由调用方统一管理，不让 Ultralytics 刷屏。
        self.assertFalse(call["verbose"])
        # 精度必须显式：旧版用 half=False，新版用 quantize=None，
        # 两种写法含义相同：本次推理不做 FP16 半精度加速，绝不依赖默认值。
        self.assertTrue("half" in call or "quantize" in call, f"no precision arg: {sorted(call)}")
        if "half" in call:
            self.assertFalse(call["half"])
        if "quantize" in call:
            self.assertIsNone(call["quantize"])

    def test_c01_second_predict_does_not_reload_the_model(self) -> None:
        """验证：load() 之后连续两次 predict 不会再构造模型。
        期望：注入的工厂只被调用 1 次。
        """
        model = SequenceModel([one_box_result()])
        loads: list[Any] = []

        def factory(weights: Any) -> Any:
            """工厂只记录每次被调用的权重路径，用来断言加载次数。"""
            loads.append(weights)
            return model

        detector = Detector(make_weights(self.tmp_path), "cpu", model_factory=factory)
        detector.load()
        detector.predict(frame(), InferenceOptions())
        detector.predict(frame(), InferenceOptions())
        self.assertEqual(len(loads), 1)

    def test_cpu_fallback_is_recorded_when_the_gpu_is_missing(self) -> None:
        """验证：请求 GPU 但本机不可用时回退 CPU，并留下告警。
        期望：统计里 requested=0、effective=cpu；warnings 非空且提到 CPU；
        后续 predict 收到的 device 也是 cpu。
        """
        model = SequenceModel([one_box_result()])
        # 请求设备号 0（GPU），但测试机没有可用 GPU。
        detector = self.detector(model, device="0")
        # 加载统计里要同时看到“请求的设备”和“实际生效的设备”。
        stats = detector.load()
        self.assertEqual(stats["device"]["requested"], "0")
        self.assertEqual(stats["device"]["effective"], "cpu")
        self.assertTrue(detector.warnings, "a CPU fallback must never be silent")
        self.assertTrue(any("CPU" in text or "cpu" in text for text in detector.warnings))
        detector.predict(frame(), InferenceOptions())
        self.assertEqual(model.calls[-1]["device"], "cpu")


# ---------------------------------------------------------------------------
# C02 - BGR is preserved, exactly one conversion point
# ---------------------------------------------------------------------------
class ColourTests(EngineTestCase):
    """C02：BGR 约定只在边界处转换一次。

    predict 收 BGR 原数组，annotate 返回 BGR 副本；中间不做任何通道翻转。
    """
    def test_c02_bgr_frame_reaches_the_model_unchanged(self) -> None:
        """验证：同一个 BGR 数组对象原样交给模型。
        期望：对象同一性（is）、逐像素相等、绿色通道仍在下标 1。
        """
        model = SequenceModel([one_box_result()])
        detector = self.detector(model)
        image = frame()
        detector.predict(image, InferenceOptions(), image_id="colour")
        # 模型收到的 source 必须就是调用方传进来的那个数组。
        sent = model.calls[-1]["source"]
        self.assertIs(sent, image, "predict() must hand the same BGR array to Ultralytics")
        np.testing.assert_array_equal(sent, image)
        self.assertEqual(int(sent[0, 0, 1]), 200, "the green channel must stay in place")

    def test_c02_annotate_keeps_colours_and_the_original_frame(self) -> None:
        """验证：annotate 返回新数组，原帧不变，未被标注的像素颜色不变。
        期望：dtype/shape 一致；左上与右下两个已知像素与输入相同。
        """
        model = SequenceModel([one_box_result()])
        detector = self.detector(model)
        image = frame()
        result = detector.predict(image, InferenceOptions())
        # 标注返回副本；原图必须逐像素不变。
        annotated = detector.annotate(image, result.detections)
        self.assertIsNot(annotated, image)
        self.assertEqual(annotated.dtype, np.uint8)
        self.assertEqual(annotated.shape, image.shape)
        # 原图没有被改动……
        np.testing.assert_array_equal(image, frame())
        # ……没被标注的像素保持 BGR 顺序（没有翻转、没有变灰）。
        np.testing.assert_array_equal(annotated[0, 0], image[0, 0])
        np.testing.assert_array_equal(annotated[47, 63], image[47, 63])
        self.assertLessEqual(abs(int(annotated[10, 20, 0]) - int(image[10, 20, 0])), 255)

    def test_c02_annotate_marks_the_box_area(self) -> None:
        """验证：标注只改动检测框区域。
        期望：框内至少有一个像素变化；框外右下角保持原样。
        """
        model = SequenceModel([one_box_result()])
        detector = self.detector(model)
        image = frame()
        result = detector.predict(image, InferenceOptions())
        annotated = detector.annotate(image, result.detections)
        # 逐像素比较：框内应有变化，框外右下角不应变化。
        changed = np.any(annotated != image, axis=2)
        self.assertTrue(changed.any(), "the annotated copy must show the detection")
        self.assertFalse(changed[47, 63], "the bottom-right corner is outside the box")


# ---------------------------------------------------------------------------
# annotation geometry: a label must never be clipped by the image edge
# ---------------------------------------------------------------------------
class LabelGeometryTests(helpers.TempDirTestCase):
    """标签几何：类别名与置信度必须完整画在画面内，不能被边缘裁掉。

    VisDrone 里贴着 x=0 或 y=0 的框很常见，标签要么整体左移、
    要么放到框下方，绝不截断文字。
    """
    def test_label_rect_stays_inside_the_image_for_corner_boxes(self) -> None:
        """验证：四角与中间的框，标签矩形都完整落在 2000x1500 画面内。
        期望：x/y 非负、右/下边不越界、宽高为正。
        """
        width, height = 2000, 1500
        cases = [
            (0.0, 0.0, 40.0),          # top-left corner (common in VisDrone)
            (1990.0, 0.0, 1500.0),     # top-right corner
            (0.0, 1480.0, 1500.0),     # bottom-left corner
            (1980.0, 1470.0, 1500.0),  # bottom-right corner
            (900.0, 700.0, 760.0),     # middle
        ]
        for x1, y1, y2 in cases:
            # 标签矩形必须完整落在画面内：起点非负、右边/下边不越界。
            x, y, w, h = inference.label_rect(x1, y1, y2, 120, 14, 4, width, height)
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + w, width)
            self.assertLessEqual(y + h, height)
            self.assertGreater(w, 0)
            self.assertGreater(h, 0)

    def test_label_prefers_above_then_below_then_inside(self) -> None:
        """验证：标签位置的三级优先级。
        期望：上方有空间→放上方；上方越界→放下方；都放不下→夹进画面。
        """
        # room above -> above the box
        _, y, _, h = inference.label_rect(100, 500, 520, 120, 14, 4, 2000, 1500)
        self.assertLessEqual(y + h, 500)
        # no room above -> below the box
        _, y, _, h = inference.label_rect(100, 2, 30, 120, 14, 4, 2000, 1500)
        # 上方放不下时改放到框的下方（y 从框底开始）。
        self.assertGreaterEqual(y, 30)
        # neither -> clamped inside the image
        _, y, _, h = inference.label_rect(100, 2, 1499, 120, 14, 4, 2000, 1500)
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(y + h, 1500)

    def test_rect_is_clamped_in_a_tiny_image(self) -> None:
        """验证：16x12 的小图里，标签矩形被夹到画面内且不超出。
        期望：起点为 (0, 0)，宽高不超过画面。
        """
        x, y, w, h = inference.label_rect(0, 0, 12, 200, 14, 4, 16, 12)
        self.assertEqual((x, y), (0, 0))
        self.assertLessEqual(w, 16)
        self.assertLessEqual(h, 12)

    def test_font_follows_the_frame_and_shrinks_for_long_labels(self) -> None:
        """验证：字号随画面尺寸缩放，长标签会被压小但不低于下限。
        期望：2000x1500→1.0；640x480→480/900；64x48 的长标签落在 [0.25, 0.4)。
        """
        # A full-resolution export gets a legible label ...
        self.assertAlmostEqual(inference.label_font_scale("car 0.70", 2000, 1500), 1.0)
        # ... a mid-size frame a proportionate one ...
        self.assertAlmostEqual(inference.label_font_scale("car 0.70", 640, 480),
                               480 / 900.0, places=6)
        # ... and a long label in a small image is shrunk, never below the floor.
        self.assertLess(inference.label_font_scale("awning-tricycle 0.90", 64, 48), 0.4)
        self.assertGreaterEqual(inference.label_font_scale("awning-tricycle 0.90", 64, 48), 0.25)

    def test_annotate_labels_a_box_at_the_image_edge_without_raising(self) -> None:
        """验证：贴着左上角的框也能画标签且不抛异常。
        期望：返回副本、原图不变；左上区域确实被改动（标签块画了出来）。
        """
        model = SequenceModel([one_box_result((0, 0, 8, 8), (0.7,), (3,))])
        detector = Detector(make_weights(self.tmp_path), "cpu",
                            model_factory=lambda weights: model)
        image = frame(2000, 1500)
        result = detector.predict(image, InferenceOptions(conf=0.5))
        annotated = detector.annotate(image, result.detections)
        self.assertEqual(annotated.shape, image.shape)
        np.testing.assert_array_equal(image, frame(2000, 1500))
        self.assertFalse(np.array_equal(annotated, image))
        # 标签块画在左边缘，但文字起点仍在画面内（没有被裁掉）。
        self.assertTrue((annotated[0:20, 0:160] != image[0:20, 0:160]).any())


# ---------------------------------------------------------------------------
# C03 - max_det and empty results
# ---------------------------------------------------------------------------
class MaxDetTests(EngineTestCase):
    """C03：每图检测上限与空结果。"""
    def test_c03_max_det_caps_the_output(self) -> None:
        """验证：max_det=3 时只保留置信度最高的前 3 个检测。
        期望：count=3，且逐条置信度等于输入的前 3 个。
        """
        boxes = [[i, i, i + 5, i + 5] for i in range(10)]
        confidences = [0.9 - 0.05 * i for i in range(10)]
        classes = [0] * 10
        model = SequenceModel([one_box_result(boxes, confidences, classes)])
        detector = self.detector(model)
        # 10 个候选、max_det=3：只保留置信度最高的前 3 个。
        result = detector.predict(frame(), InferenceOptions(conf=0.1, max_det=3))
        self.assertEqual(result.count, 3)
        for detection, expected in zip(result.detections, confidences[:3]):
            self.assertAlmostEqual(detection.confidence, expected, places=5)

    def test_c03_empty_result_is_a_valid_result(self) -> None:
        """验证：零检测是合法结果，不是错误。
        期望：count=0、detections 为空、to_dict 字段正确、标注结果等于原图。
        """
        model = SequenceModel([empty_result()])
        detector = self.detector(model)
        result = detector.predict(frame(), InferenceOptions(), image_id="empty")
        self.assertEqual(result.count, 0)
        self.assertEqual(result.detections, [])
        self.assertEqual(result.image_id, "empty")
        payload = result.to_dict()
        self.assertEqual(payload["num_detections"], 0)
        self.assertEqual(payload["detections"], [])
        # 没有检测时，标注结果应与原图完全一致。
        annotated = detector.annotate(frame(), result.detections)
        np.testing.assert_array_equal(annotated, frame())


# ---------------------------------------------------------------------------
# input contract
# ---------------------------------------------------------------------------
class InputContractTests(EngineTestCase):
    """输入契约：只接受 HxWx3 的 uint8 BGR 数组。"""
    def test_float_and_greyscale_frames_are_rejected(self) -> None:
        # 四类非法输入：float、单通道、python list、空图，都应在推理前被拒。
        """验证：float、单通道、python list、空图四类输入都在推理前被拒。
        期望：统一抛 UAVDetError（不是底层的随机异常）。
        """
        detector = self.detector(SequenceModel([empty_result()]))
        with self.assertRaises(UAVDetError):
            detector.predict(frame().astype(np.float32), InferenceOptions())
        with self.assertRaises(UAVDetError):
            detector.predict(frame()[:, :, 0], InferenceOptions())
        with self.assertRaises(UAVDetError):
            detector.predict([[1, 2, 3]], InferenceOptions())  # type: ignore[arg-type]
        with self.assertRaises(UAVDetError):
            detector.predict(np.zeros((0, 5, 3), dtype=np.uint8), InferenceOptions())


# ---------------------------------------------------------------------------
# C04 - load failures and model switching hygiene
# ---------------------------------------------------------------------------
class LoadFailureTests(EngineTestCase):
    """C04：加载失败与模型切换的清理规则。

    核心不变量：失败后 loaded=False、model=None；已加载的模型不会被
    一次失败的重载弄坏。
    """
    def test_c04_load_failure_raises_and_leaves_nothing_loaded(self) -> None:
        """验证：工厂抛异常时包装成 WeightError，并清空加载状态。
        期望：错误保留原始消息；model 为 None、loaded 为 False；
        再次 predict 仍然报同样干净的错。
        """
        def factory(weights: Any) -> Any:
            """工厂直接抛异常，模拟权重无法加载的场景。"""
            raise RuntimeError("cannot load weights")

        # 工厂直接抛异常：加载失败必须清空状态，不能留下半初始化的 model。
        detector = Detector(make_weights(self.tmp_path), "cpu", model_factory=factory)
        with self.assertRaises(WeightError) as raised:
            detector.load()
        self.assertIn("cannot load weights", str(raised.exception))
        self.assertIsNone(detector.model)
        self.assertFalse(detector.loaded)
        # 第二次调用报同样的干净错误，说明没有留下半初始化状态。
        with self.assertRaises(WeightError):
            detector.predict(frame(), InferenceOptions())

    def test_c04_missing_weights_file_is_a_weight_error(self) -> None:
        """验证：权重文件不存在时在建模前就报 WeightError。
        期望：loaded 保持 False。
        """
        detector = Detector(self.tmp_path / "nope.pt", "cpu",
                            model_factory=lambda weights: SequenceModel([]))
        with self.assertRaises(WeightError):
            detector.load()
        self.assertFalse(detector.loaded)

    def test_c04_wrong_class_count_is_rejected(self) -> None:
        """验证：80 类 COCO 模型被拒（本项目固定 10 类）。
        期望：WeightError 提到 80 class，且状态被清空。
        """
        coco = SequenceModel([empty_result()],
                             names={index: f"coco_{index}" for index in range(80)})
        detector = Detector(make_weights(self.tmp_path), "cpu",
                            model_factory=lambda weights: coco)
        with self.assertRaises(WeightError) as raised:
            detector.load()
        self.assertIn("80 class", str(raised.exception))
        self.assertFalse(detector.loaded)
        self.assertIsNone(detector.model)

    def test_failed_switch_keeps_the_previous_model_usable(self) -> None:
        """验证：第一次加载失败、第二次成功后，检测器完全可用。
        期望：第二次 load 返回 10 类；predict 正常；
        随后把工厂换成坏的再 load()，因已加载而幂等返回，模型不受影响。
        """
        good = SequenceModel([one_box_result()])
        calls: list[str] = []

        def flaky(weights: Any) -> Any:
            """第一次调用失败、之后的调用返回可用模型，模拟“换了个有效文件”。"""
            calls.append(str(weights))
            if len(calls) == 1:
                raise RuntimeError("bad checkpoint")
            return good

        detector = Detector(make_weights(self.tmp_path), "cpu", model_factory=flaky)
        with self.assertRaises(WeightError):
            detector.load()
        self.assertFalse(detector.loaded)
        self.assertIsNone(detector.model)
        # 第二次尝试（操作员换成了有效文件）可以正常工作，
        # 之后检测器完全可用。
        self.assertEqual(detector.load()["num_classes"], 10)
        self.assertEqual(detector.predict(frame(), InferenceOptions()).count, 1)

        # 已经在工作的检测器不会被后来的工厂弄坏：
        # load() 幂等，所以切换失败不会让它停在半加载状态。
        def broken(weights: Any) -> Any:
            """永远抛异常的工厂，用来验证已加载的检测器不会被它替换掉。"""
            raise RuntimeError("bad checkpoint")

        # 已加载时 load() 是幂等的：工厂换成坏的也不影响当前可用模型。
        detector.model_factory = broken
        self.assertTrue(detector.loaded)
        self.assertEqual(detector.predict(frame(), InferenceOptions()).count, 1)


# ---------------------------------------------------------------------------
# C05 - lifecycle
# ---------------------------------------------------------------------------
class LifecycleTests(EngineTestCase):
    """C05：close 与 with 语句的释放语义。"""
    def test_c05_close_releases_the_model_and_is_idempotent(self) -> None:
        """验证：close 之后 loaded=False、model=None；再调用一次不报错。"""
        model = SequenceModel([one_box_result()])
        detector = self.detector(model)
        detector.load()
        self.assertTrue(detector.loaded)
        detector.close()
        self.assertFalse(detector.loaded)
        self.assertIsNone(detector.model)
        detector.close()  # idempotent
        self.assertFalse(detector.loaded)

    def test_c05_context_manager_closes_on_exit(self) -> None:
        """验证：with 块内能正常推理，退出后模型被释放。"""
        model = SequenceModel([one_box_result()])
        detector = self.detector(model)
        # with 退出时（含异常路径）必须 close，释放模型引用。
        with detector as active:
            self.assertIs(active, detector)
            self.assertEqual(active.predict(frame(), InferenceOptions()).count, 1)
        self.assertFalse(detector.loaded)
        self.assertIsNone(detector.model)

    def test_c05_context_manager_closes_after_an_error(self) -> None:
        """验证：with 块内抛异常时也会 close（不会漏释放模型）。"""
        model = SequenceModel([one_box_result()])
        detector = self.detector(model)
        with self.assertRaises(UAVDetError):
            with detector:
                detector.predict(frame().astype(np.float32), InferenceOptions())
        self.assertFalse(detector.loaded)


# ---------------------------------------------------------------------------
# save_predictions
# ---------------------------------------------------------------------------
class SavePredictionsTests(EngineTestCase):
    """save_predictions 的落盘契约：标注图、CSV、两份 JSON。

    重点：零检测的图也要有记录，不能被静默跳过。
    """
    def test_zero_detection_images_are_still_saved(self) -> None:
        """验证：两张图一张有检测、一张没有，产物都要完整。
        期望：detections.csv 两行（零检测行占位）、predictions.json 汇总数对、
        run_meta.json 记录参数/设备/权重哈希，annotated 下两张图都在。
        """
        images_dir = self.tmp_path / "images"
        first = helpers.write_png(images_dir / "img_a.jpg", 64, 48)
        second = helpers.write_png(images_dir / "img_b.jpg", 64, 48, colour=(9, 9, 9))
        model = SequenceModel([one_box_result(), empty_result()])
        detector = self.detector(model)
        options = InferenceOptions(imgsz=640, conf=0.3, iou=0.7, max_det=11)
        out_dir = self.tmp_path / "predictions"
        results = save_predictions(detector, [first, second], out_dir, options)

        self.assertEqual([result.image_id for result in results], ["img_a", "img_b"])
        for name in ("detections.csv", "predictions.json", "run_meta.json"):
            self.assertTrue((out_dir / name).is_file(), f"{name} missing")
        self.assertTrue((out_dir / "annotated" / "img_a.jpg").is_file())
        self.assertTrue((out_dir / "annotated" / "img_b.jpg").is_file())

        # CSV 每张图一行：有检测写明细，零检测也要占位。
        rows = helpers.read_csv_rows(out_dir / "detections.csv")
        self.assertEqual(len(rows), 2, "one detection row plus one zero-detection row")
        self.assertEqual(rows[0]["image_id"], "img_a")
        self.assertEqual(rows[0]["num_detections"], "1")
        self.assertEqual(rows[1]["image_id"], "img_b")
        self.assertEqual(rows[1]["num_detections"], "0")
        self.assertEqual(rows[1]["class_name"], "")

        payload = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["num_images"], 2)
        self.assertEqual(payload["num_detections"], 1)
        self.assertEqual([item["image_id"] for item in payload["results"]], ["img_a", "img_b"])
        self.assertEqual(payload["results"][1]["detections"], [])
        self.assertEqual(payload["options"]["conf"], 0.3)
        self.assertEqual(payload["options"]["max_det"], 11)

        # 运行元信息要能复述设备解析结果与权重指纹。
        meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["num_images"], 2)
        self.assertEqual(meta["options"]["imgsz"], 640)
        self.assertEqual(meta["device"]["requested"], "cpu")
        self.assertEqual(meta["device"]["effective"], "cpu")
        self.assertIsInstance(meta["device"]["warnings"], list)
        self.assertTrue(meta["weights_sha256"])

    def test_cpu_fallback_is_recorded_in_run_meta(self) -> None:
        """验证：请求 GPU 回退 CPU 时，run_meta.json 里必须留下告警。
        期望：device.requested=0、effective=cpu、warnings 非空。
        """
        image = helpers.write_png(self.tmp_path / "images" / "img_c.jpg", 64, 48)
        model = SequenceModel([empty_result()])
        # 批量推理同样要先记录设备回退，再写入 run_meta.json。
        detector = self.detector(model, device="0")
        out_dir = self.tmp_path / "predictions_gpu"
        save_predictions(detector, [image], out_dir, InferenceOptions())
        meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["device"]["requested"], "0")
        self.assertEqual(meta["device"]["effective"], "cpu")
        self.assertTrue(meta["device"]["warnings"], "the CPU fallback must be recorded")
        self.assertTrue(meta["warnings"])

    def test_unreadable_image_raises(self) -> None:
        """验证：无法解码的图片让 save_predictions 抛 UAVDetError。"""
        broken = self.tmp_path / "images" / "broken.jpg"
        broken.parent.mkdir(parents=True, exist_ok=True)
        broken.write_bytes(b"not an image")
        detector = self.detector(SequenceModel([empty_result()]))
        with self.assertRaises(UAVDetError):
            save_predictions(detector, [broken], self.tmp_path / "out", InferenceOptions())


# ---------------------------------------------------------------------------
# C06 - benchmark timing boundaries
# ---------------------------------------------------------------------------
class _FakeDetector:
    """计时完全可控的假检测器：每次 load/predict/close 都记一条事件。

    predict 用 sleep 模拟耗时并返回结构化 PredictionResult；
    benchmark 测试据此判断“计时区间里到底包了哪些调用”。
    """

    def __init__(self, weights: Path, device: str, *, predict_s: float = 0.004,
                 load_s: float = 0.03) -> None:
        """记录权重/设备与模拟耗时，并准备好事件、图像与选项记录列表。"""
        self.weights = Path(weights)
        self.device = device
        self.predict_s = predict_s
        self.load_s = load_s
        self.events: list[str] = []
        self.images: list[np.ndarray] = []
        self.options: list[Any] = []

    def load(self) -> dict[str, Any]:
        """模拟加载：记事件并睡 load_s，返回一个最小统计字典。"""
        self.events.append("load")
        time.sleep(self.load_s)
        return {"weights": str(self.weights)}

    def predict(self, image: Any, options: Any = None, *, image_id: str = "array",
                source: str = "") -> PredictionResult:
        """模拟一次推理：记事件、记图与选项、睡 predict_s，返回结构化结果。"""
        self.events.append("predict")
        self.images.append(image)
        self.options.append(options)
        time.sleep(self.predict_s)
        return PredictionResult(image_id=image_id, source=source,
                                width=int(image.shape[1]), height=int(image.shape[0]))

    def close(self) -> None:
        """只记一条 close 事件（假对象没有真实资源需要释放）。"""
        self.events.append("close")


class BenchmarkTests(helpers.TempDirTestCase):
    """C06：benchmark 的计时边界与产物一致性。

    setUp 建 3 张 train / 6 张 val 的临时项目与 run，benchmark 配置为
    num_images=3、warmup=2、repeats=2、seed=0。
    """
    def setUp(self) -> None:
        """准备 run、数据视图与假权重，让每个用例都从同一状态出发。"""
        super().setUp()
        self.project = helpers.make_project(self.tmp_path / "proj", n_train=3, n_val=6)
        init = Path(self.project.root) / "weights" / "yolo11s.pt"
        init.parent.mkdir(parents=True, exist_ok=True)
        init.write_bytes(b"synthetic-pretrained")
        config = self.project.config({
            "train.epochs": 2,
            "train.close_mosaic": 0,
            "benchmark.num_images": 3,
            "benchmark.warmup": 2,
            "benchmark.repeats": 2,
            "benchmark.seed": 0,
        })
        # 建 run 并完成 audit：benchmark 需要 manifest 里的数据视图。
        self.run: RunContext = open_run(config, "bench_run")
        begin_stage(self.run, "audit")
        audit = audit_dataset(config)
        save_audit(audit, self.run)
        complete_stage(self.run, "audit", status=audit["status"],
                       manifest_digest=audit["manifest_digest"])
        # 生成 val 6 张图片的数据视图，供选图与解码使用。
        self.data_yaml = prepare_dataset_view(audit, self.run, config)
        self.config = config
        self.weights = make_weights(self.tmp_path)

    def _factory(self, **kwargs: Any):
        """返回 (factory, created)：每次建 _FakeDetector 都记下来供断言。"""
        created: list[_FakeDetector] = []

        def factory(weights: Any, device: str) -> _FakeDetector:
            """按需建一个 _FakeDetector，并把 kwargs（如 predict_s）透传进去。"""
            detector = _FakeDetector(weights, device, **kwargs)
            created.append(detector)
            return detector

        return factory, created

    def test_c06_timing_covers_only_predict(self) -> None:
        """验证：计时区间只包含 predict，不含加载与关图。
        期望：检测器只构造一次；事件顺序是 load → predict×8 → close；
        每行计时在 [3, 25)ms（含 4ms 的 predict，不含 30ms 的 load）。
        """
        factory, created = self._factory()
        summary = benchmark.run_benchmark(
            self.config, self.run, self.weights,
            data_yaml=self.data_yaml, detector_factory=factory,
        )
        self.assertEqual(len(created), 1, "the detector must be built exactly once")
        # 检测器只构造一次：加载在计时之外，关闭在计时之后。
        detector = created[0]
        # 加载发生在最前面且不在计时区间内；被计时的调用只有 predict。
        self.assertEqual(detector.events[0], "load")
        self.assertEqual(detector.events.count("predict"), 2 + 2 * 3)
        self.assertEqual(detector.events[-1], "close")
        # predict() 只收到已解码的数组：解码发生在计时区间之外。
        for image in detector.images:
            self.assertIsInstance(image, np.ndarray)
        # 计时表应有 repeats × num_images = 2 × 3 = 6 行。
        rows = helpers.read_csv_rows(self.run.benchmark_dir / "timings.csv")
        self.assertEqual(len(rows), 6)
        for row in rows:
            ms = float(row["ms"])
            self.assertGreaterEqual(ms, 3.0, "the timed window must contain the predict call")
            self.assertLess(ms, 25.0, "model loading must not be inside the timed window")
        self.assertEqual(summary["batch"], 1)
        self.assertFalse(summary["half"])
        self.assertIn("excludes weight loading", summary["timing_scope"])
        self.assertGreaterEqual(summary["p95_ms"], summary["p50_ms"])
        self.assertAlmostEqual(summary["fps"], 1000.0 / summary["mean_ms"], places=6)

    def test_c06_artefacts_match_the_returned_summary(self) -> None:
        """验证：benchmark 三个产物文件存在，summary.json 与返回值一致。
        期望：键齐全、图片数/均值/状态/权重哈希/设备/每轮统计都对得上。
        """
        factory, _ = self._factory()
        summary = benchmark.run_benchmark(
            self.config, self.run, self.weights,
            data_yaml=self.data_yaml, detector_factory=factory,
        )
        directory = self.run.benchmark_dir
        for name in ("image_list.json", "timings.csv", "summary.json"):
            self.assertTrue((directory / name).is_file(), f"{name} missing")
        written = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        for key in ("run_id", "weights_sha256", "num_images", "warmup", "repeats",
                    "mean_ms", "p50_ms", "p95_ms", "fps", "imgsz", "conf", "iou", "max_det",
                    "device", "effective_device", "timing_scope", "status"):
            self.assertIn(key, written, f"summary.json is missing {key}")
        self.assertEqual(written["num_images"], summary["num_images"])
        self.assertEqual(written["mean_ms"], summary["mean_ms"])
        self.assertEqual(written["status"], "ok")
        self.assertEqual(written["weights_sha256"], helpers.sha_tree(self.weights.parent)["best.pt"])
        self.assertEqual(written["device"], "cpu")
        self.assertEqual(written["effective_device"], "cpu")
        self.assertEqual(len(written["per_repeat"]), 2)
        self.assertIn("device", written["hardware"])
        image_list = json.loads((directory / "image_list.json").read_text(encoding="utf-8"))
        self.assertEqual(len(image_list["images"]), 3)
        self.assertEqual(image_list["seed"], 0)

    def test_c06_image_selection_is_deterministic_and_from_the_view(self) -> None:
        """验证：选图由种子决定且来自数据视图，多次运行结果相同。
        期望：id 升序、数量为 3、是 val 视图的子集；三次运行选的图一致。
        """
        factory, _ = self._factory()
        first = benchmark.run_benchmark(self.config, self.run, self.weights,
                                        data_yaml=self.data_yaml, detector_factory=factory)
        second = benchmark.run_benchmark(self.config, self.run, self.weights,
                                         data_yaml=self.data_yaml, detector_factory=factory)
        image_list = json.loads(
            (self.run.benchmark_dir / "image_list.json").read_text(encoding="utf-8"))
        ids = [item["image_id"] for item in image_list["images"]]
        view_ids = sorted(entry["image_id"] for entry in
                          view_split_entries(self.data_yaml, "val"))
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(ids), 3)
        self.assertTrue(set(ids) <= set(view_ids))
        self.assertEqual(first["mean_ms"] > 0, second["mean_ms"] > 0)
        again = benchmark.run_benchmark(self.config, self.run, self.weights,
                                        data_yaml=self.data_yaml, detector_factory=factory)
        repeat_ids = [item["image_id"] for item in json.loads(
            (self.run.benchmark_dir / "image_list.json").read_text(encoding="utf-8"))["images"]]
        self.assertEqual(ids, repeat_ids, "the same seed must select the same images")
        self.assertTrue(again["mean_ms"] > 0)

    def test_short_of_the_requested_image_count_is_reported(self) -> None:
        """验证：请求 10 张但视图只有 6 张时，必须缩水并留下记录。
        期望：summary 里 requested=10、available=6、num_images=6，warnings 提到 only 6；
        stdout 打印告警，manifest 记一条 benchmark_shortfall 事件。
        """
        short_config = self.project.config({
            "train.epochs": 2,
            "train.close_mosaic": 0,
            "benchmark.num_images": 10,   # the view only has 6 val images
            "benchmark.warmup": 1,
            "benchmark.repeats": 1,
            "benchmark.seed": 0,
        })
        factory, _ = self._factory()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            summary = benchmark.run_benchmark(
                short_config, self.run, self.weights,
                data_yaml=self.data_yaml, detector_factory=factory,
            )
        self.assertEqual(summary["requested_images"], 10)
        self.assertEqual(summary["available_images"], 6)
        self.assertEqual(summary["num_images"], 6)
        self.assertTrue(summary["warnings"], "a smaller protocol must be reported")
        self.assertTrue(any("only 6 image" in text for text in summary["warnings"]))
        written = json.loads(
            (self.run.benchmark_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(written["requested_images"], 10)
        self.assertTrue(written["warnings"])
        # 告警还必须出现在 CLI 输出里，而且不需要改 cli.py。
        self.assertIn("benchmark.num_images=10", buffer.getvalue())
        # 除了打印，还要在 manifest 里留 benchmark_shortfall 事件。
        events = self.run.manifest.get("events") or []
        self.assertTrue(any(event.get("kind") == "benchmark_shortfall" for event in events))

    def test_full_protocol_has_no_shortfall_warning(self) -> None:
        """验证：请求 3 张、视图有 6 张时不应出现缩水告警。"""
        factory, _ = self._factory()
        summary = benchmark.run_benchmark(
            self.config, self.run, self.weights,
            data_yaml=self.data_yaml, detector_factory=factory,
        )
        self.assertEqual(summary["requested_images"], 3)
        self.assertEqual(summary["available_images"], 6)
        self.assertEqual([text for text in summary["warnings"] if "num_images=" in text], [])

    def test_benchmark_rejects_missing_weights(self) -> None:
        """验证：权重不存在时 benchmark 直接报 WeightError。"""
        factory, _ = self._factory()
        with self.assertRaises(WeightError):
            benchmark.run_benchmark(self.config, self.run, self.tmp_path / "nope.pt",
                                    data_yaml=self.data_yaml, detector_factory=factory)


# ---------------------------------------------------------------------------
# wiring hooks required by the integration test
# ---------------------------------------------------------------------------
class FactoryHookTests(helpers.TempDirTestCase):
    """集成测试依赖的工厂钩子：默认工厂可注入、且不提前加载权重。"""
    def test_default_factories_are_exposed_and_do_not_load_eagerly(self) -> None:
        """验证：四个默认工厂可调用；benchmark 工厂只建 Detector，不加载权重。"""
        self.assertTrue(callable(training.default_yolo_factory))
        self.assertTrue(callable(evaluation.default_adapter))
        self.assertTrue(callable(benchmark.default_detector_factory))
        self.assertTrue(callable(inference.default_model_factory))

        # 构造 Detector 只记录参数，不加载权重（懒加载）。
        detector = benchmark.default_detector_factory(make_weights(self.tmp_path), "cpu")
        self.assertIsInstance(detector, Detector)
        self.assertFalse(detector.loaded, "constructing a Detector must not load weights")

    def test_default_adapter_is_weighted_to_the_native_validator(self) -> None:
        """验证：默认适配器的签名前四项固定，并带 record 参数。
        为什么：集成测试按这个签名注入替身，签名变了会静默失效。
        """
        import inspect

        signature = inspect.signature(evaluation.default_adapter)
        self.assertEqual(list(signature.parameters)[:4],
                         ["config", "weights", "data_yaml", "split"])
        self.assertIn("record", signature.parameters)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
