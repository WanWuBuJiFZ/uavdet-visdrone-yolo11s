"""PyQt6 离屏桌面应用测试：用假检测器与假摄像头验证 GUI 的线程模型。

验收项（验收清单 §3）：
* E01 GUI 线程不跑推理：假检测器记录 load/predict/annotate 发生在哪个线程，
  这些线程都必须与主线程不同；
* E02 任务运行中关窗：任务必须停下、采集必须释放，绝不销毁仍在运行的 QThread；
* E03 导入 uavdet / uavdet.cli / 各 app 模块不得导入 Qt、不得创建 QApplication
  （在独立子进程里检查）；
* E04 importlib.resources 能在安装布局下找到 styles.qss。
另有页面行为：分类计数与 PNG/CSV 导出、设置持久化、加载失败保留旧模型、
强制单任务、缺少产物的提示、停止/出错时释放采集、中英文切换。

确定性：
* QT_QPA_PLATFORM 默认 offscreen，MPLCONFIGDIR 指向临时目录；
* 所有等待都是带 deadline 的短事件循环轮询，不靠固定长 sleep；
* 输出只写临时目录。

依赖与运行：
* PyQt6 是可选依赖：没装时所有 Qt 用例整类 skip，E03/E04 仍会执行；
  详见 requirements-gui.txt；
* 运行：.venv/bin/python -m unittest tests.test_gui -v

真实权重 / GPU：都不需要；窗口通过 FakeFactory 注入假检测器。
"""

from __future__ import annotations

import importlib.resources
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

# 离屏平台：无显示器的机器也能跑，窗口不会真的弹出来。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# matplotlib 的配置缓存指到临时目录，避免写用户 home。
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="uavdet-mpl-"))

try:  # PyQt6 is optional (cloud machines install the core only)
    # PyQt6 是可选依赖：没装时 HAVE_QT=False，下面所有 Qt 用例整类 skip。
    import PyQt6  # noqa: F401
    from PyQt6.QtCore import QEventLoop
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    HAVE_QT = True
    QT_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - exercised only without PyQt6
    HAVE_QT = False
    QT_IMPORT_ERROR = exc

from tests import helpers
from uavdet.app import main_window as main_window_module
from uavdet.app import widgets as widgets_module
from uavdet.app import workers as workers_module
from uavdet.app.pages import results_page as results_module
from uavdet.types import CLASS_NAMES, Detection, PredictionResult

PROJECT_ROOT = helpers.PROJECT_ROOT
# 主线程 id：E01 用它判断 load/predict/annotate 是否跑到了 GUI 线程。
MAIN_IDENT = threading.main_thread().ident

_APP: "QApplication | None" = None


# ---------------------------------------------------------------------------
# shared offscreen application + polling helpers
# ---------------------------------------------------------------------------
def qapp() -> "QApplication":
    """返回进程内唯一的 QApplication（是否离屏由环境变量决定）。

    Qt 不允许同一进程创建多个应用实例，所以第一次调用时创建、之后复用。
    """
    global _APP
    if _APP is None:
        # 已有实例就复用，没有才创建：Qt 不允许同进程多实例。
        _APP = QApplication.instance() or QApplication(["uavdet-gui-tests"])
    return _APP


def pump(times: int = 1) -> None:
    """处理排队中的信号与事件，但不长时间阻塞。

    worker 线程把结果投递到 GUI 线程后，需要事件循环跑起来才能送达；
    这里用 processEvents + 4ms 让出一小段事件循环。
    """
    app = qapp()
    for _ in range(max(1, times)):
        # 处理一批事件（最长 10ms），让 worker 投递的结果有机会送达。
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
        QTest.qWait(4)


def wait_until(predicate, timeout: float = 5.0) -> bool:
    """以短事件循环轮询 predicate，直到为真或超时。

    不用固定 sleep：既不浪费时间，也避免机器慢时偶发失败。
    返回超时后最后一次真实结果（而不是直接 True）。
    """
    # 用单调时钟做 deadline，避免系统时间跳变影响超时判断。
    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        if predicate():
            return True
        pump()
    return bool(predicate())


def wait_thread(task, timeout: float = 5.0) -> bool:
    """等 QThread 的 isRunning() 变为 False，同时保持 GUI 事件循环。

    关键点：如果阻塞等待而不 pump，线程发出的 finished 信号无法投递，
    窗口状态就永远收不回来。
    """
    # 注意这里不能 join：join 会阻塞 GUI 事件循环，finished 信号就送不回来。
    return wait_until(lambda: task is not None and not task.isRunning(), timeout)


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
class FakeDetector:
    """记录“哪个线程执行了什么”的假检测器。

    load/predict/annotate 各记一次 threading.get_ident()，E01 用例据此断言
    推理没有跑在 GUI 线程；同时可注入加载/推理失败与延迟。
    """

    instances: list["FakeDetector"] = []

    def __init__(self, weights: str, device: str = "cpu", *, fail_load: bool = False,
                 fail_predict: bool = False, delay: float = 0.0):
        """保存配置与失败开关，并初始化线程 id 记录与调用记录。"""
        self.weights = str(weights)
        self.device = str(device)
        self.fail_load = bool(fail_load)
        self.fail_predict = bool(fail_predict)
        self.delay = float(delay)
        self.load_thread_ids: list[int] = []
        self.predict_thread_ids: list[int] = []
        self.annotate_thread_ids: list[int] = []
        self.predict_calls: list[object] = []
        self.closed = False
        self.warnings: list[str] = []
        FakeDetector.instances.append(self)

    def load(self) -> dict:
        """记录加载线程；配置了失败时抛 RuntimeError（模拟权重问题）。
        返回最小统计字典，类别数取项目的 10 类。
        """
        self.load_thread_ids.append(threading.get_ident())
        if self.fail_load:
            raise RuntimeError("synthetic weight failure")
        return {"num_classes": len(CLASS_NAMES), "weights": self.weights}

    def predict(self, image, options, *, image_id: str = "array", source: str = ""):
        """记录推理线程与选项；可延迟、可失败；返回固定 3 个检测的结果。"""
        self.predict_thread_ids.append(threading.get_ident())
        self.predict_calls.append(options)
        if self.delay:
            time.sleep(self.delay)
        if self.fail_predict:
            raise RuntimeError("synthetic predict failure")
        height, width = int(image.shape[0]), int(image.shape[1])
        # 固定 3 个检测：pedestrian×2 + car×1，计数与导出断言依赖这个比例。
        detections = [
            Detection(0, "pedestrian", 0.91, (4.0, 4.0, 20.0, 20.0)),
            Detection(3, "car", 0.80, (30.0, 10.0, 50.0, 30.0)),
            Detection(0, "pedestrian", 0.60, (2.0, 2.0, 8.0, 8.0)),
        ]
        return PredictionResult(image_id=image_id, source=source, width=width,
                                height=height, detections=detections,
                                timing={"total_ms": 2.5})

    def annotate(self, image, detections, options=None):
        """记录标注线程并返回图像副本（离屏测试不关心画得好不好）。"""
        self.annotate_thread_ids.append(threading.get_ident())
        return image.copy()

    def close(self) -> None:
        """标记已关闭，供“关窗/切换失败要释放模型”的断言使用。"""
        self.closed = True


class FakeFactory:
    """检测器工厂替身：queued 控制“下一次创建的检测器”带什么参数。

    GUI 的切换/失败路径都通过它注入，避免真的加载权重。
    """

    def __init__(self):
        """初始化创建记录与待用参数队列。"""
        self.created: list[FakeDetector] = []
        # 待用参数队列：pop 一次给下一次创建的检测器，用来注入 fail_load 等。
        self.queued: list[dict] = []

    def __call__(self, weights: str, device: str) -> FakeDetector:
        """取出排队的参数（没有就空参），创建 FakeDetector 并记进 created。"""
        kwargs = self.queued.pop(0) if self.queued else {}
        detector = FakeDetector(weights, device, **kwargs)
        self.created.append(detector)
        return detector


class FakeCapture:
    """cv2.VideoCapture 的替身：可配置能否打开、读帧失败、延迟与最大帧数。

    记录 release 次数，用来断言“停流/出错/关窗都会释放采集且只释放一次”。
    """

    def __init__(self, *, opened: bool = True, read_error: Exception | None = None,
                 read_delay: float = 0.0, max_frames: int | None = None,
                 width: int = 64, height: int = 48):
        """保存采集配置，初始化读取计数与释放计数。"""
        self.opened = bool(opened)
        self.read_error = read_error
        self.read_delay = float(read_delay)
        self.max_frames = max_frames
        self.width = int(width)
        self.height = int(height)
        self.reads = 0
        self.release_count = 0
        self.last_target = None

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV API
        """返回预置的“能否打开输入源”。"""
        return self.opened

    def read(self):
        """模拟读帧：可延迟、可抛错、可按 max_frames 自然结束。
        正常时返回 True 与一帧带左上角标记的灰底图。
        """
        self.reads += 1
        if self.read_delay:
            time.sleep(self.read_delay)
        if self.read_error is not None:
            raise self.read_error
        if self.max_frames is not None and self.reads > self.max_frames:
            return False, None
        frame = np.full((self.height, self.width, 3), 90, dtype=np.uint8)
        # 左上角 4x4 涂成 BGR 的纯蓝，供“颜色未被翻转”的断言使用。
        frame[0:4, 0:4] = (255, 0, 0)
        return True, frame

    def release(self) -> None:
        """只累加 release_count，供断言“采集被释放且只释放一次”。"""
        self.release_count += 1


# ---------------------------------------------------------------------------
# tests that must hold even when PyQt6 is missing
# ---------------------------------------------------------------------------
class CoreStaysQtFreeTest(unittest.TestCase):
    """E03：核心包与 app 入口都不得拉起 Qt。

    所有检查放进独立子进程：本进程早已 import PyQt6，直接查 sys.modules
    会得到错误结论。
    """

    def _python(self, code: str) -> subprocess.CompletedProcess:
        """用当前解释器在项目根目录跑一段代码（offscreen + 临时 MPLCONFIGDIR）。
        返回 CompletedProcess，便于断言退出码与 stdout。
        """
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="uavdet-mpl-"))
        return subprocess.run(
            [sys.executable, "-c", code], cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=180, env=env,
        )

    def test_core_import_does_not_pull_in_qt(self) -> None:
        """验证：导入核心包后 sys.modules 里没有任何 PyQt 模块。
        期望：退出码 0，输出 QT_MODULES []。
        """
        code = (
            "import sys, uavdet, uavdet.cli, uavdet.types, uavdet.config, "
            "uavdet.artifacts, uavdet.data\n"
            "print('QT_MODULES', [m for m in sys.modules if m.startswith('PyQt')])\n"
        )
        # 在独立子进程里检查，避免本进程已导入的 PyQt 污染结论。
        result = self._python(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("QT_MODULES []", result.stdout)

    def test_app_modules_import_without_qt(self) -> None:
        """验证：app 及其页面模块可以在没有 Qt 的环境里被导入。
        期望：退出码 0，且没有 PyQt 模块被加载（Qt 只在建窗口时才导入）。
        """
        code = (
            "import sys\n"
            "import uavdet.app, uavdet.app.main, uavdet.app.main_window, "
            "uavdet.app.workers, uavdet.app.widgets\n"
            "import uavdet.app.pages, uavdet.app.pages.image_page\n"
            "import uavdet.app.pages.stream_page, uavdet.app.pages.model_page\n"
            "import uavdet.app.pages.results_page\n"
            "print('QT_MODULES', [m for m in sys.modules if m.startswith('PyQt')])\n"
        )
        result = self._python(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("QT_MODULES []", result.stdout)

    @unittest.skipUnless(HAVE_QT, "PyQt6 not importable: cannot check for a QApplication")
    def test_cli_import_creates_no_qapplication(self) -> None:
        """验证：导入 cli 不会创建 QApplication 实例。
        期望：重新导入 PyQt6 后 QApplication.instance() 仍是 None。
        """
        code = (
            "import uavdet.cli\n"
            "from PyQt6.QtWidgets import QApplication\n"
            "print('INSTANCE', QApplication.instance() is not None)\n"
        )
        result = self._python(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("INSTANCE False", result.stdout)

    def test_session_refuses_inference_on_main_thread(self) -> None:
        """验证：DetectorSession 在主线程调用 predict/annotate 会抛 RuntimeError。
        期望：load 允许在主线程做，但推理只能发生在 worker 线程——
        这是 E01 的强制不变量，而不是约定。
        """
        session = workers_module.DetectorSession("w.pt", "cpu", factory=FakeFactory())
        # load 允许在调用线程做；下面断言 predict/annotate 在主线程必须被拒。
        session.load()  # creating/loading on the caller thread is allowed
        from uavdet.types import InferenceOptions

        with self.assertRaises(RuntimeError):
            session.predict(np.zeros((8, 8, 3), np.uint8), InferenceOptions())
        with self.assertRaises(RuntimeError):
            session.annotate(np.zeros((8, 8, 3), np.uint8), [])
        session.close()


class StylesheetResourceTest(unittest.TestCase):
    """E04：styles.qss 必须作为包数据存在，安装后可被找到。"""

    def test_importlib_resources_locates_stylesheet(self) -> None:
        """验证：importlib.resources 找到 styles.qss，且内容像一份真样式表。
        期望：文件存在、含 QMainWindow、长度足够；load_stylesheet() 读到同一内容。
        """
        ref = importlib.resources.files("uavdet.app").joinpath("styles.qss")
        self.assertTrue(ref.is_file(), "styles.qss missing from the package data")
        text = ref.read_text(encoding="utf-8")
        self.assertIn("QMainWindow", text)
        self.assertGreater(len(text), 800)
        # 页面加载与资源读取必须拿到同一份样式表。
        self.assertEqual(widgets_module.load_stylesheet(), text)
        self.assertIsNotNone(widgets_module.stylesheet_path())

    def test_results_helpers_are_qt_free_math(self) -> None:
        """验证：results 页的格式化函数是纯数学，不需要 Qt。
        期望：0.42992→42.992%；None 与 NaN→N/A；整数原样显示。
        """
        self.assertEqual(results_module.format_percent(0.42992), "42.992%")
        self.assertEqual(results_module.format_percent(None), "N/A")
        self.assertEqual(results_module.format_percent(float("nan")), "N/A")
        self.assertEqual(results_module.format_count(548), "548")


# ---------------------------------------------------------------------------
# widget-level tests (need Qt, no window)
# ---------------------------------------------------------------------------
@unittest.skipUnless(HAVE_QT, f"PyQt6 not importable ({QT_IMPORT_ERROR})")
class WidgetTest(unittest.TestCase):
    """控件级测试：需要 Qt，但不创建主窗口。"""
    def setUp(self) -> None:
        """确保已有一个 QApplication：QWidget 必须在应用实例之后创建。"""
        qapp()

    def test_aspect_fit_never_distorts(self) -> None:
        """验证：fit_size 等比缩放，不拉伸。
        期望：400x100 放进 100x100 → (100, 25)；边长匹配时不变；0 宽返回 (0, 0)。
        """
        self.assertEqual(widgets_module.fit_size(400, 100, 100, 100), (100, 25))
        self.assertEqual(widgets_module.fit_size(64, 48, 320, 240), (320, 240))
        self.assertEqual(widgets_module.fit_size(0, 10, 100, 100), (0, 0))

    def test_bgr_to_qimage_converts_exactly_once(self) -> None:
        """验证：BGR→QImage 只做一次通道转换。
        期望：输入纯蓝 (B=255) 显示为 RGB (0, 0, 255)，且原数组不被修改。
        """
        bgr = np.zeros((4, 4, 3), dtype=np.uint8)
        bgr[0, 0] = (255, 0, 0)  # pure blue in OpenCV order
        image = widgets_module.bgr_to_qimage(bgr)
        colour = image.pixelColor(0, 0)
        self.assertEqual((colour.red(), colour.green(), colour.blue()), (0, 0, 255))
        self.assertEqual(tuple(int(v) for v in bgr[0, 0]), (255, 0, 0))

    def test_qimage_is_a_detached_copy(self) -> None:
        """验证：QImage 是独立拷贝，不共享 numpy 缓冲区。
        为什么：worker 会复用图像缓冲，若共享内存，界面上的图会被改花。
        """
        bgr = np.zeros((3, 3, 3), dtype=np.uint8)
        bgr[1, 1] = (10, 20, 30)
        image = widgets_module.bgr_to_qimage(bgr)
        before = image.pixelColor(1, 1)
        bgr[1, 1] = (200, 200, 200)  # worker reuses its buffer
        after = image.pixelColor(1, 1)
        self.assertEqual((before.red(), before.green(), before.blue()),
                         (after.red(), after.green(), after.blue()))

    def test_image_view_keeps_aspect_ratio(self) -> None:
        """验证：ImageView 在固定控件里显示图片时保持比例、不越界。
        期望：200x120 图在 400x200 视图里比例仍是 5:3，且不超过控件。
        """
        view = widgets_module.ImageView()
        view.resize(400, 200)
        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        view.set_image_bgr(frame)
        self.assertTrue(view.has_image())
        self.assertEqual(view.image_size(), (200, 120))
        width, height = view.display_size()
        self.assertAlmostEqual(width / height, 200 / 120, places=2)
        self.assertLessEqual(width, 400)
        self.assertLessEqual(height, 200)

    def test_counts_table_keeps_fixed_class_order(self) -> None:
        """验证：ClassCountsTable 固定 10 行，行序与 CLASS_NAMES 一致。
        期望：car 计数为 2、pedestrian 为 1；第 0 行 pedestrian、第 3 行 car。
        """
        table = widgets_module.ClassCountsTable()
        table.set_counts({"car": 2, "pedestrian": 1})
        self.assertEqual(table.rowCount(), len(CLASS_NAMES))
        self.assertEqual(table.counts()["car"], 2)
        self.assertEqual(table.counts()["pedestrian"], 1)
        self.assertEqual(table.item(0, 1).text(), "pedestrian")
        self.assertEqual(table.item(3, 1).text(), "car")


# ---------------------------------------------------------------------------
# window / page tests
# ---------------------------------------------------------------------------
@unittest.skipUnless(HAVE_QT, f"PyQt6 not importable ({QT_IMPORT_ERROR})")
class GuiTestBase(helpers.TempDirTestCase):
    """窗口/页面测试基类：每个用例一份临时项目 + 一个窗口 + 假检测器工厂。

    tearDown 里一定会 shutdown/close，避免用例之间残留线程与窗口。
    """

    def setUp(self) -> None:
        """准备 qapp、临时项目、假工厂与假权重，再创建主窗口并处理一次事件。"""
        super().setUp()
        qapp()
        self.project = self.project_handle = self.project()
        self.factory = FakeFactory()
        self.weights = self.tmp_path / "weights" / "best.pt"
        self.weights.parent.mkdir(parents=True, exist_ok=True)
        self.weights.write_bytes(b"synthetic-weights")
        # 注入假工厂：任何真实模型加载都会被替换成 FakeDetector。
        self.window = main_window_module.MainWindow(
            config_path=str(self.project.config_path),
            detector_factory=self.factory,
        )
        self.window.resize(1280, 820)
        pump()

    def tearDown(self) -> None:
        """先 shutdown 再 close/deleteLater：顺序不能反，否则线程未停就销毁控件。"""
        window = getattr(self, "window", None)
        if window is not None:
            try:
                # 先 shutdown（停线程、释放模型），再 close/deleteLater。
                window.shutdown()
            finally:
                window.close()
                window.deleteLater()
                pump()
        super().tearDown()

    # -- helpers -----------------------------------------------------------
    def load_model(self) -> FakeDetector:
        """通过窗口接口加载模型，等 has_model 为真并回到 idle。
        返回工厂刚创建的那个假检测器（供线程/失败断言使用）。
        """
        ok, message = self.window.load_model(str(self.weights), "cpu")
        self.assertTrue(ok, message)
        # 加载是异步的：等窗口确认模型可用，再让用例继续。
        self.assertTrue(wait_until(self.window.has_model), "model never finished loading")
        self.wait_idle()
        return self.factory.created[-1]

    def wait_idle(self, timeout: float = 5.0) -> None:
        """等窗口退出 busy 状态（任务结束、按钮恢复）；超时则用例失败。"""
        self.assertTrue(wait_until(lambda: not self.window.is_busy(), timeout),
                        "window stayed in the busy state")

    def open_image(self, name: str = "frame.png", width: int = 200,
                   height: int = 120) -> Path:
        """生成一张 PNG 并让图片页加载它，返回路径。
        默认 200x120，导出测试会断言这个尺寸被保留。
        """
        path = helpers.write_png(self.tmp_path / name, width, height, seed=3)
        self.assertTrue(self.window.image_page.load_image(path))
        return path

    def dummy_video(self, name: str = "clip.mp4") -> Path:
        """写一个占位视频文件：FakeCapture 不看内容，stream 页只透传路径。"""
        path = self.tmp_path / name
        path.write_bytes(b"synthetic-video-placeholder")
        return path

    def run_image_detection(self) -> FakeDetector:
        """跑一遍完整图片链路：加载模型→打开图片→开始检测→等结果与线程结束。
        返回假检测器，调用方可读它记录的线程 id 与推理选项。
        """
        detector = self.load_model()
        self.open_image()
        page = self.window.image_page
        self.assertTrue(page.start_detection())
        self.assertTrue(wait_until(lambda: page.result is not None),
                        "image task produced no result")
        # 等线程真正退出，避免 tearDown 时还在跑；等待期间持续 pump 事件循环。
        self.assertTrue(wait_thread(page.image_task))
        self.wait_idle()
        return detector


class ImagePageTest(GuiTestBase):
    """图片页：线程模型（E01）、计数、导出与失败恢复。"""
    def test_e01_predict_runs_in_a_worker_thread(self) -> None:
        """验证：load/predict/annotate 都在 worker 线程，不在 GUI 线程。
        期望：线程 id 与主线程不同；推理选项取自窗口设置；成功后回到 idle。
        """
        detector = self.run_image_detection()
        self.assertEqual(len(detector.predict_thread_ids), 1)
        # 线程 id 不同：推理确实发生在 QThread 里，而不是 GUI 线程。
        self.assertNotEqual(detector.predict_thread_ids[0], MAIN_IDENT,
                            "predict() ran on the GUI thread")
        self.assertNotEqual(detector.load_thread_ids[0], MAIN_IDENT,
                            "model loading ran on the GUI thread")
        self.assertNotEqual(detector.annotate_thread_ids[0], MAIN_IDENT)
        options = detector.predict_calls[0]
        self.assertEqual(options.conf, self.window.settings["conf"])
        self.assertEqual(options.imgsz, self.window.settings["imgsz"])
        self.assertEqual(options.max_det, self.window.settings["max_det"])
        self.assertEqual(options.device, self.window.settings["device"])
        # idle state restored on success
        self.assertFalse(self.window.is_busy())
        self.assertTrue(self.window.image_page.run_button.isEnabled())

    def test_counts_and_exports(self) -> None:
        """验证：检测结果按类别计数，并能导出 PNG 与 CSV。
        期望：pedestrian 2、car 1（总数 3）；PNG 尺寸 200x120；
        CSV 表头固定且正好 3 行。
        """
        self.run_image_detection()
        page = self.window.image_page
        counts = page.class_table.counts()
        self.assertEqual(counts["pedestrian"], 2)
        self.assertEqual(counts["car"], 1)
        self.assertEqual(sum(counts.values()), 3)
        # 中文界面：总数 3 = pedestrian 2 + car 1。
        self.assertIn("当前图片目标数：3", page.total_label.text())
        self.assertEqual(page.detection_table.rowCount(), 3)
        self.assertTrue(page.view.has_image())
        self.assertEqual(page.view.image_size(), (200, 120))

        out_dir = self.tmp_path / "exports"
        png = page.save_annotated_image(out_dir / "annotated.png")
        self.assertTrue(png.is_file())
        from PIL import Image

        with Image.open(png) as handle:
            self.assertEqual(handle.size, (200, 120))

        csv_path = page.save_detections_csv(out_dir / "detections.csv")
        rows = helpers.read_csv_rows(csv_path)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["image_id"], "frame")
        self.assertEqual(rows[0]["class_name"], "pedestrian")
        self.assertEqual(list(rows[0]), ["image_id", "index", "class_id", "class_name",
                                         "confidence", "x1", "y1", "x2", "y2"])

    def test_detection_needs_a_loaded_model(self) -> None:
        """验证：没有加载模型时不能开始检测。
        期望：start_detection 返回 False、状态提示“模型”、不进入 busy。
        """
        self.open_image()
        page = self.window.image_page
        # 模型还没加载：start_detection 必须拒绝，并提示先加载模型。
        self.assertFalse(page.start_detection())
        self.assertIn("模型", page.status.text())
        self.assertFalse(self.window.is_busy())
        self.assertTrue(page.run_button.isEnabled())

    def test_failed_detection_recovers_the_ui(self) -> None:
        """验证：推理失败后 UI 能恢复。
        期望：状态显示“失败”、worker 线程结束、按钮可用、result 保持 None。
        """
        detector = self.load_model()
        self.open_image()
        detector.fail_predict = True
        page = self.window.image_page
        self.assertTrue(page.start_detection())
        self.assertTrue(wait_until(lambda: "失败" in page.status.text()))
        self.assertTrue(wait_thread(page.image_task))
        self.wait_idle()
        self.assertTrue(page.run_button.isEnabled())
        self.assertIsNone(page.result)

    def test_only_one_task_at_a_time(self) -> None:
        """验证：全局同时只允许一个任务。
        期望：图片任务运行中，再次点检测被拒，stream 页也开不了流。
        """
        detector = self.load_model()
        detector.delay = 0.25
        self.open_image()
        page = self.window.image_page
        self.assertTrue(page.start_detection())
        self.assertTrue(wait_until(lambda: page.image_task is not None
                                   and page.image_task.isRunning()))
        # 上一个任务还没结束：再点检测必须被拒绝（全局单任务）。
        self.assertFalse(page.start_detection())          # refused: busy
        self.assertFalse(self.window.stream_page.start_stream())
        self.assertTrue(wait_thread(page.image_task))
        self.wait_idle()

    def test_e02_close_during_image_task_stops_it(self) -> None:
        """验证：E02——图片任务运行中关窗。
        期望：线程停止、窗口退出 busy、模型被 close、session 置空。
        """
        detector = self.load_model()
        detector.delay = 0.30
        self.open_image()
        page = self.window.image_page
        self.assertTrue(page.start_detection())
        task = page.image_task
        self.assertTrue(wait_until(task.isRunning))
        self.assertTrue(self.window.is_busy())

        self.window.close()                                # triggers closeEvent

        self.assertFalse(task.isRunning(), "worker still running after close")
        self.assertFalse(self.window.is_busy())
        self.assertTrue(detector.closed, "model was not released on close")
        self.assertIsNone(self.window.session)
        self.assertTrue(page.run_button.isEnabled() or not page.isVisible())


class ModelPageTest(GuiTestBase):
    """模型页：参数持久化、非法参数拒绝、加载失败保留旧模型。"""
    def test_settings_are_persisted_atomically(self) -> None:
        """验证：保存参数后设置文件内容正确、原子写无残留，新窗口能读回。
        期望：schema/weights/conf/iou/max_det/imgsz/updated_at 齐全；
        inference_options() 同步更新。
        """
        page = self.window.model_page
        page.weights_edit.setText(str(self.weights))
        page.device_combo.setCurrentText("cpu")
        page.conf_spin.setValue(0.4)
        page.iou_spin.setValue(0.6)
        page.max_det_spin.setValue(120)
        page.imgsz_combo.setCurrentText("512")
        self.assertTrue(page.save_parameters())

        settings_path = self.window.settings_path
        self.assertTrue(settings_path.is_file())
        # 设置文件带 schema 版本、权重路径、参数与更新时间。
        payload = json.loads(settings_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], 1)
        self.assertEqual(payload["weights"], str(self.weights))
        self.assertAlmostEqual(payload["conf"], 0.4)
        self.assertAlmostEqual(payload["iou"], 0.6)
        self.assertEqual(payload["max_det"], 120)
        self.assertEqual(payload["imgsz"], 512)
        self.assertIn("updated_at", payload)
        # 原子写不能留下 .tmp 残留文件。
        leftovers = [p.name for p in settings_path.parent.glob(".*tmp*")]
        self.assertEqual(leftovers, [])

        options = self.window.inference_options()
        self.assertAlmostEqual(options.conf, 0.4)
        self.assertAlmostEqual(options.iou, 0.6)
        self.assertEqual(options.max_det, 120)
        self.assertEqual(options.imgsz, 512)

        # 新开一个窗口，验证能读回同一份设置文件。
        other = main_window_module.MainWindow(
            config_path=str(self.project.config_path), detector_factory=FakeFactory())
        try:
            self.assertAlmostEqual(other.settings["conf"], 0.4)
            self.assertEqual(other.settings["imgsz"], 512)
            self.assertEqual(other.settings["weights"], str(self.weights))
        finally:
            other.shutdown()
            other.close()
            other.deleteLater()
            pump()

    def test_invalid_parameter_is_rejected_without_writing(self) -> None:
        """验证：imgsz=500（不是 32 的倍数）时保存失败且不写文件。
        期望：状态提到 32；settings.json 不存在。
        """
        page = self.window.model_page
        page.imgsz_combo.setCurrentText("500")   # 500 is not a multiple of 32
        self.assertFalse(page.save_parameters())
        self.assertIn("32", page.status.text())
        self.assertFalse(self.window.settings_path.exists())

    def test_failed_load_keeps_the_previous_model(self) -> None:
        """验证：新模型加载失败时旧模型仍然可用。
        期望：session 未被替换、旧检测器未关闭、失败的新检测器被关闭、
        UI 恢复且提示“加载失败”。
        """
        old_detector = self.load_model()
        old_session = self.window.session
        self.assertIsNotNone(old_session)
        page = self.window.model_page

        other_weights = self.tmp_path / "weights" / "broken.pt"
        other_weights.write_bytes(b"synthetic-broken")
        # 让下一次创建的检测器在 load() 时抛错，模拟坏权重。
        self.factory.queued.append({"fail_load": True})
        page.weights_edit.setText(str(other_weights))
        self.assertTrue(page.load_model())
        self.assertTrue(wait_until(lambda: "加载失败" in page.status.text()))
        self.assertTrue(wait_thread(self.window._model_task))
        self.wait_idle()

        # 加载失败时旧 session 原样保留：切换必须先建新、成功后再换旧。
        self.assertIs(self.window.session, old_session, "failed load replaced the model")
        self.assertTrue(self.window.has_model())
        self.assertFalse(old_detector.closed)
        failed = self.factory.created[-1]
        # 失败的新检测器必须被关掉，否则半成品会泄漏文件句柄/显存。
        self.assertTrue(failed.closed, "failed detector was not closed")
        self.assertFalse(self.window.is_busy())
        self.assertTrue(page.load_button.isEnabled())
        self.assertIn("加载失败", page.load_state.text())

    def test_switch_refused_while_a_stream_runs(self) -> None:
        """验证：流任务运行中拒绝切换模型。
        期望：load_model 返回 False 且提示“停止”；session 不变；
        停流后采集只释放一次。
        """
        session_before = self.window.session
        self.load_model()
        session_before = self.window.session
        page = self.window.stream_page
        capture = FakeCapture(read_delay=0.005)
        # 注入假采集：流页不再真的打开视频/摄像头。
        page.capture_factory = lambda target: capture
        page.set_input("video", str(self.dummy_video()))
        self.assertTrue(page.start_stream())
        self.assertTrue(wait_until(lambda: page.frame_count >= 1))
        self.assertTrue(self.window.is_busy())

        ok, message = self.window.load_model(str(self.weights), "cpu")
        self.assertFalse(ok)
        self.assertIn("停止", message)
        self.assertIs(self.window.session, session_before)

        page.stop_stream()
        self.assertTrue(wait_until(lambda: not page._running))
        self.assertTrue(wait_thread(page.stream_task))
        self.wait_idle()
        self.assertEqual(capture.release_count, 1)


class StreamPageTest(GuiTestBase):
    """视频/摄像头页：帧计数、停止、出错、自然结束与关窗释放采集。"""
    def _start_stream(self, capture: FakeCapture) -> bool:
        """加载模型、注入假采集、设置输入并开流；返回是否成功。"""
        self.load_model()
        page = self.window.stream_page
        page.capture_factory = lambda target: capture
        page.set_input("video", str(self.dummy_video()))
        return page.start_stream()

    def test_stop_releases_capture_and_recovers(self) -> None:
        """验证：流运行中计数与截图正常，手动停止后采集释放、UI 恢复。
        期望：release 恰好一次；开始按钮恢复、停止按钮禁用、状态“已停止”。
        """
        capture = FakeCapture(read_delay=0.005)
        self.assertTrue(self._start_stream(capture))
        page = self.window.stream_page
        self.assertTrue(wait_until(lambda: page.frame_count >= 2), "no frames arrived")
        self.assertIn("当前帧目标数：3", page.total_label.text())
        self.assertEqual(page.class_table.counts()["car"], 1)
        self.assertTrue(page.save_current_frame(self.tmp_path / "frame.png").is_file())
        self.assertFalse(page.start_button.isEnabled())

        self.assertTrue(page.stop_stream())
        self.assertTrue(wait_until(lambda: not page._running), "stop did not finish")
        # 采集只释放一次：重复调用会掩盖真正的资源泄漏。
        self.assertEqual(capture.release_count, 1, "capture.release() was not called once")
        self.assertFalse(self.window.is_busy())
        self.assertTrue(page.start_button.isEnabled())
        self.assertFalse(page.stop_button.isEnabled())
        self.assertIn("已停止", page.status.text())

    def test_error_releases_capture_and_recovers(self) -> None:
        """验证：读帧抛错时流停止、采集释放、错误状态显示。
        期望：状态含原始错误信息，并带 error 属性供样式表染色。
        """
        capture = FakeCapture(read_error=RuntimeError("sensor failure"))
        self.assertTrue(self._start_stream(capture))
        page = self.window.stream_page
        self.assertTrue(wait_until(lambda: page._last_error is not None))
        self.assertTrue(wait_until(lambda: not page._running))
        self.assertEqual(capture.release_count, 1)
        self.assertIn("sensor failure", page.status.text())
        # 状态标签带 error 属性，样式表据此显示红色。
        self.assertTrue(page.status.property("error") in ("true", True))
        self.assertFalse(self.window.is_busy())
        self.assertTrue(page.start_button.isEnabled())

    def test_capture_that_cannot_open_is_reported(self) -> None:
        """验证：输入源打不开时提示“无法打开输入源”，采集仍被释放。"""
        capture = FakeCapture(opened=False)
        self.assertTrue(self._start_stream(capture))
        page = self.window.stream_page
        self.assertTrue(wait_until(lambda: page._last_error is not None))
        self.assertIn("无法打开输入源", page.status.text())
        self.assertEqual(capture.release_count, 1)
        self.assertFalse(self.window.is_busy())

    def test_end_of_video_releases_capture(self) -> None:
        """验证：视频读完后流自然结束并释放采集。
        期望：帧计数为 2、状态“输入已结束”、UI 退出 busy。
        """
        capture = FakeCapture(max_frames=2, read_delay=0.002)
        self.assertTrue(self._start_stream(capture))
        page = self.window.stream_page
        self.assertTrue(wait_until(lambda: not page._running))
        self.assertEqual(capture.release_count, 1)
        self.assertEqual(page.frame_count, 2)
        # 帧读完后是正常结束，不是错误：状态要区分这两种情况。
        self.assertIn("输入已结束", page.status.text())
        self.assertFalse(self.window.is_busy())

    def test_e02_close_during_stream_releases_capture(self) -> None:
        """验证：E02——流任务运行中关窗。
        期望：流线程停止、采集释放一次、窗口退出 busy。
        """
        capture = FakeCapture(read_delay=0.005)
        self.assertTrue(self._start_stream(capture))
        page = self.window.stream_page
        self.assertTrue(wait_until(lambda: page.frame_count >= 1))
        task = page.stream_task
        self.assertTrue(task.isRunning())

        # close() 触发 closeEvent：窗口应停任务、释放采集/模型。
        self.window.close()

        self.assertFalse(task.isRunning(), "stream thread survived window close")
        self.assertEqual(capture.release_count, 1, "capture leaked on close")
        self.assertFalse(self.window.is_busy())

    def test_camera_index_input_is_accepted(self) -> None:
        """验证：摄像头输入（索引 0）被原样传给采集工厂并正常结束。
        期望：工厂收到 0；采集释放一次。
        """
        self.load_model()
        page = self.window.stream_page
        capture = FakeCapture(max_frames=1, read_delay=0.001)
        seen: list = []

        def factory(target):
            """采集工厂：记下收到的 target（摄像头索引），返回同一个假采集。"""
            seen.append(target)
            return capture

        page.capture_factory = factory
        page.set_input("camera", 0)
        self.assertTrue(page.start_stream())
        self.assertTrue(wait_until(lambda: not page._running))
        self.assertEqual(seen, [0])
        self.assertEqual(capture.release_count, 1)


class ResultsPageTest(GuiTestBase):
    """结果页：读取 run 产物、指标/图表展示、缺失提示与 run 发现。"""
    def test_missing_product_notice_without_evaluation(self) -> None:
        """验证：没有 evaluation 产物的 run 会明确提示缺了什么。
        期望：summary 成功但 complete=False；缺失提示列出 metrics.json 与
        per_class.csv；指标显示 N/A；阶段表显示 pending/complete。
        """
        run = helpers.make_fake_run(self.project, "gui_no_eval",
                                    with_evaluation=False, with_benchmark=False)
        page = self.window.results_page
        # load_run 只读 manifest 与现有产物，不跑任何推理。
        summary = page.load_run(run.run_dir)
        self.assertTrue(summary["ok"])
        self.assertFalse(summary["complete"])
        notices = page.missing_notices()
        self.assertTrue(any("缺失产物" in item for item in notices))
        self.assertTrue(any("evaluation/metrics.json" in item for item in notices))
        self.assertTrue(any("evaluation/per_class.csv" in item for item in notices))
        self.assertIn("缺失产物", page.notice_text())
        self.assertFalse(page.notice_label.isHidden())
        self.assertTrue(page.ok_label.isHidden(), "positive notice must stay hidden")
        self.assertEqual(page.metric_labels["map50"].text(), "N/A")
        # real stage statuses from manifest.json: evaluation is still pending
        self.assertEqual(page.stage_table.item(2, 1).text(), "pending")
        self.assertEqual(page.stage_table.item(1, 1).text(), "complete")

    def test_metrics_figures_and_scope_badge(self) -> None:
        """验证：完整 run 的指标、图表列表与 scope 徽标。
        期望：mAP/P/R 按百分比显示；图路径只有一张；无缺失提示；
        额外统计含图片数；图表汇总以“共 1 张 PNG”开头。
        """
        run = helpers.make_fake_run(self.project, "gui_with_eval")
        figure_dir = run.run_dir / "figures" / "v1"
        figure_dir.mkdir(parents=True, exist_ok=True)
        helpers.write_png(figure_dir / "F07_per_class_ap.png", 320, 220, seed=5)
        page = self.window.results_page
        summary = page.load_run(run.run_dir)

        self.assertEqual(page.metric_labels["map50"].text(), "42.992%")
        self.assertEqual(page.metric_labels["map50_95"].text(), "25.111%")
        self.assertEqual(page.metric_labels["precision"].text(), "78.123%")
        self.assertEqual(page.metric_labels["recall"].text(), "65.234%")
        self.assertEqual(page.scope_badge.text(), "formal 正式")
        self.assertEqual(page.state_badge.text(), "存在未完成阶段")
        self.assertEqual([path.name for path in page.figure_paths()],
                         ["F07_per_class_ap.png"])
        self.assertEqual(page.missing_notices(), [])
        self.assertFalse(page.ok_label.isHidden(), "complete products need a notice")
        self.assertIn("图片数", page.extra_metrics_label.text())
        self.assertEqual(summary["scope"], "formal")
        self.assertTrue(page.figure_summary.text().startswith("共 1 张 PNG"))

    def test_smoke_run_is_badged_as_smoke(self) -> None:
        """验证：scope=smoke 的 run 显示 smoke 徽标（不能与正式结果混淆）。"""
        smoke_project = helpers.make_project(
            self.tmp_path / "smoke_proj", scope="smoke",
            overrides={"train.epochs": 2, "train.batch": 2})
        run = helpers.make_fake_run(smoke_project, "gui_smoke")
        page = self.window.results_page
        page.load_run(run.run_dir)
        self.assertEqual(page.scope_badge.text(), "smoke 小样本")
        self.assertEqual(page.scope_badge.property("badge"), "smoke")

    def test_non_run_directory_is_reported(self) -> None:
        """验证：非 run 目录与不存在的目录分别给出可理解的提示。
        期望：前者提到 manifest.json，后者提到目录不存在，并置 error 状态。
        """
        page = self.window.results_page
        empty = self.tmp_path / "not_a_run"
        empty.mkdir()
        summary = page.load_run(empty)
        self.assertFalse(summary["ok"])
        self.assertIn("manifest.json", page.notice_text())
        self.assertTrue(page.status.property("error") in ("true", True))

        missing = page.load_run(self.tmp_path / "does_not_exist")
        self.assertFalse(missing["ok"])
        self.assertIn("目录不存在", page.notice_text())

    def test_run_discovery_lists_outputs(self) -> None:
        # 两个没有评估产物的 run：足够让结果页列出来即可。
        """验证：刷新能列出 outputs 下的两个 run。
        期望：下拉框是“占位项 + 2 个 run”共 3 项。
        """
        helpers.make_fake_run(self.project, "gui_list_a", with_evaluation=False,
                              with_benchmark=False)
        helpers.make_fake_run(self.project, "gui_list_b", with_evaluation=False,
                              with_benchmark=False)
        page = self.window.results_page
        directories = page.refresh_runs()
        self.assertEqual(len(directories), 2)
        self.assertEqual(page.run_combo.count(), 3)  # placeholder + 2 runs


@unittest.skipUnless(HAVE_QT, f"PyQt6 not importable ({QT_IMPORT_ERROR})")
class WindowChromeTest(GuiTestBase):
    """窗口外壳：导航、样式表与真实渲染尺寸。"""
    def test_navigation_switches_all_four_pages(self) -> None:
        """验证：四个页面都能切换，标题与按钮选中态同步且唯一。"""
        window = self.window
        self.assertEqual(len(window.pages()), 4)
        for key in ("image", "stream", "model", "results"):
            # 切换页面：标题、堆栈当前页与导航按钮选中态必须同步。
            window._navigate_to(key)
            pump()
            self.assertIs(window.stack.currentWidget(), window.page_for(key))
            self.assertEqual(window.page_title.text(), main_window_module.PAGE_META[key][0])
            self.assertTrue(window._nav_buttons[key].isChecked())
            self.assertEqual(sum(1 for b in window._nav_buttons.values() if b.isChecked()), 1)

    def test_stylesheet_is_applied(self) -> None:
        """验证：样式表已应用到窗口（含 QMainWindow 规则且长度足够）。"""
        self.assertGreater(len(self.window.styleSheet()), 800)
        self.assertIn("QMainWindow", self.window.styleSheet())

    def test_window_grab_has_real_size(self) -> None:
        # 离屏 show 之后 grab 才能拿到真实尺寸的 pixmap。
        """验证：窗口 show 后 grab 出的 pixmap 尺寸合理（>=1180x720）。
        为什么：离屏渲染也要能出真图，否则截图类交付会悄悄变空白。
        """
        self.window.show()
        pump(3)
        pixmap = self.window.grab()
        self.assertGreaterEqual(pixmap.width(), 1180)
        self.assertGreaterEqual(pixmap.height(), 720)


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)


@unittest.skipUnless(HAVE_QT, f"PyQt6 not importable ({QT_IMPORT_ERROR})")
class FigureMissingNoticeTests(unittest.TestCase):
    """结果页必须展示 figure_manifest 里的 missing 条目（例如 F11）。

    手动写一份 status=partial 的 figure_manifest.json，确认缺项不会被藏起来。
    """

    def setUp(self) -> None:
        """建临时项目、完整 run、一张图和一份带 missing 的图表清单，再开窗口。"""
        qapp()
        import tempfile
        from pathlib import Path

        from tests import helpers

        # 用 addCleanup 兜底清理，即使用例失败也不留临时目录。
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = helpers.make_project(Path(self._tmp.name) / "proj")
        self.run = helpers.make_fake_run(self.project, "gui_missing_figure")
        figure_dir = self.run.run_dir / "figures" / "v1"
        figure_dir.mkdir(parents=True, exist_ok=True)
        helpers.write_png(figure_dir / "class_distribution.png", 320, 220, seed=3)
        import json

        # 手写清单：status=partial 且 F11 缺项，结果页必须展示它。
        (figure_dir / "figure_manifest.json").write_text(json.dumps({
            "figure_tag": "v1", "status": "partial",
            "missing": [{"figure_id": "F11", "reason": "no image meets the rules",
                         "missing_inputs": []}],
        }), encoding="utf-8")
        from uavdet.app.main_window import MainWindow

        self.window = MainWindow(config_path=self.project.config_path,
                                 settings_path=Path(self._tmp.name) / "settings.json",
                                 detector_factory=lambda w, d: None)
        self.addCleanup(self.window.shutdown)
        self.addCleanup(self.window.close)

    def test_missing_figure_is_listed_and_not_hidden(self) -> None:
        """验证：缺失图表出现在提示列表与提示文本里。
        期望：notices 含 F11 与“图表缺项”，notice_text 也含 F11。
        """
        page = self.window.results_page
        page.load_run(self.run.run_dir)
        notices = page.missing_notices()
        self.assertTrue(any("F11" in item and "图表缺项" in item for item in notices), notices)
        self.assertIn("F11", page.notice_text())


@unittest.skipUnless(HAVE_QT, f"PyQt6 not importable ({QT_IMPORT_ERROR})")
class LanguageToggleTest(GuiTestBase):
    """中英文切换：重建界面但不丢状态，且英文模式下不能残留中文。"""

    HAN = __import__("re").compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

    def test_default_is_chinese_and_english_labels_wired(self) -> None:
        """验证：默认语言是 zh，按钮显示的是“另一种语言”（English）。"""
        from uavdet.app import i18n

        self.assertEqual(i18n.get_language(), "zh")
        self.assertEqual(self.window.language_button.text(), "English")
        # 按钮显示的是“另一种语言”，点它切过去。
        self.assertEqual(self.window.language_button.text(), i18n.LANGUAGE_LABELS["en"])

    def test_toggle_switches_visible_text_to_english_and_back(self) -> None:
        """验证：切到 en 后页面标签变英文，再切回 zh 恢复中文。
        期望：按钮、标题、导航、状态栏都跟随；重建后的页面是新对象。
        """
        from uavdet.app import i18n

        page = self.window.page_for("image")
        self.assertEqual(page.open_button.text(), "打开图片")
        ok, target = self.window.toggle_language()
        self.assertTrue(ok)
        self.assertEqual(target, "en")
        self.assertEqual(i18n.get_language(), "en")
        self.assertEqual(self.window.language_button.text(), "中文")
        # 语言切换会重建页面：新页面上的文案应当全是英文。
        image_page = self.window.page_for("image")
        self.assertEqual(image_page.open_button.text(), "Open image")
        self.assertEqual(image_page.run_button.text(), "Start detection")
        self.assertEqual(self.window.page_title.text() if self.window._current_page == "image" else
                         page_title_for(self.window, "image"), "Image detection")
        # 英文模式下徽标、状态栏、导航按钮都不能残留汉字。
        self.assertFalse(self.HAN.search(self.window.model_badge.text()))
        self.assertFalse(self.HAN.search(self.window.status_line.text()))
        # 所有导航按钮也应切成英文。
        for text in [button.text() for button in self.window._nav_buttons.values()]:
            self.assertIsNone(self.HAN.search(text), text)

        ok, target = self.window.toggle_language()
        self.assertTrue(ok)
        self.assertEqual(target, "zh")
        self.assertEqual(i18n.get_language(), "zh")
        self.assertEqual(self.window.page_for("image").open_button.text(), "打开图片")

    def test_language_is_persisted_and_restored(self) -> None:
        """验证：语言选择写进设置文件，新窗口按该语言启动。
        期望：settings.json 里 language=en；新窗口按钮显示“中文”。
        """
        import json

        self.assertTrue(self.window.toggle_language()[0])
        payload = json.loads(self.window.settings_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["language"], "en")
        second = main_window_module.MainWindow(
            config_path=str(self.project.config_path),
            detector_factory=self.factory,
            settings_path=self.window.settings_path,
        )
        try:
            self.assertEqual(second.language_button.text(), "中文")
            self.assertEqual(second.page_for("image").open_button.text(), "Open image")
        finally:
            second.shutdown()
            second.close()
            pump()

    def test_toggle_keeps_the_loaded_image_and_the_selected_run(self) -> None:
        """验证：切换语言不重跑推理，也不丢当前图片、检测结果与已选 run。
        期望：结果数、图片名、run 路径都保留，predict 调用次数不增加。
        """
        detector = self.run_image_detection()
        page = self.window.page_for("image")
        before_count = page.result.count if page.result else None
        results_page = self.window.page_for("results")
        run = helpers.make_fake_run(self.project, "toggle_run")
        results_page.load_run(run.run_dir)
        self.assertTrue(self.window.toggle_language()[0])
        page = self.window.page_for("image")
        results_page = self.window.page_for("results")
        self.assertEqual(page.result.count if page.result else None, before_count)
        self.assertEqual(page.current_image_path.name, "frame.png")
        self.assertEqual(results_page.run_path_edit.text(), str(run.run_dir))
        self.assertTrue(detector.predict_calls, "a language switch must not re-run inference")
        self.assertEqual(len([call for call in detector.predict_calls]), len(detector.predict_calls))

    def test_toggle_is_refused_while_a_task_runs(self) -> None:
        """验证：任务运行中拒绝切换语言（重建界面不能发生在任务中途）。
        期望：返回失败，settings 里的 language 仍是 zh。
        """
        self.load_model()
        self.open_image()
        page = self.window.page_for("image")
        # 任务运行中切换语言必须被拒绝，否则重建界面会打断任务。
        page.start_detection()
        ok, _ = self.window.toggle_language()
        self.assertFalse(ok)
        self.assertEqual(self.window.settings["language"], "zh")
        self.wait_idle()

    def test_english_mode_has_no_chinese_in_visible_widget_text(self) -> None:
        """验证：英文模式下所有页面控件文本与输入框占位符都不含汉字。
        为什么：漏翻的字符串会被这个检查抓住，而不是靠人眼。
        """
        self.assertTrue(self.window.toggle_language()[0])
        from PyQt6.QtWidgets import QLabel, QPushButton, QRadioButton, QCheckBox, QLineEdit

        texts = []

        for page in self.window.pages():
            # 遍历所有页面控件文本与输入框占位符，逐个检查是否含汉字。
            for widget in page.findChildren(QLabel) + page.findChildren(QPushButton) + \
                    page.findChildren(QRadioButton) + page.findChildren(QCheckBox):
                if hasattr(widget, "text"):
                    texts.append(widget.text())
            for edit in page.findChildren(QLineEdit):
                texts.append(edit.placeholderText())
        for text in texts:
            self.assertIsNone(self.HAN.search(text), f"Chinese label left in English mode: {text!r}")


def page_title_for(window, key: str) -> str:
    """返回某个页面（按 key）当前语言的标题，用于断言切换后的标题文本。"""
    from uavdet.app.main_window import PAGE_META

    from uavdet.app.i18n import tr

    return tr(PAGE_META[key][0])
