"""桌面端的后台工作线程。

职责
----
把“耗时长、又不能占用 GUI 线程”的活儿搬到 ``QThread`` 里：

* :class:`DetectorSession` —— 唯一持有 detector（YOLO）对象的会话，负责加载、
  推理、标注与释放；模型只在它内部被调用，天然避免两个线程同时用一个模型对象；
* :class:`ModelLoadTask` / :class:`ImageTask` / :class:`StreamTask` —— 三个
  ``QThread`` 子类，分别负责“加载权重”“单图推理”“视频 / 摄像头逐帧推理”，
  结果全部通过 Qt 信号回到 GUI 线程；
* :func:`warm_up_runtime` —— 在主线程预热 torch / ultralytics（原因见下文）。

与主窗口 / 页面的关系
--------------------
主窗口（:class:`uavdet.app.main_window.MainWindow`）持有唯一的
``DetectorSession``，并用 ``acquire_task`` 保证同一时刻只有一个任务在跑；页面
（图片页、视频页）只负责创建对应任务、连接信号、并在结束时恢复按钮状态。本模块
只做事并通过信号上报结果，绝不直接操作任何控件。

线程模型（``docs/INTERFACE_CONTRACT.md`` §3.7、planning 00 §3 模块F）
-----------------------------------------------------------------
* 一个任务同时只能有一个（由主窗口把关），所以模型不会被并发调用；
* 会话的 ``predict`` / ``annotate`` 只在 worker 线程里执行，会话会主动拒绝主线程
  调用，把“绝不在 GUI 线程推理”从约定变成强制不变量；
* :class:`StreamTask` 用 :class:`threading.Event` 停止——即使 worker 正卡在阻塞的
  ``capture.read()`` 里也能生效（此时排队的 Qt 信号根本不会被处理）；
* 采集对象在 ``finally`` 里释放：正常结束、出错、用户停止三条路径都不会漏。

PyQt6 在 :func:`_build` 内部才导入，因此导入本模块（乃至整个 app 包）不需要 Qt。
"""

from __future__ import annotations

import threading
from typing import Any, Callable

# 领域类型与 i18n 都是纯 Python，导入它们不会拉起 Qt。
from ..types import InferenceOptions, PredictionResult, UAVDetError
from .widgets import LazyExports
from .i18n import tr

# 公开名字；三个 QThread 子类由模块级 __getattr__ 按需构建。
__all__ = [
    "DetectorSession",
    "default_detector_factory",
    "default_capture_factory",
    "describe_error",
    "ModelLoadTask",
    "ImageTask",
    "StreamTask",
]


# ---------------------------------------------------------------------------
# 默认工厂（重量级导入都留在函数内部）
# ---------------------------------------------------------------------------
def default_detector_factory(weights: str, device: str) -> Any:
    """构造真实的 :class:`uavdet.inference.Detector`（重导入延迟到函数内）。

    参数:
        weights: 权重文件路径。
        device: 设备字符串，如 ``cpu`` / ``0`` / ``cuda:0``。

    返回:
        detector 对象；此时还没真正加载权重，需要再调用它的 ``load()``。

    说明:
        工厂可以被替换：主窗口和测试通过 ``factory=`` 注入假检测器，避免真的去
        加载模型文件。
    """
    from ..inference import Detector

    return Detector(weights, device)


def warm_up_runtime() -> list[str]:
    """在**调用方线程**（即主线程）上预先导入 torch 与 ultralytics。

    为什么必须这么做：macOS + PyQt6 下，第一次 ``import torch`` 如果发生在
    ``QThread`` 里，BLAS / OpenMP 初始化可能让进程直接 abort（SIGBUS）。所以 GUI
    在任何 worker 启动之前，先在主线程把推理栈导入一次；这几秒的代价换来 worker
    线程不会崩。主窗口在 ``load_model`` 里、建线程之前调用它。

    返回:
        给状态栏显示的警告列表；一切正常时为空列表。本函数**从不抛异常**。

    副作用:
        把 torch / ultralytics 装进 ``sys.modules``（记录在主线程名下），耗时数秒。
    """
    warnings: list[str] = []
    try:
        import torch  # noqa: F401  (intentional main-thread import)
    except Exception as exc:  # pragma: no cover - depends on the install
        warnings.append(tr('torch 不可用：{0}').format(describe_error(exc)))
        return warnings  # torch 都导不进来，就没必要再试 ultralytics
    try:
        import ultralytics  # noqa: F401  (intentional main-thread import)
    except Exception as exc:  # pragma: no cover - depends on the install
        # 只是少一条警告就继续：界面仍可启动，加载模型时再报错。
        warnings.append(tr('ultralytics 不可用：{0}').format(describe_error(exc)))
    _ = (torch, ultralytics)  # 显式引用一下，避免 linter 把导入判为未使用
    return warnings


def default_capture_factory(target: str | int) -> Any:
    """打开视频输入：``cv2.VideoCapture(target)``。

    参数:
        target: 视频文件路径（``str``）或摄像头序号（``int``）。

    返回:
        ``cv2.VideoCapture`` 对象；打不开时它的 ``isOpened()`` 为 False，由
        :class:`StreamTask` 负责判定并上报错误。

    副作用:
        打开文件 / 摄像头句柄，必须由 :class:`StreamTask` 在 ``finally`` 里释放。
    """
    import cv2

    return cv2.VideoCapture(target)


def describe_error(exc: BaseException) -> str:
    """生成给用户看的短错误文本，同时保留异常类型名。

    参数:
        exc: 任意异常对象。

    返回:
        ``"类型名: 消息"``；消息为空时只返回类型名（例如 ``TimeoutError``）。
    """
    message = str(exc).strip()
    kind = type(exc).__name__
    return f"{kind}: {message}" if message else kind


def _close_quietly(target: Any) -> str | None:
    """调用 ``target.close()``，失败只回报、不抛出。

    参数:
        target: 任何可能带 ``close()`` 的对象（检测器、旧会话…）。

    返回:
        ``None`` 表示关闭正常或对象本来就没有 ``close``；否则是错误描述文本。

    说明:
        关闭发生在 finally 或被替换旧模型的路径上，绝不能让这里的异常盖掉真正的
        结果（也会让“换模型失败仍保留旧模型”失效）。
    """
    closer = getattr(target, "close", None)
    if not callable(closer):
        return None  # 没有 close()：无事可做，也算成功
    try:
        closer()
    except Exception as exc:  # noqa: BLE001 - closing must never mask a result
        return describe_error(exc)
    return None


# ---------------------------------------------------------------------------
# 模型的唯一所有者
# ---------------------------------------------------------------------------
class DetectorSession:
    """只持有一个 detector，并代理对它的全部调用。

    生命周期：

    1. ``load()`` 先建**新** detector，加载成功后才替换当前持有的那个——切换失败
       时旧模型仍然可用（验收规则 C04）；
    2. ``predict()`` / ``annotate()`` 在 worker 线程里执行；若在主线程调用会直接抛
       ``RuntimeError``，让“不在 GUI 线程推理”成为强制不变量；
    3. ``close()`` 释放 detector（被替换掉的旧会话、窗口关闭时都会走到）。

    线程安全说明:
        会话内部不加锁，安全性来自“同一时刻只有一个任务，且只在 worker 线程调用”
        这条由主窗口与内部守卫共同保证的规则。

    参数:
        weights: 权重文件路径，空字符串表示还没配置。
        device: 设备字符串，默认 ``cpu``。
        factory: 可选的检测器工厂 ``(weights, device) -> detector``，测试注入用。
    """

    def __init__(self, weights: str = "", device: str = "cpu", *,
                 factory: Callable[[str, str], Any] | None = None):
        """保存权重、设备与检测器工厂；此时不加载模型。"""
        self.weights = str(weights or "")
        self.device = str(device or "cpu")  # 空值回落到 cpu，避免下传 None
        self._factory = factory or default_detector_factory
        self._detector: Any = None  # 真正持有模型的对象；None 表示未加载
        self.loaded = False
        self.info: dict[str, Any] = {}  # load() 返回的摘要（例如 num_classes）
        self.warnings: list[str] = []  # 需要显示给用户的非致命问题
        self.thread_id: int | None = None  # 最近一次 predict 所在线程的 ident
        self.load_thread_id: int | None = None  # 最近一次 load 所在线程的 ident

    # -- 生命周期 ----------------------------------------------------------
    def load(self) -> dict[str, Any]:
        """创建并加载一个新的 detector，成功后才替换掉旧的。

        返回:
            detector 的 ``load()`` 返回的信息字典（没有摘要时是空字典）。

        异常:
            UAVDetError: 未配置权重、工厂建对象失败、加载权重失败。

        副作用:
            成功时更新 ``_detector`` / ``loaded`` / ``info`` / 线程 ID，并关闭被
            替换掉的旧模型释放显存；失败时不会动当前仍在用的模型。
        """
        if not self.weights:
            raise UAVDetError(tr('未指定权重文件，无法加载模型'))
        try:
            detector = self._factory(self.weights, self.device)
        except Exception as exc:
            raise UAVDetError(tr('无法创建检测器 {0}: {1}').format(self.weights, describe_error(exc))) from exc
        if detector is None:
            raise UAVDetError(tr('检测器工厂返回了 None'))

        try:
            # 可选协议：detector 自己决定是否需要一次显式的 load()。
            loader = getattr(detector, "load", None)
            info = dict(loader() or {}) if callable(loader) else {}
        except Exception as exc:
            _close_quietly(detector)  # 半成品立刻关掉，别泄漏文件句柄 / 显存
            raise UAVDetError(tr('加载权重失败 {0}: {1}').format(self.weights, describe_error(exc))) from exc

        # 走到这里说明新模型可用，此时才真正“换上去”（先建新、后换旧）。
        previous, self._detector = self._detector, detector
        self.loaded = True
        self.info = info
        self.thread_id = threading.get_ident()
        self.load_thread_id = self.thread_id  # 记录加载发生在哪个线程，便于诊断
        self.warnings = [str(w) for w in (getattr(detector, "warnings", None) or [])]
        if previous is not None and previous is not detector:
            # 旧模型必须显式关闭，否则它的显存不会被释放。
            warning = _close_quietly(previous)
            if warning:
                self.warnings.append(tr('关闭旧模型时出错：{0}').format(warning))
        return info

    def close(self) -> list[str]:
        """释放当前 detector；返回警告列表，永不抛异常。

        副作用:
            清空 ``_detector``、把 ``loaded`` 置 False，并调用模型自己的 ``close()``。
            关闭失败不阻断调用方（关闭流程里一律“尽力而为”）。
        """
        detector, self._detector = self._detector, None  # 先摘引用再关，避免重入
        self.loaded = False
        errors: list[str] = []
        if detector is not None:
            warning = _close_quietly(detector)
            if warning:
                errors.append(warning)
        return errors

    # -- 前置守卫 ----------------------------------------------------------
    def _require_detector(self) -> Any:
        """取当前 detector；未加载时抛 :class:`UAVDetError` 提示去模型页加载。"""
        if self._detector is None or not self.loaded:
            raise UAVDetError(tr('尚未加载检测模型，请先在【模型与参数】页加载 10 类权重'))
        return self._detector

    @staticmethod
    def _require_worker_thread() -> None:
        """断言当前不在主线程；在主线程调用推理时抛 ``RuntimeError``。

        异常:
            RuntimeError: 调用方是 GUI 主线程（会让界面卡死，必须禁止）。
        """
        if threading.current_thread() is threading.main_thread():
            raise RuntimeError(
                tr('推理必须在工作线程中执行；主线程不允许调用 Detector.predict')
            )

    # -- 推理 --------------------------------------------------------------
    def predict(self, image_bgr: Any, options: InferenceOptions, *,
                image_id: str = "array", source: str = "") -> PredictionResult:
        """在调用方（worker）线程里跑一次预测。

        参数:
            image_bgr: BGR 数组。
            options: 推理参数（conf / iou / imgsz / max_det / device…）。
            image_id: 结果里记录的画面标识，单图任务用文件名。
            source: 结果里记录的来源描述（文件名或 ``camera0``）。

        返回:
            :class:`uavdet.types.PredictionResult`。

        异常:
            UAVDetError: 模型未加载，或 ``options`` 不是 ``InferenceOptions``。
            RuntimeError: 在主线程调用（见 :meth:`_require_worker_thread`）。
        """
        detector = self._require_detector()
        self._require_worker_thread()
        if not isinstance(options, InferenceOptions):
            raise UAVDetError(tr('options 必须是 InferenceOptions，收到 {0}').format(type(options).__name__))
        result = detector.predict(image_bgr, options, image_id=image_id, source=source)
        self.thread_id = threading.get_ident()  # 记录本次推理所在线程，便于诊断
        return result

    def annotate(self, image_bgr: Any, detections: Any) -> Any:
        """把检测框画到图上；绘制失败也不能丢掉检测结果。

        参数:
            image_bgr: 原图（BGR 数组）。
            detections: 检测结果列表。

        返回:
            标注后的 BGR 数组；detector 不支持标注或返回 ``None`` 时返回原图。

        副作用:
            绘制异常只记进 ``self.warnings``（界面显示原图 + 警告），不向外抛，
            这样检测表格仍然可看。
        """
        detector = self._require_detector()
        self._require_worker_thread()
        annotate = getattr(detector, "annotate", None)
        if not callable(annotate):
            return image_bgr  # 该检测器不支持标注：直接显示原图
        try:
            annotated = annotate(image_bgr, detections)
        except Exception as exc:  # noqa: BLE001 - keep the detection table usable
            # 画图失败降级为“原图 + 警告”，保证检测结果不被一串异常毁掉。
            self.warnings.append(tr('标注绘制失败，显示原图：{0}').format(describe_error(exc)))
            return image_bgr.copy()  # 复制一份，避免调用方误改共享缓冲
        return image_bgr if annotated is None else annotated

    # -- 状态摘要 ----------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        """打包成可显示 / 可持久化的状态字典。

        返回:
            含 ``weights`` / ``device`` / ``loaded`` / ``warnings`` / ``info`` /
            ``thread_id`` 的新字典（改它不会影响会话自身状态）。
        """
        return {
            "weights": self.weights,
            "device": self.device,
            "loaded": bool(self.loaded),
            "warnings": list(self.warnings),
            "info": dict(self.info),  # 浅拷贝，避免外部改动内部摘要
            "thread_id": self.thread_id,
        }


# ---------------------------------------------------------------------------
# QThread 工作线程（按需构建）
# ---------------------------------------------------------------------------
# 注册三个线程类；lambda 只是延后调用 _build，此刻不会导入 Qt。
_lazy = LazyExports(__name__, lambda: _build()).register(
    "ModelLoadTask", "ImageTask", "StreamTask"
)


def __getattr__(name: str) -> Any:
    """模块级属性钩子（PEP 562）：把线程类名字转交 :class:`LazyExports`。

    参数:
        name: 被访问的属性名（``ModelLoadTask`` / ``ImageTask`` / ``StreamTask``）。

    返回:
        构建出来的 ``QThread`` 子类。

    异常:
        AttributeError: 名字没有被 :meth:`LazyExports.register` 声明。
    """
    return _lazy.resolve(name)


def _build() -> dict[str, Any]:
    """导入 Qt 并定义三个工作线程类（只在首次访问它们时执行一次）。

    返回:
        ``{名字: 类}`` 字典，键与模块级 ``__getattr__`` 导出的名字一致。

    副作用:
        导入 PyQt6；返回的类会被 :meth:`LazyExports.resolve` 写进本模块命名空间。
    """
    from PyQt6.QtCore import QThread, pyqtSignal

    class ModelLoadTask(QThread):
        """在工作线程里加载权重（加载过程绝不占用 GUI 线程）。

        信号:
            loaded(object, dict): 加载成功，携带会话对象与 info 摘要。
            failed(str): 失败原因（已格式化成“类型名: 消息”）。
        """

        loaded = pyqtSignal(object, dict)   # DetectorSession, info dict
        failed = pyqtSignal(str)

        def __init__(self, session: DetectorSession, parent: Any = None):
            """绑定会话；真正的加载发生在 run() 里。"""
            super().__init__(parent)
            self.session = session  # 会话由主窗口创建并持有，这里只借来跑 load()

        def run(self) -> None:  # noqa: D401 - Qt entry point
            """线程入口：加载模型，成功发 ``loaded``、失败发 ``failed``。

            异常处理:
                所有异常都在内部转换成信号，绝不让异常穿出 ``run()``（在 Qt 线程里
                抛出的异常会直接终止进程）。
            """
            try:
                info = self.session.load()
            except Exception as exc:  # noqa: BLE001 - reported to the UI
                self.failed.emit(describe_error(exc))
                return  # 失败就不再发 loaded
            self.loaded.emit(self.session, dict(info or {}))

    class ImageTask(QThread):
        """单张图片的一次推理，跑在工作线程里。

        信号:
            succeeded(object, object): ``(PredictionResult, 标注后的 BGR 数组)``；
                不需要标注时第二个参数是 ``None``。
            failed(str): 失败原因。
        """

        succeeded = pyqtSignal(object, object)   # PredictionResult, annotated BGR
        failed = pyqtSignal(str)

        def __init__(self, session: DetectorSession, image_bgr: Any,
                     options: InferenceOptions, *, image_id: str = "image",
                     source: str = "", annotate: bool = True, parent: Any = None):
            """保存单图推理所需的会话、BGR 图像、推理参数与导出信息。"""
            super().__init__(parent)
            self.session = session
            self.image = image_bgr  # BGR 数组：主线程读入，worker 线程推理
            self.options = options
            self.image_id = image_id
            self.source = source
            self.annotate_output = bool(annotate)  # 是否顺带输出标注图

        def run(self) -> None:  # noqa: D401 - Qt entry point
            """线程入口：先预测再（可选）标注，最后一次性发信号。

            异常处理:
                异常转成 ``failed`` 信号上报，不穿出 ``run()``。
            """
            try:
                result = self.session.predict(
                    self.image, self.options,
                    image_id=self.image_id, source=self.source,
                )
                # 标注也在 worker 线程做：主线程只负责把结果贴到控件上。
                annotated = (self.session.annotate(self.image, result.detections)
                             if self.annotate_output else None)
            except Exception as exc:  # noqa: BLE001 - reported to the UI
                self.failed.emit(describe_error(exc))
                return
            self.succeeded.emit(result, annotated)

    class StreamTask(QThread):
        """视频文件 / 摄像头的逐帧检测任务。

        信号:
            frame_ready(object, object): ``(标注后的 BGR 帧, PredictionResult)``，
                每处理完一帧发一次（排队到 GUI 线程）。
            failed(str): 失败原因（打开失败、读帧异常、释放失败等）。

        停止:
            用 ``request_stop()`` 置位 :class:`threading.Event`，worker 在每次
            read / predict 之前检查它，因此不依赖 Qt 事件循环是否被处理。

        属性:
            frames_processed: 已处理帧数。
            released: 采集对象是否已成功释放（``finally`` 里 release 成功才为 True）。
            last_error: 结束时留下的错误文本（正常结束为 ``None``）。
        """

        frame_ready = pyqtSignal(object, object)   # annotated BGR, PredictionResult
        failed = pyqtSignal(str)

        def __init__(self, session: DetectorSession, source: str | int,
                     options: InferenceOptions, *,
                     capture_factory: Callable[[str | int], Any] | None = None,
                     annotate: bool = True, parent: Any = None):
            """保存视频路径/摄像头序号、推理参数与采集工厂。"""
            super().__init__(parent)
            self.session = session
            self.source = source  # 视频路径（str）或摄像头序号（int）
            self.options = options
            self.capture_factory = capture_factory or default_capture_factory
            self.annotate_output = bool(annotate)
            #: 跨线程的停止标志：另一个线程随时 set，worker 每一轮都检查。
            self._stop = threading.Event()
            self.frames_processed = 0
            self.released = False
            self.last_error: str | None = None

        # -- 控制 ------------------------------------------------------------
        def request_stop(self) -> None:
            """请求结束循环；任何线程都能调用，不需要 Qt 事件循环。

            说明:
                只置位事件，不 join、不阻塞；真正的资源释放在 ``run()`` 的
                ``finally`` 里完成（可能还要等当前一帧处理完）。
            """
            self._stop.set()

        @property
        def stop_requested(self) -> bool:
            """是否已经请求过停止（界面用它决定按钮状态）。"""
            return self._stop.is_set()

        def source_label(self) -> str:
            """把输入源转成可读短名：摄像头是 ``camera0``，文件则原样返回路径。"""
            if isinstance(self.source, int):
                return f"camera{self.source}"
            return str(self.source)

        # -- Qt 线程入口 -------------------------------------------------------
        def run(self) -> None:
            """线程主循环：打开输入 → 逐帧读图 / 推理 / 发信号 → 必定释放资源。

            异常处理:
                任何异常都先记进 ``error``，循环结束后统一 ``emit failed``；这样
                ``finally`` 里的 ``release()`` 一定有机会执行。
            """
            capture: Any = None
            error: str | None = None
            try:
                capture = self.capture_factory(self.source)
                if capture is None:
                    raise UAVDetError(tr('无法创建视频/摄像头采集对象'))
                is_opened = getattr(capture, "isOpened", None)
                if callable(is_opened) and not bool(is_opened()):
                    # 文件不存在 / 摄像头被占用：这里就失败，不用等第一帧。
                    raise UAVDetError(tr('无法打开输入源：{0}').format(self.source))
                while not self._stop.is_set():
                    ok, frame = capture.read()  # 阻塞读；期间仍可用 request_stop 打断
                    if not ok or frame is None:
                        break  # 文件读完或摄像头断开：按正常结束处理
                    if self._stop.is_set():
                        break  # read 期间被叫停：这一帧直接丢弃
                    index = self.frames_processed + 1
                    result = self.session.predict(
                        frame, self.options,
                        image_id=f"{self.source_label()}#{index}",
                        source=self.source_label(),
                    )
                    annotated = (self.session.annotate(frame, result.detections)
                                 if self.annotate_output else frame)
                    self.frames_processed = index
                    self.frame_ready.emit(annotated, result)  # 排队给 GUI 线程绘制
            except Exception as exc:  # noqa: BLE001 - reported to the UI
                error = describe_error(exc)
            finally:
                # 无论正常结束、出错还是用户停止，都必须释放采集资源。
                if capture is not None:
                    releaser = getattr(capture, "release", None)
                    try:
                        if callable(releaser):
                            releaser()
                            self.released = True
                    except Exception as exc:  # noqa: BLE001
                        extra = tr('释放采集资源失败：{0}').format(describe_error(exc))
                        error = f"{error}; {extra}" if error else extra
            self.last_error = error
            if error:
                self.failed.emit(error)

    # 键必须与上面的 register() 一致，LazyExports 依据它们注入模块命名空间。
    return {"ModelLoadTask": ModelLoadTask, "ImageTask": ImageTask, "StreamTask": StreamTask}
