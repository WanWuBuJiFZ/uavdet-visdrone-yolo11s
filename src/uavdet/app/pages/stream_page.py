"""视频与摄像头页：选择输入源，开始 / 停止检测，显示当前帧与当前帧统计。

职责
----
* 在“视频文件”和“摄像头序号”两种输入之间切换，并把选择结果交给 worker；
* 发起 / 停止 :class:`~uavdet.app.workers.StreamTask`，逐帧接收标注图并刷新界面；
* 允许把当前帧（带框）另存为图片。

主要控件
--------
* 工具栏第一行：视频 / 摄像头单选、视频路径框、【浏览…】、摄像头序号输入框；
* 工具栏第二行：【开始】【停止】【保存当前帧】+ 右侧“输入：…”说明；
* 左侧 :class:`uavdet.app.widgets.ImageView`：逐帧更新的等比缩放画面；
* 右侧：“当前帧目标数”、已接收帧数、
  :class:`~uavdet.app.widgets.ClassCountsTable`；
* 底部状态行：与主窗口状态栏同步。

数据流
------
用户点【开始】→ :meth:`StreamPage.start_stream` 解析输入源、创建 ``StreamTask`` 并经
``main_window.acquire_task`` 占用任务槽 → worker 线程循环执行
“``capture.read()`` → ``session.predict`` → ``session.annotate``” → 每帧发
``frame_ready(annotated, result)`` → :meth:`StreamPage._on_frame` 换画面、更新计数；
用户点【停止】或关闭程序 → ``request_stop()``，采集对象在 worker 的 ``finally`` 里释放。

停止与资源释放
--------------
停止由 :class:`threading.Event` 驱动，所以即使 worker 正阻塞在 ``capture.read()``
里也能生效；正常结束、出错、用户停止这三条路径都会释放采集资源。本页只响应信号，
从不直接碰 ``cv2.VideoCapture``。

统计口径
--------
标题写的是“当前帧目标数”：屏幕上这一帧里的目标个数，不是整段视频的去重跟踪数。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
from typing import Any  # 重复导入（历史遗留）：不影响运行，保持原样

from ...types import UAVDetError
from ..widgets import LazyExports
from ..i18n import tr

__all__ = ["StreamPage"]

# 懒导出：导入本模块时不 import Qt，第一次取 StreamPage 时才由 _build() 构建类。
_lazy = LazyExports(__name__, lambda: _build()).register("StreamPage")


def __getattr__(name: str) -> Any:
    """按需构建并返回页面类（PEP 562 的模块级 ``__getattr__``）。

    参数:
        name: 请求的属性名；本模块只注册了 ``StreamPage``。

    返回:
        构建好的页面类；重复访问命中 :class:`LazyExports` 的缓存。

    异常:
        名字不在注册表里时，由 :meth:`LazyExports.resolve` 抛 ``AttributeError``。
    """
    return _lazy.resolve(name)


def _build() -> dict[str, Any]:
    """导入 Qt 并定义 :class:`StreamPage`（惰性执行一次）。

    返回:
        ``{"StreamPage": StreamPage}``，交给 :class:`LazyExports` 缓存并按名导出。

    副作用:
        首次调用时才 ``import PyQt6``；模块级 import 不会拉起 Qt。
    """
    # Qt 基础类型与控件都在函数内导入，保证“导入本模块”不等于“加载 Qt”。
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QRadioButton,
        QSizePolicy,
        QSpinBox,
        QSplitter,
        QVBoxLayout,
        QWidget,
    )

    # 同包内的控件与 worker：后者提供逐帧采集 + 推理的 QThread。
    from .. import widgets
    from ..workers import StreamTask

    class StreamPage(QWidget):
        """视频与摄像头页：视频文件或摄像头序号进，标注帧和计数出。

        参数:
            main_window: 主窗口；本页通过它取会话、推理参数、忙闲状态与状态栏。
            parent: Qt 父控件，通常由主窗口的页面容器传入。

        副作用:
            构造时即建界面并同步按钮状态；不打开任何采集设备。
        """

        def __init__(self, main_window: Any, parent: QWidget | None = None):
            """初始化页面状态、建界面，并把按钮切到“未开始”的初始态。

            参数:
                main_window: 主窗口引用（本页只使用、不拥有）。
                parent: Qt 父控件。

            副作用:
                建控件、连信号；不打开摄像头 / 视频文件。
            """
            super().__init__(parent)
            self.main_window = main_window
            self.current_frame: Any = None  # 当前标注帧的 BGR 数组，用于保存
            self.last_result: Any = None  # 当前帧的 PredictionResult
            self.frame_count = 0  # 本次会话已接收的帧数（只增不减）
            self.stream_task: Any = None  # 当前 / 最近一个 StreamTask 的引用
            #: 可注入的 ``capture_factory(target) -> capture``（测试用假采集器）
            self.capture_factory: Any = None
            self._running = False  # 本页认为流是否正在跑
            self._last_error: str | None = None  # 非 None 表示失败过，结束文案据此改写
            self._last_dir = Path.cwd()  # 视频文件对话框的起始目录
            self.setObjectName("page")  # 供 QSS 选中整页背景
            self._build_ui()
            self._sync_buttons()  # 初始 idle：开始可用、停止/保存不可用

        # -- 构建 --------------------------------------------------------------
        def _build_ui(self) -> None:
            """搭建页面控件树：工具栏（两行）+ 左画面 / 右统计 + 底部状态行。"""
            root = QVBoxLayout(self)
            root.setContentsMargins(16, 12, 16, 12)  # 页面四周留白
            root.setSpacing(10)  # 各卡片之间统一间距

            # 工具栏卡片：第一行选输入源，第二行是动作按钮
            toolbar = QWidget()
            toolbar.setObjectName("card")
            outer = QVBoxLayout(toolbar)
            outer.setContentsMargins(12, 10, 12, 10)
            outer.setSpacing(8)

            # ---- 第一行：视频 / 摄像头单选 + 对应的输入控件 ----
            mode_row = QHBoxLayout()
            mode_row.setSpacing(10)
            self.video_radio = QRadioButton(tr('视频文件'))
            self.video_radio.setChecked(True)  # 默认用视频文件模式
            self.camera_radio = QRadioButton(tr('摄像头'))
            mode_row.addWidget(self.video_radio)
            mode_row.addWidget(self.camera_radio)
            mode_row.addSpacing(8)

            self.path_edit = QLineEdit()
            self.path_edit.setPlaceholderText(tr('选择 mp4 / avi / mov 视频文件…'))
            # 在路径框里回车等同点【开始】，少一次鼠标移动
            self.path_edit.returnPressed.connect(self.start_stream)
            mode_row.addWidget(self.path_edit, 1)  # 路径框吃满剩余宽度
            self.browse_button = QPushButton(tr('浏览…'))
            self.browse_button.setProperty("kind", "ghost")
            self.browse_button.clicked.connect(self._choose_video)  # 点击 → 选视频文件
            mode_row.addWidget(self.browse_button)

            self.index_label = QLabel(tr('摄像头序号'))  # 摄像头模式下才显示
            self.index_label.setObjectName("field_label")
            mode_row.addWidget(self.index_label)
            self.index_spin = QSpinBox()
            self.index_spin.setRange(0, 16)  # 一般机器不会挂 16 个以上摄像头
            self.index_spin.setValue(0)
            mode_row.addWidget(self.index_spin)
            outer.addLayout(mode_row)

            # ---- 第二行：开始 / 停止 / 保存当前帧 + 输入说明 ----
            action_row = QHBoxLayout()
            action_row.setSpacing(9)
            self.start_button = QPushButton(tr('开始'))
            self.start_button.setProperty("kind", "primary")
            self.start_button.clicked.connect(self.start_stream)  # 点击 → 起 worker 线程
            self.stop_button = QPushButton(tr('停止'))
            self.stop_button.setProperty("kind", "danger")  # 危险色：会中断采集
            self.stop_button.clicked.connect(self.stop_stream)  # 点击 → 请求停止并释放采集
            self.save_button = QPushButton(tr('保存当前帧'))
            self.save_button.setProperty("kind", "ghost")
            self.save_button.clicked.connect(self._save_frame_dialog)  # 点击 → 另存当前帧
            for button in (self.start_button, self.stop_button, self.save_button):
                button.setCursor(Qt.CursorShape.PointingHandCursor)  # 悬停变手型
                action_row.addWidget(button)
            action_row.addStretch()  # 把输入说明推到最右侧
            self.input_label = QLabel(tr('输入：未选择'))
            self.input_label.setObjectName("hint_line")
            action_row.addWidget(self.input_label)
            outer.addLayout(action_row)
            root.addWidget(toolbar)

            # 主体用可拖动的左右分栏：左画面、右统计
            splitter = QSplitter(Qt.Orientation.Horizontal)
            splitter.setHandleWidth(6)  # 拖动条宽度

            # ---- 左栏：逐帧刷新的等比缩放画面 ----
            self.view = widgets.ImageView(placeholder=tr('尚未开始视频 / 摄像头检测'))
            splitter.addWidget(self.view)

            # ---- 右栏：当前帧总数 + 已接收帧数 + 分类计数 ----
            right = QWidget()
            right.setObjectName("card")
            right_layout = QVBoxLayout(right)
            right_layout.setContentsMargins(12, 10, 12, 10)
            right_layout.setSpacing(8)

            # 大字总数：只统计屏幕上的这一帧（不是整段视频的跟踪数）
            self.total_label = QLabel(tr('当前帧目标数：0'))
            self.total_label.setObjectName("total_label")
            self.total_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            right_layout.addWidget(self.total_label)

            self.frame_label = QLabel(tr('已接收帧：0'))  # 本页自己累计，不依赖 worker
            self.frame_label.setObjectName("hint_line")
            self.frame_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            right_layout.addWidget(self.frame_label)

            counts_title = QLabel(tr('分类计数（当前帧）'))
            counts_title.setObjectName("card_title")
            right_layout.addWidget(counts_title)
            self.class_table = widgets.ClassCountsTable()
            self.class_table.setSizePolicy(QSizePolicy.Policy.Expanding,
                                           QSizePolicy.Policy.Expanding)
            right_layout.addWidget(self.class_table, 1)  # 计数表吃满剩余高度
            splitter.addWidget(right)

            # 初始比例 640:420，窗口缩放时按 3:2 分配新增空间
            splitter.setSizes([640, 420])
            splitter.setStretchFactor(0, 3)
            splitter.setStretchFactor(1, 2)
            root.addWidget(splitter, 1)

            # 底部状态行：一句话说明 + 自动换行，错误时由 _set_status 变色
            self.status = QLabel(tr('选择视频文件或摄像头后点击【开始】'))
            self.status.setObjectName("status_line")
            self.status.setWordWrap(True)
            root.addWidget(self.status)

            # 两枚单选按钮互斥：只在“视频文件”这一个信号上挂槽即可
            self.video_radio.toggled.connect(self._sync_mode)
            self._sync_mode()  # 按默认模式先同步一次显示与可用性

        # -- 小工具 ------------------------------------------------------------
        def _set_status(self, text: str, error: bool = False) -> None:
            """在页面底部与主窗口状态栏同时显示一句话。

            参数:
                text: 要显示的文本（调用方已 ``tr()`` 翻译）。
                error: True 时给 QSS 打上错误色的标记。

            副作用:
                改完属性必须 unpolish/polish 一次，Qt 才会按新属性重算样式。
            """
            self.status.setText(str(text))
            self.status.setProperty("error", "true" if error else "false")
            style = self.status.style()
            style.unpolish(self.status)  # 先摘掉旧样式
            style.polish(self.status)  # 再按新属性重算
            self.main_window.set_status(str(text), error=error)  # 同步到主窗口状态栏

        def capture_state(self) -> dict[str, Any]:
            """收集“切换语言重建界面”时需要带走的输入选择（只读）。

            返回:
                ``{"video": 是否视频模式, "path": 路径框文字,
                "camera_index": 摄像头序号}``；流本身不会自动恢复（重建前已停止）。
            """
            return {"video": bool(self.video_radio.isChecked()),
                    "path": self.path_edit.text(),
                    "camera_index": int(self.index_spin.value())}

        def restore_state(self, state: Mapping[str, Any]) -> None:
            """把 :meth:`capture_state` 收集的选择灌回重建后的页面。

            参数:
                state: ``capture_state`` 的返回值；缺键时保持控件默认值。

            副作用:
                会改控件内容与模式显示；不会自动开始检测。
            """
            if state.get("path"):
                self.path_edit.setText(str(state["path"]))
            self.index_spin.setValue(int(state.get("camera_index") or 0))
            if state.get("video", True):
                self.video_radio.setChecked(True)  # 旧版状态里没有 video 字段时按视频模式
            else:
                self.camera_radio.setChecked(True)
            self._sync_mode()  # 模式变了：重算显隐与按钮

        def _sync_mode(self) -> None:
            """按“视频文件 / 摄像头”模式切换输入控件的显示与可用性。"""
            video = self.video_radio.isChecked()
            # 视频模式只显示路径框与浏览按钮；摄像头模式只显示序号，避免误操作
            self.path_edit.setVisible(video)
            self.browse_button.setVisible(video)
            self.index_label.setVisible(not video)
            self.index_spin.setVisible(not video)
            self._sync_buttons()

        def _sync_buttons(self) -> None:
            """按“是否在跑 / 主窗口是否忙 / 有没有帧”统一刷新控件状态与输入说明。"""
            busy = self.main_window.is_busy()
            running = self._running
            # 跑起来之后开始不可点、停止可点；没帧可存时保存也不可点
            self.start_button.setEnabled(not busy and not running)
            self.stop_button.setEnabled(running)
            self.save_button.setEnabled(self.current_frame is not None)
            # 运行期间锁住输入源，避免改了控件却对不上正在采集的流
            for widget in (self.path_edit, self.browse_button, self.video_radio,
                           self.camera_radio):
                widget.setEnabled(not running)
            self.index_spin.setEnabled(not running and self.camera_radio.isChecked())
            # 右侧“输入：…”说明：运行中固定显示真正的来源，空闲时跟随控件
            if running:
                self.input_label.setText(tr('输入：{0}').format(self._source_text()))
            elif self.video_radio.isChecked():
                text = self.path_edit.text().strip()
                self.input_label.setText(tr('输入：{0}').format(text) if text else tr('输入：未选择视频文件'))
            else:
                self.input_label.setText(tr('输入：摄像头 {0}').format(self.index_spin.value()))

        def _source_text(self) -> str:
            """把当前输入选择描述成一句中文（用于状态行与“输入：…”标签）。"""
            if self.camera_radio.isChecked():
                return tr('摄像头 {0}').format(self.index_spin.value())
            text = self.path_edit.text().strip()
            return text or tr('未选择视频文件')

        # -- 输入 --------------------------------------------------------------
        def _choose_video(self) -> None:
            """弹文件对话框选视频，选中后回填路径并切到视频模式。"""
            path, _ = QFileDialog.getOpenFileName(
                self, tr('选择视频文件'), str(self._last_dir),
                tr('视频 (*.mp4 *.avi *.mov *.mkv *.m4v);;所有文件 (*)'),
            )
            if path:  # 用户取消时 path 为空串
                self.path_edit.setText(path)
                self.video_radio.setChecked(True)  # 选了文件就一定是视频模式
                self._last_dir = Path(path).parent  # 下次从同一目录开始
                self._sync_buttons()

        def set_input(self, kind: str, value: str | int = "") -> None:
            """不用对话框直接设定输入源（测试与截图脚本用）。

            参数:
                kind: 以 ``cam`` 开头表示摄像头，其它值一律按视频文件处理。
                value: 摄像头序号或视频路径；非法序号回退为 0。

            副作用:
                改控件内容与模式；视频路径所在目录存在时更新 ``_last_dir``。
            """
            if str(kind).lower().startswith("cam"):
                self.camera_radio.setChecked(True)
                try:
                    self.index_spin.setValue(int(value or 0))
                except (TypeError, ValueError):
                    self.index_spin.setValue(0)  # 序号不是整数就回到 0 号摄像头
            else:
                self.video_radio.setChecked(True)
                self.path_edit.setText(str(value))
                if value:
                    candidate = Path(str(value))
                    if candidate.parent.exists():
                        self._last_dir = candidate.parent
            self._sync_buttons()

        def _resolve_source(self) -> tuple[Any, str | None]:
            """把界面上的选择解析成 worker 能用的输入源。

            返回:
                ``(source, error)``：``source`` 是摄像头序号（int）或视频路径（str）；
                校验失败时 ``source`` 为 ``None``、``error`` 是给人看的中文原因。
            """
            if self.camera_radio.isChecked():
                return int(self.index_spin.value()), None
            text = self.path_edit.text().strip()
            if not text:
                return None, tr('请先选择视频文件，或切换到摄像头输入')
            path = Path(text).expanduser()  # 允许 ~/... 形式的路径
            if not path.is_file():
                return None, tr('视频文件不存在：{0}').format(path)
            return str(path), None

        # -- 流的生命周期 ------------------------------------------------------
        def start_stream(self) -> bool:
            """启动逐帧检测任务。

            返回:
                True 表示任务已启动；False 表示被前置检查挡下
                （忙 / 没模型 / 输入源非法 / 主窗口拒绝）。

            副作用:
                经 ``main_window.acquire_task`` 占用唯一任务槽；连好信号后
                ``task.start()`` 起一个 ``QThread``，本函数随即返回。
            """
            if self.main_window.is_busy():
                self._set_status(tr('当前已有任务在运行，请等待结束或先停止'), error=True)
                return False
            session = self.main_window.session
            if session is None or not session.loaded:
                self._set_status(tr('尚未加载模型：请先在【模型与参数】页加载 10 类权重'), error=True)
                return False
            source, error = self._resolve_source()  # 摄像头序号 或 视频路径
            if error is not None:
                self._set_status(error, error=True)
                return False

            options = self.main_window.inference_options()  # conf/iou/imgsz/device 快照
            # capture_factory 为空时 worker 用真实 cv2.VideoCapture，测试可注入假采集器
            task = StreamTask(session, source, options,
                              capture_factory=self.capture_factory)
            # 先抢任务槽：抢不到说明别的任务正在跑，直接放弃，绝不启动线程
            if not self.main_window.acquire_task(task, tr('视频检测中：{0}').format(self._source_text())):
                return False
            # worker → GUI：每帧带 (标注图, 结果)，出错带错误文本
            task.frame_ready.connect(self._on_frame)
            task.failed.connect(self._on_failure)  # 出错 → 红色状态
            task.finished.connect(self._on_finished)  # 结束 → 刷新按钮与结束文案
            self.stream_task = task  # 保住引用：线程结束前不能被 GC 回收
            self._running = True
            self._last_error = None  # 新会话开始：清掉上一次的错误标记
            self.frame_count = 0
            self.frame_label.setText(tr('已接收帧：0'))
            self._sync_buttons()  # 立刻锁输入、把“停止”点亮
            self._set_status(tr('检测中：{0} … 点击【停止】结束').format(self._source_text()))
            task.start()  # 真正开线程；采集与推理都在 worker 里
            return True

        def stop_stream(self) -> bool:
            """请求停止当前流；采集资源由 worker 的 ``finally`` 负责释放。

            返回:
                True 表示已发出停止请求；False 表示当前没有在跑的流。

            副作用:
                立即禁用【停止】按钮，避免重复点击造成状态错乱。
            """
            task = self.stream_task
            if task is None or not self._running:
                return False
            task.request_stop()  # 置位 threading.Event，worker 下一轮循环即退出
            self.stop_button.setEnabled(False)  # 等 _on_finished 回来再刷新整体状态
            self._set_status(tr('正在停止…'))
            return True

        def _on_frame(self, annotated: Any, result: Any) -> None:
            """worker 每出一帧就调用一次：换画面、更新总数与分类计数。

            参数:
                annotated: 画好框的 BGR 帧（``None`` 表示这一帧没有可显示图像）。
                result: 该帧的 :class:`~uavdet.types.PredictionResult`（可能为 None）。
            """
            self.current_frame = annotated
            self.last_result = result
            self.frame_count += 1  # 本页自己数：worker 的计数只用于结束文案
            if annotated is not None:
                self.view.set_image_bgr(annotated)  # 画布 paint 时等比缩放，无需预处理
            counts = result.class_counts() if result is not None else {}
            self.class_table.set_counts(counts)
            total = int(result.count) if result is not None else 0
            self.total_label.setText(tr('当前帧目标数：{0}').format(total))
            self.frame_label.setText(tr('已接收帧：{0}').format(self.frame_count))
            self._sync_buttons()  # 第一帧到达后“保存当前帧”应当变为可用

        def _on_failure(self, message: str) -> None:
            """worker 报错回调：记下错误（供结束文案判断）并显示红色状态。"""
            self._last_error = str(message)
            self._set_status(tr('视频/摄像头检测失败：{0}').format(message), error=True)

        def _on_finished(self) -> None:
            """worker 结束回调（正常结束、出错、用户停止都会来）：刷新状态与按钮。"""
            self._running = False
            self._sync_buttons()
            if self._last_error is not None:
                return  # 错误文案已经由 _on_failure 写过，不要用“已结束”覆盖它
            task = self.stream_task
            processed = int(getattr(task, "frames_processed", 0) or 0)
            if task is not None and getattr(task, "stop_requested", False):
                # 用户按了停止：文案说“已停止”，并给出实际处理帧数
                self._set_status(tr('已停止，共处理 {0} 帧').format(processed))
            else:
                # 视频读完 / 摄像头断开：文案说“输入已结束”
                self._set_status(tr('输入已结束，共处理 {0} 帧').format(processed))

        # -- 帧导出 ------------------------------------------------------------
        def _default_export_dir(self) -> Path:
            """保存帧对话框的默认目录：``<app_data_root>/captures``。"""
            root = getattr(self.main_window, "app_data_root", None) or Path.cwd()
            return Path(root) / "captures"

        def _save_frame_dialog(self) -> None:
            """把当前帧（带框）另存为 PNG/JPEG，默认文件名带帧序号。"""
            if self.current_frame is None:
                self._set_status(tr('还没有可保存的帧，请先开始检测'), error=True)
                return
            # 用已接收帧数命名，同一会话里连续保存不会互相覆盖
            default = self._default_export_dir() / f"frame_{self.frame_count:04d}.png"
            path, _ = QFileDialog.getSaveFileName(
                self, tr('保存当前帧'), str(default), tr('PNG 图片 (*.png);;JPEG 图片 (*.jpg)'))
            if not path:  # 用户取消
                return
            try:
                target = self.save_current_frame(path)
            except UAVDetError as exc:
                self._set_status(str(exc), error=True)
                return
            self._set_status(tr('已保存当前帧：{0}').format(target))

        def save_current_frame(self, path: str | Path) -> Path:
            """把屏幕上这一帧（含标注框）写盘。

            参数:
                path: 目标文件路径；PNG/JPEG 由后缀决定。

            返回:
                实际写入的路径。

            异常:
                :class:`UAVDetError`: 还没有帧可存，或写入失败。

            副作用:
                覆盖写入目标文件。
            """
            if self.current_frame is None:
                raise UAVDetError(tr('还没有可保存的帧，请先开始检测'))
            return widgets.write_image_bgr(path, self.current_frame)

        # -- 生命周期 ----------------------------------------------------------
        def on_busy_changed(self, busy: bool) -> None:
            """主窗口忙闲变化时的回调：本页只需重算控件可用性。

            参数:
                busy: 主窗口是否正在跑后台任务；本页不直接使用它，现读即最新。
            """
            self._sync_buttons()

        def on_shutdown(self) -> None:
            """关闭 / 重建界面前：请求停止并最多等 4 秒，避免线程被析构。

            副作用:
                可能阻塞 GUI 线程约 4 秒；采集对象仍由 worker 的 ``finally`` 释放。
            """
            task = self.stream_task
            if task is None:
                return
            if task.isRunning():
                task.request_stop()  # 置位 Event：阻塞在 capture.read() 里也能退出
                task.wait(4000)  # 给 worker 时间跑完 finally 里的 release()

    return {"StreamPage": StreamPage}
