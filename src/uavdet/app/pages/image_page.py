"""图片检测页：选择 / 预览单张图片，调用工作线程检测，统计并导出结果。

职责
----
* 只处理“一张图”的输入与展示：选图、解码、等比预览、发起一次检测、填充分类计数
  表与检测明细表、导出标注图与 CSV；
* 页面**不碰检测器本身**：它向主窗口要已加载的
  :class:`~uavdet.app.workers.DetectorSession`，把 BGR 数组交给
  :class:`~uavdet.app.workers.ImageTask`，并且只在 Qt 队列信号的回调里改控件，
  所以 GUI 线程全程保持响应。

主要控件
--------
* 顶部工具栏：打开图片 / 开始检测 / 导出标注图 / 导出 CSV / 清除，右边是图片信息；
* 左侧 :class:`uavdet.app.widgets.ImageView`：按控件尺寸等比缩放（Aspect-Fit）的
  画布，检测前显示原图，检测后显示画了框的标注图；
* 右侧：“当前图片目标数”大字、:class:`~uavdet.app.widgets.ClassCountsTable`
  （固定 10 类行）、:class:`~uavdet.app.widgets.DetectionTable`（置信度降序明细）；
* 底部状态行：与主窗口状态栏显示同一句话。

数据流
------
1. 用户点【打开图片】→ :func:`uavdet.app.widgets.read_image_bgr` 解码为 BGR 数组
   → 刷新预览、图片信息与按钮可用性；
2. 用户点【开始检测】→ :meth:`ImagePage.start_detection` 创建 ``ImageTask``，先经
   ``main_window.acquire_task`` 抢占唯一的任务槽；
3. worker 线程里依次执行 ``session.predict`` 与 ``session.annotate``；
4. ``succeeded`` 信号经 Qt 队列回到 GUI 线程 → :meth:`ImagePage._on_result` 填表、
   改计数、更新状态；``finished`` 信号再解除忙闲、恢复按钮。

统计口径
--------
标题写的是“当前图片目标数”，即这张图里的目标个数，**不是**跨帧去重的跟踪数。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping
from typing import Any  # 重复导入（历史遗留）：不影响运行，保持原样

from ...types import UAVDetError
from ..widgets import LazyExports
from ..i18n import tr

__all__ = ["ImagePage"]

# 懒导出：导入本模块时不 import Qt，第一次取 ImagePage 时才由 _build() 构建类。
_lazy = LazyExports(__name__, lambda: _build()).register("ImagePage")


def __getattr__(name: str) -> Any:
    """按需构建并返回页面类（PEP 562 的模块级 ``__getattr__``）。

    参数:
        name: 请求的属性名；本模块只注册了 ``ImagePage``。

    返回:
        构建好的页面类；重复访问命中 :class:`LazyExports` 的缓存，不会重建。

    异常:
        名字不在注册表里时，由 :meth:`LazyExports.resolve` 抛 ``AttributeError``。
    """
    return _lazy.resolve(name)


def _build() -> dict[str, Any]:
    """导入 Qt 并定义 :class:`ImagePage`（惰性执行一次）。

    返回:
        ``{"ImagePage": ImagePage}``，交给 :class:`LazyExports` 缓存并按名导出。

    副作用:
        首次调用时才 ``import PyQt6``；模块级 import 不会拉起 Qt。
    """
    # Qt 基础类型与控件都在函数内导入，保证“导入本模块”不等于“加载 Qt”。
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QSizePolicy,
        QSplitter,
        QVBoxLayout,
        QWidget,
    )

    # 同包内的控件与 worker：后者提供真正跑推理的 QThread。
    from .. import widgets
    from ..workers import ImageTask

    class ImagePage(QWidget):
        """图片检测页：一张图进，检测明细 + 分类计数 + 导出出。

        参数:
            main_window: 主窗口；本页通过它取会话、推理参数、忙闲状态与状态栏。
            parent: Qt 父控件，通常由主窗口的页面容器传入。

        副作用:
            构造时即建界面并连信号；不加载模型、不读任何文件。
        """

        def __init__(self, main_window: Any, parent: QWidget | None = None):
            """初始化页面状态并搭建界面。

            参数:
                main_window: 主窗口引用（本页只使用、不拥有）。
                parent: Qt 父控件。

            副作用:
                建控件、连信号；不触发任何后台任务。
            """
            super().__init__(parent)
            self.main_window = main_window
            # 当前图片的原始 BGR uint8 数组（未画框）；None 表示还没选图。
            self.current_image: Any = None
            # 当前图片的路径；直接塞内存图（测试）时保持 None。
            self.current_image_path: Path | None = None
            # 最近一次检测的 PredictionResult；None 表示还没有结果可导出。
            self.result: Any = None
            # 检测器画好框的 BGR 数组：预览后图与导出标注图都用它。
            self.annotated: Any = None
            # 保留最后一次 ImageTask 的引用：QThread 被 GC 回收会 abort 进程。
            self.image_task: Any = None
            # 下次打开文件对话框的起始目录；选过图后跟着图片所在目录走。
            self._last_dir = Path.cwd()
            self.setObjectName("page")  # 供 QSS 选中整页背景
            self._build_ui()
            self.on_busy_changed(False)  # 初始 idle：按“无结果”禁用导出等按钮

        # -- 构建 --------------------------------------------------------------
        def _build_ui(self) -> None:
            """搭建页面控件树：工具栏 + 左预览 / 右结果 + 底部状态行。"""
            root = QVBoxLayout(self)
            root.setContentsMargins(16, 12, 16, 12)  # 页面四周留白
            root.setSpacing(10)  # 各卡片之间的统一间距

            # 顶部工具栏卡片：一排动作按钮 + 右侧当前图片信息
            toolbar = QWidget()
            toolbar.setObjectName("card")
            bar = QHBoxLayout(toolbar)
            bar.setContentsMargins(12, 10, 12, 10)
            bar.setSpacing(9)

            # 五个动作按钮；kind 属性交给 QSS 决定主按钮 / 幽灵按钮的配色
            self.open_button = self._button(tr('打开图片'), "primary", self._choose_image)
            self.run_button = self._button(tr('开始检测'), "primary", self.start_detection)
            self.export_png_button = self._button(tr('导出标注图'), "ghost", self._export_png)
            self.export_csv_button = self._button(tr('导出 CSV'), "ghost", self._export_csv)
            self.clear_button = self._button(tr('清除'), "ghost", self.clear)
            for button in (self.open_button, self.run_button, self.export_png_button,
                           self.export_csv_button, self.clear_button):
                bar.addWidget(button)
            bar.addStretch()  # 把图片信息推到最右侧
            self.image_info = QLabel(tr('未选择图片'))
            self.image_info.setObjectName("hint_line")
            bar.addWidget(self.image_info)
            root.addWidget(toolbar)

            # 主体用可拖动的左右分栏：左画面、右数字
            splitter = QSplitter(Qt.Orientation.Horizontal)
            splitter.setHandleWidth(6)  # 拖动条的宽度

            # ---- 左栏：等比缩放预览画布 ----
            left = QWidget()
            left_layout = QVBoxLayout(left)
            left_layout.setContentsMargins(0, 0, 0, 0)
            left_layout.setSpacing(8)
            self.view = widgets.ImageView(placeholder=tr('尚未选择图片'))
            left_layout.addWidget(self.view, 1)  # 拉伸因子 1：画布吃满剩余高度
            splitter.addWidget(left)

            # ---- 右栏：总数 + 分类计数表 + 检测明细表 ----
            right = QWidget()
            right.setObjectName("card")
            right_layout = QVBoxLayout(right)
            right_layout.setContentsMargins(12, 10, 12, 10)
            right_layout.setSpacing(8)

            # 大字总数：当前图片里的目标个数（不是视频里的跟踪数）
            self.total_label = QLabel(tr('当前图片目标数：0'))
            self.total_label.setObjectName("total_label")
            self.total_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            right_layout.addWidget(self.total_label)

            counts_title = QLabel(tr('分类计数（当前图片）'))
            counts_title.setObjectName("card_title")
            right_layout.addWidget(counts_title)
            self.class_table = widgets.ClassCountsTable()
            # 10 类固定行：预先留出高度，避免最后一行被滚动条挡住
            self.class_table.setMinimumHeight(300)
            self.class_table.setSizePolicy(QSizePolicy.Policy.Expanding,
                                           QSizePolicy.Policy.Preferred)
            right_layout.addWidget(self.class_table, 0)  # 不参与纵向拉伸

            detections_title = QLabel(tr('检测结果明细（按置信度降序）'))
            detections_title.setObjectName("card_title")
            right_layout.addWidget(detections_title)
            self.detection_table = widgets.DetectionTable()
            right_layout.addWidget(self.detection_table, 1)  # 明细表吃满剩余高度
            splitter.addWidget(right)

            # 初始比例 620:520，窗口缩放时按 3:2 分配新增空间
            splitter.setSizes([620, 520])
            splitter.setStretchFactor(0, 3)
            splitter.setStretchFactor(1, 2)
            root.addWidget(splitter, 1)

            # 底部状态行：一句话说明 + 自动换行，错误时由 _set_status 变色
            self.status = QLabel(tr('请点击【打开图片】选择一张图片'))
            self.status.setObjectName("status_line")
            self.status.setWordWrap(True)
            root.addWidget(self.status)

        @staticmethod
        def _button(text: str, kind: str, slot: Any) -> QPushButton:
            """造一个带样式属性、手型光标的按钮并连好回调。

            参数:
                text: 按钮文字（调用方已用 ``tr()`` 翻译）。
                kind: 写进 ``kind`` 动态属性的样式名，QSS 据此区分主/次按钮。
                slot: 点击回调（无参可调用对象）。

            返回:
                已连接 ``clicked`` 的新 ``QPushButton``。
            """
            button = QPushButton(text)
            button.setProperty("kind", kind)  # QSS 靠这个属性上色
            button.clicked.connect(slot)  # 点击 → 业务槽
            button.setCursor(Qt.CursorShape.PointingHandCursor)  # 悬停变手型
            return button

        # -- 状态与按钮联动 ----------------------------------------------------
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

        def _set_image_info(self) -> None:
            """刷新工具栏右侧的“文件名 · 宽×高”提示。"""
            if self.current_image is None:
                self.image_info.setText(tr('未选择图片'))
                return
            height, width = self.current_image.shape[:2]  # ndarray 的轴序是 (H, W, C)
            name = self.current_image_path.name if self.current_image_path else tr('内存图像')
            self.image_info.setText(f"{name} · {width}×{height}")

        def _reset_results(self) -> None:
            """清空上一次的检测结果（换图、清除、重新载入时都要调）。"""
            self.result = None
            self.annotated = None
            self.total_label.setText(tr('当前图片目标数：0'))
            self.class_table.set_counts({})  # 10 行计数全部归零
            self.detection_table.set_detections([])  # 明细表清空
            self._update_export_state()  # 没结果了就禁用两个导出按钮

        def _update_export_state(self) -> None:
            """按“有没有结果 / 有没有图 / 主窗口忙不忙”统一刷新按钮可用性。

            副作用:
                会读 :meth:`MainWindow.is_busy`，但不改变任何业务状态。
            """
            busy = self.main_window.is_busy()
            has_result = self.result is not None
            # 导出需要已有结果，且不能在别的后台任务跑着时写文件
            self.export_png_button.setEnabled(has_result and not busy)
            self.export_csv_button.setEnabled(has_result and not busy)
            self.clear_button.setEnabled(not busy)  # 忙时清除会打乱正在跑的任务
            # 检测要求已选图且 idle；打开新图同样只在 idle 时允许
            self.run_button.setEnabled(bool(self.current_image is not None) and not busy)
            self.open_button.setEnabled(not busy)

        # -- 选图与载入 --------------------------------------------------------
        def _choose_image(self) -> None:
            """弹文件对话框选一张图片，选中后交给 :meth:`load_image`。"""
            path, _ = QFileDialog.getOpenFileName(
                self, tr('选择要检测的图片'), str(self._last_dir),
                tr('图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;所有文件 (*)'),
            )
            if path:  # 用户取消时 path 为空串：什么也不做
                self.load_image(path)

        def load_image(self, path: str | Path) -> bool:
            """解码并预览 ``path``；解码失败只报错，不改动当前已载入的图片。

            参数:
                path: 图片文件路径；非 ASCII 路径由 ``read_image_bgr`` 负责兼容。

            返回:
                True 表示已成功载入并显示；False 表示解码 / 读取失败。

            异常:
                不向外抛异常：:class:`UAVDetError` 会被转成错误状态文字。

            副作用:
                更新 ``current_image`` / ``current_image_path`` / ``_last_dir``，
                清空上一次的检测结果，并把预览切回未标注的原图。
            """
            target = Path(path)
            try:
                image = widgets.read_image_bgr(target)
            except UAVDetError as exc:
                self._set_status(str(exc), error=True)
                return False
            self.current_image = image
            self.current_image_path = target
            # 记住目录（目录已消失时保留旧值），下次对话框从这里打开
            self._last_dir = target.parent if target.parent.exists() else self._last_dir
            self._reset_results()  # 换了图，旧结果必须作废
            self.view.set_image_bgr(image)  # 画布内部会在 paint 时等比缩放
            self._set_image_info()
            height, width = image.shape[:2]
            self._set_status(tr('已载入 {0}（{1}×{2}），点击【开始检测】运行模型').format(target.name, width, height))
            self._update_export_state()  # 有图了，开始检测按钮变可用
            return True

        def capture_state(self) -> dict[str, Any]:
            """收集“切换语言重建界面”时需要带走的状态（只读，不改任何东西）。

            返回:
                ``{"path": 图片路径或 None, "result": PredictionResult,
                "annotated": 标注图 BGR}``；结果与标注图按引用搬运，不复制大数组。
            """
            return {"path": str(self.current_image_path) if self.current_image_path else None,
                    "result": self.result, "annotated": self.annotated}

        def restore_state(self, state: Mapping[str, Any]) -> None:
            """把 :meth:`capture_state` 收集的状态灌回重建后的页面。

            参数:
                state: ``capture_state`` 的返回值；缺键时按“没有状态”处理。

            副作用:
                会重新解码图片并重填表格；文件已被删掉时静默跳过（不报错弹窗）。
            """
            path = state.get("path")
            if path and Path(path).is_file():
                # 原图按路径重新解码；标注图与结果直接在内存里重放，无需重算推理
                self.load_image(path)
                if state.get("result") is not None:
                    # 旧结果还在内存里，直接重放“检测完成”后的整套界面更新
                    self._on_result(state.get("result"), state.get("annotated"))

        def clear(self) -> None:
            """清除当前图片与结果；有任务在跑时拒绝，避免清掉正在用的数据。"""
            if self.main_window.is_busy():
                self._set_status(tr('当前有任务在运行，无法清除'), error=True)
                return
            self.current_image = None
            self.current_image_path = None
            self._reset_results()
            self.view.clear()  # 画布回到占位文字
            self._set_image_info()
            self._set_status(tr('已清除，请重新选择图片'))
            self._update_export_state()

        # -- 检测 --------------------------------------------------------------
        def start_detection(self) -> bool:
            """发起一次单图检测。

            返回:
                True 表示任务已启动；False 表示被前置检查挡下（忙 / 没图 / 没模型）。

            副作用:
                经 ``main_window.acquire_task`` 占用唯一任务槽；连好信号后
                ``task.start()`` 起一个 ``QThread``，之后的界面更新都在槽函数里。
            """
            if self.main_window.is_busy():
                self._set_status(tr('当前已有任务在运行，请等待结束或先停止'), error=True)
                return False
            if self.current_image is None:
                self._set_status(tr('请先打开一张图片'), error=True)
                return False
            session = self.main_window.session
            if session is None or not session.loaded:
                self._set_status(tr('尚未加载模型：请先在【模型与参数】页加载 10 类权重'), error=True)
                return False

            options = self.main_window.inference_options()  # conf/iou/imgsz/device 快照
            # image_id 取文件名主干：CSV 与 PredictionResult 里的 image_id 都用它
            stem = self.current_image_path.stem if self.current_image_path else "image"
            task = ImageTask(
                session, self.current_image, options,
                image_id=stem,
                source=str(self.current_image_path or tr('内存图像')),
            )
            # 先抢任务槽：抢不到说明别的任务正在跑，直接放弃，绝不启动线程
            if not self.main_window.acquire_task(task, tr('检测中：{0}').format(stem)):
                return False
            # worker → GUI：succeeded 带 (结果, 标注图)，failed 带错误文字
            task.succeeded.connect(self._on_result)
            task.failed.connect(self._on_failure)  # 出错 → 红色状态
            task.finished.connect(self._on_finished)  # 结束 → 刷新按钮可用性
            self.image_task = task  # 保住引用：线程结束前不能被 GC 回收
            self._update_export_state()
            self._set_status(tr('检测中：{0} …').format(stem))
            task.start()  # 真正开线程；本函数立即返回
            return True

        def _on_result(self, result: Any, annotated: Any) -> None:
            """worker 成功回调：填两张表、换预览图、更新总数与状态。

            参数:
                result: :class:`~uavdet.types.PredictionResult`。
                annotated: 检测器画好框的 BGR 数组；``None`` 表示这次没要求画图。
            """
            self.result = result
            self.annotated = annotated
            counts = result.class_counts()  # 类别名 → 数量
            self.class_table.set_counts(counts)
            self.detection_table.set_detections(result.sorted_detections())  # 置信度降序
            self.total_label.setText(tr('当前图片目标数：{0}').format(int(result.count)))
            if annotated is not None:
                self.view.set_image_bgr(annotated)  # 预览从原图换成标注图
            timing = dict(getattr(result, "timing", None) or {})
            extra = ""
            if "total_ms" in timing:
                try:
                    extra = tr(' · 耗时 {0} ms').format(format(float(timing['total_ms']), tr('f" · 耗时 {float(timing[\'total_ms\']):.1f} ms')))
                except (TypeError, ValueError):
                    extra = ""  # 时间值缺失或不是数字：只是不显示耗时，不报错
            self._set_status(tr('检测完成：{0} 个目标{1}').format(int(result.count), extra))
            self._update_export_state()  # 有结果了，导出按钮变可用

        def _on_failure(self, message: str) -> None:
            """worker 失败回调：把错误文字显示成红色状态（上一次结果保持不动）。"""
            self._set_status(tr('检测失败：{0}').format(message), error=True)
            self._update_export_state()

        def _on_finished(self) -> None:
            """worker 结束回调（成功、失败都会来）：只按最新状态刷新按钮。"""
            self._update_export_state()

        # -- 导出 --------------------------------------------------------------
        def _default_export_dir(self) -> Path:
            """导出对话框的默认目录：``<app_data_root>/exports``。"""
            root = getattr(self.main_window, "app_data_root", None) or Path.cwd()
            return Path(root) / "exports"

        def _export_png(self) -> None:
            """把标注图另存为 PNG/JPEG（由目标后缀决定格式）。"""
            if self.annotated is None:
                self._set_status(tr('没有可导出的检测结果，请先执行检测'), error=True)
                return
            stem = self.current_image_path.stem if self.current_image_path else "image"
            # 默认文件名带上原图主干，避免同一目录里导出多张时互相覆盖
            default = self._default_export_dir() / f"{stem}_detected.png"
            path, _ = QFileDialog.getSaveFileName(
                self, tr('导出标注图'), str(default), tr('PNG 图片 (*.png);;JPEG 图片 (*.jpg)'))
            if path:  # 取消时返回空串
                try:
                    target = self.save_annotated_image(path)
                except UAVDetError as exc:
                    self._set_status(str(exc), error=True)
                    return
                self._set_status(tr('已导出标注图：{0}').format(target))

        def _export_csv(self) -> None:
            """把检测明细另存为 CSV（一行一个目标）。"""
            if self.result is None:
                self._set_status(tr('没有可导出的检测结果，请先执行检测'), error=True)
                return
            stem = self.current_image_path.stem if self.current_image_path else "image"
            default = self._default_export_dir() / f"{stem}_detections.csv"
            path, _ = QFileDialog.getSaveFileName(
                self, tr('导出检测结果 CSV'), str(default), tr('CSV (*.csv);;所有文件 (*)'))
            if path:
                target = self.save_detections_csv(path)
                self._set_status(tr('已导出 CSV：{0}').format(target))

        def save_annotated_image(self, path: str | Path) -> Path:
            """把标注图写盘（PNG/JPEG 由后缀决定）。

            参数:
                path: 目标文件路径。

            返回:
                实际写入的路径。

            异常:
                :class:`UAVDetError`: 还没有标注图可写，或写入失败。

            副作用:
                覆盖写入目标文件（父目录由调用方保证）。
            """
            if self.annotated is None:
                raise UAVDetError(tr('没有可导出的标注图，请先执行检测'))
            return widgets.write_image_bgr(path, self.annotated)

        def save_detections_csv(self, path: str | Path) -> Path:
            """把每条检测写成一行 CSV（坐标是原图像素坐标，非缩放后坐标）。

            参数:
                path: 目标 CSV 路径；父目录不存在会自动创建。

            返回:
                实际写入的文件路径。

            异常:
                :class:`UAVDetError`: 还没有检测结果时抛出。

            副作用:
                覆盖写入（UTF-8；``newline=""`` 是为了让 csv 模块自己处理换行）。
            """
            if self.result is None:
                raise UAVDetError(tr('没有可导出的检测结果，请先执行检测'))
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)  # 目录缺失就补建
            rows = self.result.sorted_detections()
            with open(target, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                # 表头：图片 id、序号、类别 id/名、置信度、xyxy 框
                writer.writerow(["image_id", "index", "class_id", "class_name",
                                 "confidence", "x1", "y1", "x2", "y2"])
                for index, detection in enumerate(rows, start=1):
                    x1, y1, x2, y2 = detection.xyxy  # 左上角 + 右下角
                    # 置信度 6 位小数、坐标 2 位小数：够用且不产生浮点长尾
                    writer.writerow([
                        self.result.image_id, index, detection.class_id,
                        detection.class_name, f"{detection.confidence:.6f}",
                        f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                    ])
            return target

        # -- 生命周期 ----------------------------------------------------------
        def on_busy_changed(self, busy: bool) -> None:
            """主窗口忙闲变化时的回调：本页只需同步按钮可用性。

            参数:
                busy: 主窗口是否正在跑后台任务；本页不直接使用它，现读即最新。
            """
            self._update_export_state()

        def on_shutdown(self) -> None:
            """关闭 / 重建界面前：请求停止并最多等 4 秒，避免线程被析构。

            副作用:
                可能阻塞 GUI 线程约 4 秒（``wait(4000)`` 超时后不再等待）。
            """
            task = self.image_task
            if task is not None and task.isRunning():
                stop = getattr(task, "request_stop", None)  # ImageTask 正常没有这个接口
                if callable(stop):
                    stop()
                task.wait(4000)

    return {"ImagePage": ImagePage}
