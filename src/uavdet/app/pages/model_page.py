"""模型与参数页：选择 10 类权重、设置推理参数、加载模型并持久化设置。

职责
----
* 编辑“模型与参数”这一页的全部输入：权重路径、设备、conf、iou、max_det、imgsz；
* 把参数交给主窗口写进 ``<app_data_root>/settings.json``（由主窗口用
  :func:`uavdet.artifacts.write_json_atomic` 原子落盘，本页自己不写文件）；
* 触发模型加载，并显示加载中 / 成功 / 失败与加载器的告警。

主要控件
--------
* 权重卡片：路径输入框、【浏览…】、【最近实验 best.pt】、文件是否存在提示；
* 参数卡片（``QGroupBox``）：device、conf、iou、max_det、imgsz 五个输入；
* 动作行：【加载模型】【保存参数】【恢复默认】；
* 状态卡片：加载状态、期望的 10 个类别、加载器给出的告警；
* 底部状态行：与主窗口状态栏同步。

数据流
------
1. 进入页面 → :meth:`ModelPage.load_settings_into_controls` 把主窗口里已持久化的
   设置灌进控件；
2. 用户改参数 → 点【保存参数】→ :meth:`ModelPage.read_controls` 校验 → 主窗口
   ``update_settings`` 合并、写盘并广播；
3. 用户点【加载模型】→ 主窗口在 worker 线程里加载权重 → 结束时发
   ``model_load_finished(ok, message)`` → :meth:`ModelPage._on_load_finished`
   更新状态；加载失败时主窗口保留上一个仍然可用的模型（验收规则 C04）。

规则
----
* 有任务在跑时不允许改权重 / 切设备（由主窗口拒绝并提示先停止）；
* ``imgsz`` 必须是 32（YOLO 的 stride）的正整数倍：本页在 :meth:`read_controls`
  里就挡掉非法值，绝不把坏参数写到磁盘。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...types import CLASS_NAMES, NUM_CLASSES, UAVDetError
from ..widgets import LazyExports
from ..i18n import tr

__all__ = ["ModelPage"]

#: ``imgsz`` 下拉框的可选值（全部是 YOLO stride 32 的整数倍）。
IMGSZ_CHOICES = ("320", "416", "480", "512", "640", "800", "960", "1280")
#: ``device`` 下拉框的可选值；控件可编辑，所以也能手输 ``cuda:1`` 这类字符串。
DEVICE_CHOICES = ("cpu", "mps", "0", "cuda:0")

# 懒导出：导入本模块时不 import Qt，第一次取 ModelPage 时才由 _build() 构建类。
_lazy = LazyExports(__name__, lambda: _build()).register("ModelPage")


def __getattr__(name: str) -> Any:
    """按需构建并返回页面类（PEP 562 的模块级 ``__getattr__``）。

    参数:
        name: 请求的属性名；本模块只注册了 ``ModelPage``。

    返回:
        构建好的页面类；重复访问命中 :class:`LazyExports` 的缓存。

    异常:
        名字不在注册表里时，由 :meth:`LazyExports.resolve` 抛 ``AttributeError``。
    """
    return _lazy.resolve(name)


def _build() -> dict[str, Any]:
    """导入 Qt 并定义 :class:`ModelPage`（惰性执行一次）。

    返回:
        ``{"ModelPage": ModelPage}``，交给 :class:`LazyExports` 缓存并按名导出。

    副作用:
        首次调用时才 ``import PyQt6``；模块级 import 不会拉起 Qt。
    """
    # Qt 基础类型与控件都在函数内导入，保证“导入本模块”不等于“加载 Qt”。
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )

    class ModelPage(QWidget):
        """模型与参数页：权重路径 + 推理参数 + 加载状态。

        参数:
            main_window: 主窗口；本页通过它读写设置、触发加载、取忙闲状态。

        副作用:
            构造时读主窗口内存里的设置填控件，并连上主窗口的模型事件信号；
            不读盘、不加载模型。
        """

        def __init__(self, main_window: Any, parent: QWidget | None = None):
            """建界面、用已持久化的设置初始化控件，并订阅模型事件。

            参数:
                main_window: 主窗口引用（本页只使用、不拥有）。
                parent: Qt 父控件。

            副作用:
                会覆盖控件初值；不触发后台加载。
            """
            super().__init__(parent)
            self.main_window = main_window
            # 文件对话框的起始目录；选过一次权重后跟着权重所在目录走。
            self._last_dir = Path.cwd()
            self.setObjectName("page")  # 供 QSS 选中整页背景
            self._build_ui()
            self.load_settings_into_controls()  # 已持久化的设置 → 控件
            # 订阅主窗口的两个模型事件：加载结束的结论、状态文字变化
            main_window.model_load_finished.connect(self._on_load_finished)
            main_window.model_status_changed.connect(self._on_model_status)  # 状态变化 → 刷新告警
            self._on_busy_changed(False)  # 初始 idle：按当前权重路径决定按钮可用性

        # -- 构建 --------------------------------------------------------------
        def _build_ui(self) -> None:
            """搭建页面控件树：权重卡片 + 参数卡片 + 动作行 + 状态卡片。"""
            root = QVBoxLayout(self)
            root.setContentsMargins(16, 12, 16, 12)  # 页面四周留白
            root.setSpacing(10)  # 各卡片之间统一间距

            # ---- 权重卡片：路径输入 + 浏览 + 最近一次训练的 best.pt ----
            weights_card = QWidget()
            weights_card.setObjectName("card")
            weights_layout = QVBoxLayout(weights_card)
            weights_layout.setContentsMargins(12, 10, 12, 10)
            weights_layout.setSpacing(7)

            title = QLabel(tr('检测权重（必须是本项目训练的 10 类模型）'))
            title.setObjectName("card_title")
            weights_layout.addWidget(title)

            row = QHBoxLayout()
            row.setSpacing(8)
            self.weights_edit = QLineEdit()
            self.weights_edit.setPlaceholderText(tr('例如 outputs/formal_001/train/weights/best.pt'))
            # 每次改文字都重算“文件存在 / 不存在”提示（只做 stat，不加载）
            self.weights_edit.textChanged.connect(self._refresh_weights_hint)
            row.addWidget(self.weights_edit, 1)  # 输入框吃掉整行剩余宽度
            self.browse_button = QPushButton(tr('浏览…'))
            self.browse_button.setProperty("kind", "ghost")
            self.browse_button.clicked.connect(self._choose_weights)  # 点击 → 选权重文件
            row.addWidget(self.browse_button)
            self.recent_button = QPushButton(tr('最近实验 best.pt'))
            self.recent_button.setProperty("kind", "ghost")
            self.recent_button.clicked.connect(self.use_recent_weights)  # 自动填最近权重
            row.addWidget(self.recent_button)
            weights_layout.addLayout(row)

            self.weights_hint = QLabel("")  # 文件存在性提示行，内容由 _refresh 填
            self.weights_hint.setObjectName("hint_line")
            weights_layout.addWidget(self.weights_hint)
            root.addWidget(weights_card)

            # ---- 参数卡片：五项推理参数，取值口径与 CLI 完全一致 ----
            params_card = QGroupBox(tr('推理参数（与 CLI predict / benchmark 使用同一套取值）'))
            form = QFormLayout(params_card)
            form.setContentsMargins(14, 14, 14, 12)
            form.setHorizontalSpacing(14)
            form.setVerticalSpacing(9)

            self.device_combo = QComboBox()
            self.device_combo.setEditable(True)  # 允许手输 DEVICE_CHOICES 以外的设备
            self.device_combo.addItems(list(DEVICE_CHOICES))
            form.addRow(tr('设备 (cpu / mps / 0)'), self.device_combo)

            self.conf_spin = QDoubleSpinBox()
            self.conf_spin.setRange(0.01, 1.0)  # 置信度阈值的合理区间
            self.conf_spin.setSingleStep(0.05)
            self.conf_spin.setDecimals(2)
            self.conf_spin.setValue(0.25)  # 与 CLI 默认值一致
            form.addRow(tr('置信度阈值 conf'), self.conf_spin)

            self.iou_spin = QDoubleSpinBox()
            self.iou_spin.setRange(0.05, 1.0)  # NMS 的 IoU 阈值
            self.iou_spin.setSingleStep(0.05)
            self.iou_spin.setDecimals(2)
            self.iou_spin.setValue(0.70)  # 与 CLI 默认值一致
            form.addRow("NMS IoU", self.iou_spin)

            self.max_det_spin = QSpinBox()
            self.max_det_spin.setRange(1, 10000)  # 每张图最多保留的检测框数量
            self.max_det_spin.setValue(300)  # 与 CLI 默认值一致
            form.addRow("max_det", self.max_det_spin)

            self.imgsz_combo = QComboBox()
            self.imgsz_combo.setEditable(True)  # 允许手输其它 32 的倍数
            self.imgsz_combo.addItems(list(IMGSZ_CHOICES))
            self.imgsz_combo.setCurrentText("640")  # 与 CLI 默认值一致
            form.addRow(tr('推理尺寸 imgsz'), self.imgsz_combo)

            root.addWidget(params_card)

            # ---- 动作行：加载模型 / 保存参数 / 恢复默认 ----
            actions = QHBoxLayout()
            actions.setSpacing(9)
            self.load_button = QPushButton(tr('加载模型'))
            self.load_button.setProperty("kind", "primary")
            self.load_button.clicked.connect(self.load_model)  # 点击 → 起线程加载权重
            self.save_button = QPushButton(tr('保存参数'))
            self.save_button.setProperty("kind", "primary")
            self.save_button.clicked.connect(self.save_parameters)  # 校验后写 settings.json
            self.reset_button = QPushButton(tr('恢复默认'))
            self.reset_button.setProperty("kind", "ghost")
            self.reset_button.clicked.connect(self.reset_defaults)  # 参数退回代码默认值
            for button in (self.load_button, self.save_button, self.reset_button):
                button.setCursor(Qt.CursorShape.PointingHandCursor)  # 悬停变手型
                actions.addWidget(button)
            actions.addStretch()  # 按钮全部靠左
            root.addLayout(actions)

            # ---- 状态卡片：加载状态 + 期望类别 + 告警 ----
            status_card = QWidget()
            status_card.setObjectName("card")
            status_layout = QVBoxLayout(status_card)
            status_layout.setContentsMargins(12, 10, 12, 10)
            status_layout.setSpacing(6)
            status_title = QLabel(tr('状态'))
            status_title.setObjectName("card_title")
            status_layout.addWidget(status_title)

            self.load_state = QLabel(tr('未加载'))  # 三态：未加载 / 已加载 / 加载失败
            self.load_state.setObjectName("metric_value")
            status_layout.addWidget(self.load_state)

            # 把“期望的 10 类”写死在界面上：加载到类别数不符的权重时读者能立刻发现
            self.class_info = QLabel(tr('期望类别：{0} 类（{1}）').format(NUM_CLASSES, '、'.join(CLASS_NAMES)))
            self.class_info.setObjectName("hint_line")
            self.class_info.setWordWrap(True)
            status_layout.addWidget(self.class_info)

            self.warning_label = QLabel("")  # 加载器返回的告警，没告警时整行隐藏
            self.warning_label.setObjectName("warning_line")
            self.warning_label.setWordWrap(True)
            self.warning_label.setVisible(False)
            status_layout.addWidget(self.warning_label)

            root.addWidget(status_card)

            # 底部状态行：一句话说明当前该做什么 / 刚才发生了什么
            self.status = QLabel(tr('调整参数后可点击【保存参数】，再点击【加载模型】'))
            self.status.setObjectName("status_line")
            self.status.setWordWrap(True)
            root.addWidget(self.status)
            root.addStretch()  # 内容不贴着窗口底部拉伸

        # -- 辅助 --------------------------------------------------------------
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

        def _settings(self) -> dict[str, Any]:
            """取主窗口当前设置的一份浅拷贝（读不到时给空 dict）。"""
            return dict(getattr(self.main_window, "settings", {}) or {})

        def load_settings_into_controls(self) -> None:
            """把主窗口里已持久化的设置灌进各控件。

            副作用:
                会覆盖用户尚未保存的编辑；只在页面构建或语言重建后调用。
            """
            settings = self._settings()
            self.weights_edit.setText(str(settings.get("weights") or ""))
            self.device_combo.setCurrentText(str(settings.get("device") or "cpu"))
            try:
                self.conf_spin.setValue(float(settings.get("conf", 0.25)))
                self.iou_spin.setValue(float(settings.get("iou", 0.70)))
                self.max_det_spin.setValue(int(settings.get("max_det", 300)))
                self.imgsz_combo.setCurrentText(str(int(settings.get("imgsz", 640))))
            except (TypeError, ValueError):  # pragma: no cover - defensive
                self.reset_defaults()  # 设置里的值坏掉就整体退回默认，保证界面可用
            self._refresh_weights_hint()  # 顺带刷新“文件存在 / 不存在”提示

        def _refresh_weights_hint(self) -> None:
            """按输入框内容刷新权重提示：空 / 文件存在 / 文件不存在。

            副作用:
                只改提示标签文字；``is_file`` 仅做一次 stat，不读文件内容。
            """
            text = self.weights_edit.text().strip()
            if not text:
                self.weights_hint.setText(tr('尚未选择权重文件'))
                return
            path = Path(text).expanduser()  # 允许 ~/... 形式的路径
            if path.is_file():
                self.weights_hint.setText(tr('✔ 文件存在：{0}').format(path))
            else:
                # 这里只提示、不阻止继续操作：真正加载时才由 worker 报错
                self.weights_hint.setText(tr('⚠ 文件不存在（加载时会报错）：{0}').format(path))

        def _choose_weights(self) -> None:
            """弹文件对话框选一个权重文件，选中后回填输入框。"""
            path, _ = QFileDialog.getOpenFileName(
                self, tr('选择训练权重'), str(self._last_dir or Path.cwd()),
                tr('PyTorch 权重 (*.pt *.pth);;所有文件 (*)'),
            )
            if path:  # 用户取消时 path 为空串
                self.weights_edit.setText(path)
                self._last_dir = Path(path).parent  # 下次从同一目录开始

        def use_recent_weights(self) -> str | None:
            """用最近一个实验的 ``train/weights/best.pt`` 填输入框。

            返回:
                填进去的权重路径；没找到（或查询报错）时返回 ``None``。

            异常:
                不向外抛：:class:`UAVDetError` 会转成错误状态文字。

            副作用:
                改输入框内容与 ``_last_dir``，并更新状态行。
            """
            try:
                found = self.main_window.recent_weights()
            except UAVDetError as exc:
                self._set_status(str(exc), error=True)
                return None
            if not found:
                self._set_status(tr('没有找到任何实验的 train/weights/best.pt，请先完成训练'), error=True)
                return None
            self.weights_edit.setText(str(found))
            self._last_dir = Path(found).parent
            self._set_status(tr('已填入最近一次训练的权重：{0}').format(found))
            return str(found)

        # -- 读取与校验 --------------------------------------------------------
        def read_controls(self) -> dict[str, Any]:
            """读取并校验六个要被持久化的字段。

            返回:
                ``{"weights", "device", "imgsz", "conf", "iou", "max_det"}``；
                conf / iou 保留 4 位小数，imgsz 为整数。

            异常:
                ValueError: 用户可见的中文错误（imgsz 不是整数、或不是 32 的倍数）。
            """
            weights = self.weights_edit.text().strip()
            device = self.device_combo.currentText().strip() or "cpu"  # 空串回退 cpu
            try:
                imgsz = int(float(self.imgsz_combo.currentText().strip()))
            except (TypeError, ValueError) as exc:
                raise ValueError(tr('imgsz 不是整数：{0}').format(repr(self.imgsz_combo.currentText()))) from exc
            # YOLO 的 stride 是 32：不是倍数时推理会报错，所以在这里就拦下
            if imgsz <= 0 or imgsz % 32 != 0:
                raise ValueError(tr('imgsz 必须是 32 的正整数倍，收到 {0}').format(imgsz))
            return {
                "weights": weights,
                "device": device,
                "imgsz": imgsz,
                "conf": round(float(self.conf_spin.value()), 4),
                "iou": round(float(self.iou_spin.value()), 4),
                "max_det": int(self.max_det_spin.value()),
            }

        # -- 动作 --------------------------------------------------------------
        def save_parameters(self) -> bool:
            """校验当前控件值并交给主窗口持久化到 ``settings.json``。

            返回:
                True 表示已写盘；False 表示校验失败或写盘失败。

            副作用:
                由主窗口完成：合并白名单键、原子写文件、广播 ``settings_changed``。
            """
            try:
                values = self.read_controls()
            except ValueError as exc:
                self._set_status(str(exc), error=True)
                return False
            ok, message = self.main_window.update_settings(values)
            self._set_status(message, error=not ok)
            return ok

        def load_model(self) -> bool:
            """请求主窗口在 worker 线程里加载当前权重。

            返回:
                True 表示加载任务已受理；False 表示参数非法、权重为空或被主窗口拒绝。

            副作用:
                会先校验控件、再交给主窗口起线程；本页随后禁用【加载模型】，
                等 ``model_load_finished`` 信号回来再恢复。
            """
            try:
                values = self.read_controls()
            except ValueError as exc:
                self._set_status(str(exc), error=True)
                return False
            if not values["weights"]:
                self._set_status(tr('请先填写或选择训练权重路径'), error=True)
                return False
            ok, message = self.main_window.load_model(values["weights"], values["device"])
            self._set_status(message, error=not ok)
            if ok:
                self.load_button.setEnabled(False)  # 防重复点击：等加载结束再恢复
            return ok

        def reset_defaults(self) -> None:
            """把五个参数恢复成代码默认值（不动权重路径）。"""
            self.conf_spin.setValue(0.25)
            self.iou_spin.setValue(0.70)
            self.max_det_spin.setValue(300)
            self.imgsz_combo.setCurrentText("640")
            self.device_combo.setCurrentText("cpu")
            self._set_status(tr('已恢复默认参数（点击【保存参数】后生效）'))

        # -- 主窗口信号 --------------------------------------------------------
        def _on_load_finished(self, ok: bool, message: str) -> None:
            """模型加载结束（成功或失败）时刷新状态卡片。

            参数:
                ok: 加载是否成功；失败时主窗口保留上一个仍可用的模型。
                message: 给用户看的结果说明（已翻译）。
            """
            self.load_button.setEnabled(not self.main_window.is_busy())
            if ok:
                self.load_state.setText(tr('已加载'))
                self._set_status(message)
            else:
                # 失败文案要区分“此前有过可用模型”和“从来没加载成功”
                self.load_state.setText(tr('加载失败（保留上一个有效模型）')
                                        if self.main_window.has_model() else tr('未加载'))
                self._set_status(message, error=True)

        def _on_model_status(self, text: str) -> None:
            """主窗口模型状态变化时，同步“已加载”标记与加载器告警。

            参数:
                text: 主窗口给出的状态文字；本页不直接显示它（状态行由各动作自己写），
                    只用它作为“状态可能变了”的通知来刷新告警。
            """
            if self.main_window.has_model():
                self.load_state.setText(tr('已加载'))
            self.warning_label.setVisible(False)  # 先收起旧告警
            warnings = list(getattr(self.main_window.session, "warnings", []) or [])
            if warnings:
                self.warning_label.setText(tr('提示：') + "；".join(warnings))
                self.warning_label.setVisible(True)  # 有新告警才显示这一行

        def _on_busy_changed(self, busy: bool) -> None:
            """按忙闲状态启用 / 禁用会改模型配置的控件。

            参数:
                busy: 是否有后台任务在跑；忙时不允许换权重或浏览文件。
            """
            # 没填权重路径时“加载模型”始终不可用
            self.load_button.setEnabled(not busy and bool(self.weights_edit.text().strip()))
            self.browse_button.setEnabled(not busy)
            self.recent_button.setEnabled(not busy)

        def on_busy_changed(self, busy: bool) -> None:
            """主窗口忙闲变化的对外回调（转调内部实现）。"""
            self._on_busy_changed(busy)

        def on_shutdown(self) -> None:
            """关闭 / 重建界面前调用：本页无需释放任何资源。

            模型会话由主窗口持有并负责关闭，所以这里直接返回。
            """
            return None

    return {"ModelPage": ModelPage}
