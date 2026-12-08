"""主窗口：四页导航、任务状态、模型切换与关闭协调。

职责
----
* 持有唯一的 :class:`~uavdet.app.workers.DetectorSession`（模型活在 worker 线程
  里，GUI 线程绝不直接调用 ``predict``）；
* 保证同一时刻只有一个后台任务；成功、失败、用户停止这三条路径都必须把界面
  恢复成 idle；
* 任务运行期间拒绝切换模型（不去和正在跑的线程抢模型），加载失败时保留上一个
  仍然有效的模型；
* 通过 :func:`uavdet.artifacts.write_json_atomic` 把推理设置持久化到
  ``<app_data_root>/settings.json``。

输入
----
构造参数：``config_path``（项目 YAML）、``settings_path`` / ``settings``（本地
设置及其覆盖值）、``detector_factory``（测试注入用的检测器工厂）。

输出
----
一个可显示的 ``QMainWindow``；对外可连接的信号：``model_status_changed``、
``model_load_finished``、``settings_changed``、``task_state_changed``。

关键概念
--------
* **单任务**：``_active_task`` 非空即表示忙；:meth:`MainWindow.acquire_task`
  是唯一的“占用入口”，其余页面都通过它拿执行权。
* **会话（DetectorSession）**：真正持有 torch 模型的对象；``_pending_session``
  表示“正在加载、还没替换上去”的那一个，加载失败时用它来收尾关闭。
* **页面状态搬运**：切语言需要重建页面，重建前 ``capture_state``、重建后
  ``restore_state``，把已加载模型、当前图片、选中 run 等搬过去。
* **延迟导入**：本模块导入时绝不 import Qt，``MainWindow`` 由 ``_build()`` 在
  第一次访问时才定义（见模块底部的 ``__getattr__`` 机制）。

与其他模块的关系
----------------
* :mod:`uavdet.app.workers`：检测器会话、加载任务、运行时预热；
* :mod:`uavdet.app.pages`：四个页面，各自负责自己的控件与状态捕获/恢复；
* :mod:`uavdet.app.i18n`：语言状态与 ``tr()`` 翻译；
* :mod:`uavdet.config` / :mod:`uavdet.artifacts`：配置解析、run 目录与原子写盘。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

from ..artifacts import now_iso, read_json, write_json_atomic
from ..config import DEFAULTS, ConfigError, default_config_path, load_config
from ..types import InferenceOptions
from .widgets import LazyExports, load_stylesheet
from .workers import DetectorSession
from . import i18n
from .i18n import tr

__all__ = [
    "MainWindow",
    "NAV_ITEMS",
    "PAGE_META",
    "SETTINGS_FILENAME",
    "SETTINGS_KEYS",
    "SETTINGS_SCHEMA",
    "default_settings",
    "load_settings",
    "save_settings",
    "resolve_config",
]

# 设置文件名（放在 app_data_root 下）与它的模式版本号，便于将来迁移旧文件。
SETTINGS_FILENAME = "settings.json"
SETTINGS_SCHEMA = 1
#: 允许被持久化的键白名单；页面提交的其它键会被 update_settings 直接忽略。
SETTINGS_KEYS: tuple[str, ...] = ("weights", "device", "imgsz", "conf", "iou", "max_det",
                                  "language")

#: 侧边栏导航项：(图标, 文案, 页面键)；页面键同时用于 PAGE_META 与 page_for。
NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("🖼️", "图片检测", "image"),
    ("🎬", "视频与摄像头", "stream"),
    ("⚙️", "模型与参数", "model"),
    ("📊", "实验结果", "results"),
)

#: 每个页面在标题栏显示的 (标题, 副标题)，都过 tr() 以支持中英切换。
PAGE_META: dict[str, tuple[str, str]] = {
    "image": ("图片检测", "选择单张图片，加载 10 类模型检测并导出标注图 / CSV"),
    "stream": ("视频与摄像头", "视频文件或摄像头逐帧检测；停止与关闭都会释放采集资源"),
    "model": ("模型与参数", "选择训练权重，设置 conf / iou / max_det / imgsz / device 并保存"),
    "results": ("实验结果", "读取 run 目录：阶段状态、验证指标、已保存图表与缺失产物提示"),
}

#: 硬关闭后仍然活着的线程会留在这里被引用：Python 绝不释放仍在运行的
#: ``QThread``（释放会导致进程 abort），所以宁可让它们多活一会儿。
_LINGERING_THREADS: list[Any] = []


# ---------------------------------------------------------------------------
# 设置文件（JSON，原子写）
# ---------------------------------------------------------------------------
def default_settings(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """构造一套代码内建的默认设置，并用配置的 ``predict`` 段做种子。

    参数:
        config: 已加载的项目配置；缺省或为空时只用硬编码默认值。

    返回:
        含 ``schema`` 与全部 ``SETTINGS_KEYS`` 的字典；首次启动时写入磁盘的内容
        就是它。

    副作用:
        无（纯计算）。
    """
    predict = dict((config or {}).get("predict") or {})
    return {
        "schema": SETTINGS_SCHEMA,
        # weights 默认为空串：界面启动时提示用户去“模型与参数”页选权重。
        "weights": "",
        "device": str(predict.get("device", "cpu")),
        "imgsz": int(predict.get("imgsz", 640)),
        "conf": float(predict.get("conf", 0.25)),
        "iou": float(predict.get("iou", 0.70)),
        "max_det": int(predict.get("max_det", 300)),
        "language": i18n.DEFAULT_LANGUAGE,
    }


def _coerce_settings(raw: Any, defaults: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """把任意来源的设置 dict 逐项校验成合法值，非法项回退并产生一条警告。

    参数:
        raw: 待校验的映射（来自 JSON 文件、或调用方显式传入）。
        defaults: 回退基准（通常来自 :func:`default_settings`）。

    返回:
        ``(settings, warnings)``：前者一定是完整合法的设置字典，后者是给界面显示
        的中文提示（空列表表示完全没问题）。

    副作用:
        无。注意这里不写盘、不弹窗，只做值域检查。
    """
    settings = dict(defaults)
    warnings: list[str] = []
    if not isinstance(raw, Mapping):
        # 顶层都不是对象（比如被写成列表）：整份丢弃，直接用默认值。
        return settings, [tr('settings.json 不是 JSON 对象，已使用默认参数')]
    # 1) 字符串项：weights / device；非字符串一律忽略，保留默认。
    for key in ("weights", "device"):
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            settings[key] = value.strip()
        else:
            warnings.append(tr('settings.json 的 {0} 不是字符串，已忽略').format(key))
    # 2) 整数项：imgsz / max_det，另外还要满足各自的语义约束。
    for key in ("imgsz", "max_det"):
        value = raw.get(key)
        if value is None:
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            warnings.append(tr('settings.json 的 {0} 不是整数，已忽略').format(key))
            continue
        # imgsz 必须是 32 的正倍数：YOLO 的下采样总步长是 32，否则会在内部改动尺寸。
        if key == "imgsz" and (parsed <= 0 or parsed % 32 != 0):
            warnings.append(tr('settings.json 的 imgsz={0} 不是 32 的倍数，已忽略').format(parsed))
            continue
        # max_det 至少 1：0 会让推理直接不返回任何框。
        if key == "max_det" and parsed < 1:
            warnings.append(tr('settings.json 的 max_det={0} 小于 1，已忽略').format(parsed))
            continue
        settings[key] = parsed
    # 3) 浮点项：conf / iou；范围留给下面的 InferenceOptions 统一校验。
    for key in ("conf", "iou"):
        value = raw.get(key)
        if value is None:
            continue
        try:
            settings[key] = float(value)
        except (TypeError, ValueError):
            warnings.append(tr('settings.json 的 {0} 不是数字，已忽略').format(key))
    # 4) 语言：必须是 i18n 支持的代码，否则保持当前默认语言。
    language = raw.get("language")
    if language is not None:
        if isinstance(language, str) and i18n.is_supported(language.strip()):
            settings["language"] = language.strip()
        else:
            warnings.append(tr('settings.json 的 {0} 不是受支持的语言，已忽略').format("language"))
    # 5) 最后让 InferenceOptions 做一次交叉校验（如 0<=conf<=1），失败就整套回默认。
    try:
        InferenceOptions(imgsz=settings["imgsz"], conf=settings["conf"],
                         iou=settings["iou"], max_det=settings["max_det"],
                         device=str(settings["device"] or "cpu"))
    except ValueError as exc:
        warnings.append(tr('settings.json 参数非法（{0}），已使用默认参数').format(exc))
        settings = dict(defaults)
    return settings, warnings


def load_settings(path: str | Path, config: Mapping[str, Any] | None = None
                  ) -> tuple[dict[str, Any], list[str]]:
    """读取 ``settings.json``，返回 ``(settings, warnings)``，永不抛异常。

    参数:
        path: 设置文件路径（通常 ``<app_data_root>/settings.json``）。
        config: 项目配置，用于提供默认值。

    返回:
        ``(settings, warnings)``；文件不存在时是默认值 + 空警告。

    副作用:
        只读文件。读失败（权限/JSON 坏）也降级成默认值，不打断界面启动。
    """
    defaults = default_settings(config)
    target = Path(path)
    # 首次运行没有文件：静悄悄用默认值即可（不算警告）。
    if not target.is_file():
        return defaults, []
    try:
        raw = read_json(target)
    except (ValueError, OSError) as exc:
        # 坏文件不能挡住启动：提示一句，然后照默认值跑。
        return defaults, [tr('无法读取设置 {0}（{1}）；已使用默认参数').format(target, exc)]
    return _coerce_settings(raw, defaults)


def save_settings(path: str | Path, settings: Mapping[str, Any]) -> Path:
    """把（已校验过的）设置原子地写回磁盘。

    参数:
        path: 目标文件路径。
        settings: 设置映射；不在 ``SETTINGS_KEYS`` 白名单里的键会被丢掉。

    返回:
        实际写入的路径（原子写返回目标路径）。

    副作用:
        写 ``settings.json``（先写临时文件再替换，避免半截文件）；
        顺便盖一个 ``updated_at`` 时间戳便于排障。
    """
    # 只持久化白名单里的键，防止内部字段（如 run 列表）被写进用户设置。
    payload = {key: settings[key] for key in SETTINGS_KEYS if key in settings}
    payload["schema"] = SETTINGS_SCHEMA
    payload["updated_at"] = now_iso()
    return write_json_atomic(Path(path), payload)


def resolve_config(config_path: str | Path | None) -> tuple[dict[str, Any], list[str]]:
    """加载项目配置；失败时退回代码默认值并给出警告。

    参数:
        config_path: 显式配置路径；``None`` 表示自动查找 ``configs/project.yaml``。

    返回:
        ``(config, warnings)``。降级路径下 ``config`` 是把 ``DEFAULTS`` 深拷贝后
        把相对路径按当前目录补成绝对路径的版本，且 ``meta.config_path`` 为 ``None``。

    副作用:
        只读文件系统（找配置、读 YAML）。不写盘。
    """
    warnings: list[str] = []
    path: Path | None = Path(config_path) if config_path else None
    if path is None:
        try:
            path = default_config_path()
        except ConfigError:
            # 连默认位置都定位不到：按“没有配置”处理，走下面的代码默认值分支。
            path = None
    if path is not None:
        try:
            return load_config(path), warnings
        except ConfigError as exc:
            warnings.append(tr('配置文件无法加载（{0}）；界面使用代码默认值').format(exc))

    # 降级分支：深拷贝 DEFAULTS，避免把全局默认值改脏（多个窗口会共用它）。
    config = copy.deepcopy(DEFAULTS)
    root = Path.cwd()
    config["project"]["root"] = str(root)
    # DEFAULTS 里的路径都是相对路径；没有配置文件时以当前工作目录为基准展开。
    for key in ("output_root", "workspace_root", "app_data_root"):
        config["project"][key] = str(root / config["project"][key])
    config["data"]["root"] = str(root / config["data"]["root"])
    config["train"]["init_weights"] = str(root / config["train"]["init_weights"])
    # 伪造一份 meta，让下游代码可以无条件读 meta.* 字段。
    config["meta"] = {"config_path": None, "config_chain": [], "loaded_at": now_iso(),
                      "schema": 1}
    if not warnings:
        warnings.append(tr('未找到 configs/project.yaml，界面使用代码默认值（相对当前目录）'))
    return config, warnings


# ---------------------------------------------------------------------------
# 窗口（延迟构建：导入本模块绝不能导入 Qt）
# ---------------------------------------------------------------------------
# 把 MainWindow 的“定义”推迟到第一次访问：LazyExports 负责 import Qt 并调用 _build()。
_lazy = LazyExports(__name__, lambda: _build()).register("MainWindow")


def __getattr__(name: str) -> Any:
    """模块级懒加载钩子：``from uavdet.app.main_window import MainWindow`` 时才建类。

    参数:
        name: 被访问的模块属性名。

    返回:
        由 :data:`_lazy` 解析出的对象；未注册的名字由 LazyExports 抛 AttributeError。
    """
    return _lazy.resolve(name)


def _build() -> dict[str, Any]:
    """导入 Qt 并定义 :class:`MainWindow`，只执行一次（由延迟加载机制调用）。

    返回:
        ``{"MainWindow": <类对象>}``，供 LazyExports 注册到模块命名空间。

    副作用:
        首次导入 PyQt6 控件与 :mod:`uavdet.app.workers`；
        此后该模块的类定义就被缓存复用。
    """
    from PyQt6.QtCore import Qt, pyqtSignal
    from PyQt6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )

    from . import workers

    class MainWindow(QMainWindow):
        """侧边栏 + 页面栈 + 状态栏；全应用唯一的任务协调者。

        所有页面都通过 :meth:`acquire_task` 争用执行权，通过 :meth:`set_status`
        报告结果；模型生命周期只由本类管理。
        """

        # -- 信号（Slots/信号）定义：页面把这些信号连到自己的刷新槽上 --
        # 模型状态文案变化（成功/失败都发，附带可读摘要）。
        model_status_changed = pyqtSignal(str)
        # 一次模型加载结束：``(成功与否, 消息)``；失败时旧模型仍可使用。
        model_load_finished = pyqtSignal(bool, str)
        # 设置被写盘后广播完整设置字典（object 以容纳任意 dict）。
        settings_changed = pyqtSignal(object)
        # 忙闲状态变化：``(是否忙, 消息)``，页面据此禁用/启用按钮。
        task_state_changed = pyqtSignal(bool, str)

        def __init__(self, config_path: str | Path | None = None,
                     detector_factory: Any = None, settings: Mapping[str, Any] | None = None,
                     settings_path: str | Path | None = None, parent: Any = None):
            """构造主窗口：解析配置、加载设置、建界面，并把状态复位到 idle。

            参数:
                config_path: 项目 YAML 路径；``None`` 表示自动查找/使用默认值。
                detector_factory: 检测器工厂（测试注入用）；缺省用 workers 里的实现。
                settings: 显式设置（会走 _coerce_settings 校验），优先于 settings_path。
                settings_path: 设置文件路径；缺省 ``<app_data_root>/settings.json``。
                parent: Qt 父对象，通常为 ``None``。

            副作用:
                读配置与设置文件；切换全局语言；写窗口标题/尺寸；建全部页面并做
                首次导航；把启动警告显示在状态栏。
            """
            super().__init__(parent)
            self.config, self.config_warnings = resolve_config(config_path)
            # 注入点：测试用假工厂替换真实 Ultralytics 检测器，因此必须早于页面创建。
            self.detector_factory = detector_factory or workers.default_detector_factory
            self.app_data_root = Path(self.config["project"]["app_data_root"])
            # 设置路径可被命令行 --settings 覆盖，否则跟随配置里的 app_data_root。
            self.settings_path = (Path(settings_path) if settings_path
                                  else self.app_data_root / SETTINGS_FILENAME)

            if settings is None:
                # 常规路径：从磁盘读，坏值降级并记录警告。
                self.settings, self.settings_warnings = load_settings(
                    self.settings_path, self.config)
            else:
                # 显式传入的设置也要过同一套校验，避免测试与真实路径行为不一致。
                self.settings, self.settings_warnings = _coerce_settings(
                    dict(settings), default_settings(self.config))

            # ---- 运行时状态：会话/任务/忙闲/页面 ----
            self.session: DetectorSession | None = None  # 当前生效的模型会话
            self._pending_session: DetectorSession | None = None  # 正在加载的会话
            self._active_task: Any = None  # 正在运行的后台任务（同一时刻至多一个）
            self._model_task: Any = None  # 最近一次模型加载任务（仅用于保持引用）
            self._busy = False
            self._pages_built = False  # 页面是否已创建（重建期间为 False）
            self._shutdown_done = False  # 关闭流程幂等标记
            self._nav_buttons: dict[str, QPushButton] = {}  # 页面键 → 侧边栏按钮
            self._current_page = "image"  # 当前页面键，重建/恢复时用

            # 语言必须在建控件前生效，否则第一屏文案会是旧语言。
            i18n.set_language(str(self.settings.get("language") or i18n.DEFAULT_LANGUAGE))
            self.setWindowTitle(tr('无人机航拍小目标检测系统 · uavdet'))
            self.setMinimumSize(1180, 720)
            self.resize(1400, 880)
            self._apply_style()
            self._build_ui()
            # 建完立刻导航一次，保证标题、按钮选中态、页面栈三者一致。
            self._navigate_to("image")
            self._update_model_badge()
            self._report_startup_warnings()

        # -- 构建 --------------------------------------------------------------
        def _apply_style(self) -> None:
            """套用全局 QSS 样式表（缺样式文件时保持 Qt 默认外观）。

            返回:
                None。

            副作用:
                设置窗口级 styleSheet。
            """
            stylesheet = load_stylesheet()
            if stylesheet:
                self.setStyleSheet(stylesheet)

        def _build_ui(self) -> None:
            """搭建中央控件：侧边栏 +（页头 + 页面栈）+ 状态栏，并创建四个页面。

            返回:
                None。

            副作用:
                替换 ``centralWidget``、创建页面对象并写入 ``self.stack``；
                状态栏控件必须先于页面创建（页面构建时可能就要报告状态）。
            """
            self.setWindowTitle(tr('无人机航拍小目标检测系统 · uavdet'))
            central = QWidget()
            central.setObjectName("root")  # 供 QSS 选择器命中
            self.setCentralWidget(central)
            root = QHBoxLayout(central)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(0)
            root.addWidget(self._build_sidebar())

            content = QWidget()
            content_layout = QVBoxLayout(content)
            content_layout.setContentsMargins(0, 0, 0, 0)
            content_layout.setSpacing(0)
            content_layout.addWidget(self._build_header())

            # 页面栈：一次只显示一个页面，切换由 _navigate_to 完成。
            self.stack = QStackedWidget()
            content_layout.addWidget(self.stack, 1)  # stretch=1：占满剩余高度
            root.addWidget(content, 1)

            # 状态栏控件先建：页面在构造期间就可能调用 set_status。
            status = self.statusBar()
            self.status_line = QLabel(tr('就绪'))
            self.status_line.setObjectName("status_line")
            self.task_state = QLabel(tr('● 就绪'))  # 右侧常驻的忙闲指示
            self.task_state.setObjectName("task_state")
            status.addWidget(self.status_line, 1)  # 左侧占满，挤压右侧指示
            status.addPermanentWidget(self.task_state)

            # 页面模块在函数内导入：它们内部依赖 Qt，必须等 _build 被调用后才行。
            from .pages.image_page import ImagePage
            from .pages.model_page import ModelPage
            from .pages.results_page import ResultsPage
            from .pages.stream_page import StreamPage

            # 四个页面都把主窗口当 parent/协调器传进去，共享会话与状态。
            self.image_page = ImagePage(self)
            self.stream_page = StreamPage(self)
            self.model_page = ModelPage(self)
            self.results_page = ResultsPage(self)
            self._pages_built = True  # 从这里开始 pages() 才返回真实页面
            for page in self.pages():
                self.stack.addWidget(page)
            # 收尾：把忙闲状态、状态栏文案统一成 idle，避免构造期的残留。
            self.set_busy(False, tr('就绪'))

        def _build_sidebar(self) -> QWidget:
            """构建左侧导航栏（logo、导航按钮、页脚）。

            返回:
                配置好布局与样式对象名的 ``QWidget``。

            副作用:
                为每个导航项创建按钮，把 ``clicked`` 连到
                :meth:`_navigate_to`，并记录到 ``self._nav_buttons``。
            """
            sidebar = QWidget()
            sidebar.setObjectName("sidebar")
            sidebar.setFixedWidth(208)  # 固定宽度，避免窗口缩放时导航栏抖动
            layout = QVBoxLayout(sidebar)
            layout.setContentsMargins(0, 16, 0, 10)
            layout.setSpacing(0)

            icon = QLabel("🛸")
            icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            icon.setStyleSheet("font-size:34px;background:transparent;")
            layout.addWidget(icon)

            title = QLabel(tr('无人机目标检测'))
            title.setObjectName("sidebar_logo_title")
            layout.addWidget(title)
            subtitle = QLabel("UAV Small Object Detection")
            subtitle.setObjectName("sidebar_logo_sub")
            layout.addWidget(subtitle)

            divider = QFrame()
            divider.setObjectName("sidebar_divider")
            divider.setFrameShape(QFrame.Shape.HLine)
            layout.addWidget(divider)

            section = QLabel(tr('功 能 导 航'))
            section.setObjectName("sidebar_section")
            layout.addWidget(section)

            for icon_text, label, key in NAV_ITEMS:
                # "&" 在 QPushButton 文本里表示快捷键前缀，这里转义成字面量 &。
                button = QPushButton(f"{icon_text}  {tr(label)}".replace("&", "&&"))
                button.setObjectName("nav_btn")
                button.setCheckable(True)  # 选中态由 _navigate_to 统一设置
                button.setCursor(Qt.CursorShape.PointingHandCursor)
                # 默认参数 k=key 把循环变量绑定进 lambda，避免闭包捕获到最后一个值。
                button.clicked.connect(lambda checked=False, k=key: self._navigate_to(k))
                layout.addWidget(button)
                self._nav_buttons[key] = button

            layout.addStretch()  # 把下面的页脚推到最底部

            footer = QLabel(tr('VisDrone2019-DET · 10 类\n键盘/鼠标操作 · 离屏可测'))
            footer.setObjectName("sidebar_footer")
            layout.addWidget(footer)
            return sidebar

        def _build_header(self) -> QWidget:
            """构建顶部页头：页面标题/副标题、语言切换按钮、模型徽标。

            返回:
                页头 ``QWidget``。

            副作用:
                把语言按钮的 ``clicked`` 连到 :meth:`toggle_language`；
                保存 ``page_title`` / ``page_subtitle`` / ``model_badge`` 等控件引用。
            """
            header = QWidget()
            header.setObjectName("page_header")
            layout = QHBoxLayout(header)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(8)

            text_column = QVBoxLayout()
            text_column.setContentsMargins(0, 0, 0, 0)
            text_column.setSpacing(0)
            self.page_title = QLabel(tr('图片检测'))
            self.page_title.setObjectName("page_title")
            self.page_subtitle = QLabel("")  # 内容由 _navigate_to 按页面填写
            self.page_subtitle.setObjectName("page_subtitle")
            text_column.addWidget(self.page_title)
            text_column.addWidget(self.page_subtitle)
            layout.addLayout(text_column)
            layout.addStretch()  # 按钮与徽标右对齐

            # 语言按钮：显示“目标语言”的名字（方便点击后再切回来）。
            self.language_button = QPushButton(i18n.LANGUAGE_LABELS[i18n.next_language()])
            self.language_button.setObjectName("language_button")
            self.language_button.setToolTip("Switch UI language / 切换界面语言")
            self.language_button.setCursor(Qt.CursorShape.PointingHandCursor)
            # 槽：toggle_language 会重建所有页面并恢复状态。
            self.language_button.clicked.connect(self.toggle_language)
            layout.addWidget(self.language_button)

            # 模型徽标：显示“模型：未加载 / 模型：xxx · cuda:0”。
            self.model_badge = QLabel(tr('模型：未加载'))
            self.model_badge.setObjectName("model_badge")
            layout.addWidget(self.model_badge)
            return header

        # -- 语言切换 ----------------------------------------------------------
        def toggle_language(self) -> tuple[bool, str]:
            """在中文与英文之间切换整个界面。

            做法是“用另一种语言重建页面”，而不是给每个 label 存两份文案；重建前
            先捕获页面状态，重建后恢复，所以已加载模型、当前图片、选中的 run 都
            不会丢。任务运行期间拒绝切换（绝不在运行中销毁线程）。

            返回:
                ``(是否切换成功, 目标语言代码)``；被拒绝时返回 ``(False, "")`` 或
                ``(False, 提示文案)``。

            副作用:
                改全局语言（``i18n.set_language``）、重建全部控件、写
                ``settings.json``（通过 :meth:`update_settings`）、更新状态栏。
            """
            if not self._pages_built:
                # 重建过程中（_pages_built=False）不能再次进入，否则会递归重建。
                return False, ""
            if self.is_busy():
                # 运行中切换会销毁正在用的线程/控件，直接拒绝并说明原因。
                message = tr('当前有任务在运行：请先停止（或等待结束）后再切换语言')
                self.set_status(message, error=True)
                return False, message
            target = i18n.next_language(str(self.settings.get("language")
                                            or i18n.get_language()))
            # 顺序很关键：先抓状态 → 切语言 → 重建 → 恢复状态 → 持久化。
            state = self._capture_page_state()
            i18n.set_language(target)
            self.settings["language"] = target
            self._rebuild_ui()
            self._restore_page_state(state)
            ok, message = self.update_settings({"language": target})
            if not ok:
                # 写盘失败不影响本次显示（界面已经是新语言），只提示一下。
                self.set_status(message, error=True)
            else:
                self.set_status(tr('就绪'))
            return True, target

        def _capture_page_state(self) -> dict[str, Any]:
            """收集四个页面各自的“可搬运状态”。

            返回:
                ``{"page": 当前页面键, "image"/"stream"/"model"/"results": 各页
                capture_state() 的返回值}``。某页没有该方法或抛异常时记为 ``{}``。

            副作用:
                调用各页的 ``capture_state``（约定为只读，不应改状态）。
            """
            state: dict[str, Any] = {"page": self._current_page}
            for key, page in (("image", self.image_page), ("stream", self.stream_page),
                              ("model", self.model_page), ("results", self.results_page)):
                capture = getattr(page, "capture_state", None)
                if callable(capture):
                    try:
                        state[key] = capture()
                    except Exception:  # noqa: BLE001 - 重建绝不能因为取状态而失败
                        state[key] = {}
            return state

        def _restore_page_state(self, state: Mapping[str, Any]) -> None:
            """把 :meth:`_capture_page_state` 收集的状态灌回重建后的页面。

            参数:
                state: ``_capture_page_state`` 的返回值。

            返回:
                None。

            副作用:
                调用各页 ``restore_state``；恢复到捕获时的页面；刷新模型徽标。
                单页恢复失败只提示、不中断整个流程。
            """
            for key, page in (("image", self.image_page), ("stream", self.stream_page),
                              ("model", self.model_page), ("results", self.results_page)):
                restore = getattr(page, "restore_state", None)
                if callable(restore):
                    try:
                        restore(dict(state.get(key) or {}))
                    except Exception as exc:  # noqa: BLE001 - 恢复失败也不该打断切换
                        self.set_status(tr('无法恢复页面状态: {0}').format(exc), error=True)
            page_key = str(state.get("page") or "image")
            if page_key in ("image", "stream", "model", "results"):
                self._navigate_to(page_key)
            self._update_model_badge()

        def _rebuild_ui(self) -> None:
            """销毁旧界面并按当前语言重建（语言切换专用）。

            返回:
                None。

            副作用:
                调用各页 ``on_shutdown`` 释放资源；删除状态栏旧控件、替换
                centralWidget 并 ``deleteLater`` 旧控件；最后重新导航并刷新徽标。
            """
            for page in self.pages():
                shutdown = getattr(page, "on_shutdown", None)
                if callable(shutdown):
                    try:
                        shutdown()
                    except Exception:  # noqa: BLE001
                        pass
            # 先标记未建成，避免重建期间有任何路径把半成品页面当成可用页面。
            self._pages_built = False
            status = self.statusBar()
            for widget in (getattr(self, "status_line", None),
                           getattr(self, "task_state", None)):
                if widget is not None:
                    try:
                        # 状态栏是窗口级对象，重建中央控件不会自动清掉它。
                        status.removeWidget(widget)
                    except Exception:  # noqa: BLE001 - 老版本 Qt 的行为差异
                        pass
            old = self.centralWidget()
            self.setCentralWidget(None)  # 先摘掉，再把新的装上去
            self._build_ui()
            if old is not None:
                old.deleteLater()  # 交给事件循环回收，避免立即析构时崩溃
            self._navigate_to(str(self._current_page or "image"))
            self._update_model_badge()

        # -- 导航 --------------------------------------------------------------
        def pages(self) -> tuple[Any, ...]:
            """返回四个页面对象（顺序与页面栈一致）。

            返回:
                已建成时是 ``(image, stream, model, results)``；重建期间返回空元组，
                调用方必须能容忍空序列。
            """
            if not self._pages_built:
                return ()
            return (self.image_page, self.stream_page, self.model_page, self.results_page)

        def page_for(self, key: str) -> Any:
            """按页面键取页面对象。

            参数:
                key: ``image`` / ``stream`` / ``model`` / ``results``。

            返回:
                页面对象；键未知或页面未建时返回 ``None``（用 ``getattr`` 兜底）。
            """
            mapping = {
                "image": "image_page", "stream": "stream_page",
                "model": "model_page", "results": "results_page",
            }
            return getattr(self, mapping[key], None)

        def _navigate_to(self, key: str) -> None:
            """切换到指定页面：更新按钮选中态、页面栈与页头标题。

            参数:
                key: 目标页面键；非法键或页面缺失时静默返回（不抛异常）。

            返回:
                None。

            副作用:
                更新 ``_current_page``、导航按钮的 checked 状态、页面栈当前控件与
                页头两行文字。
            """
            page = self.page_for(key)
            if page is None or key not in PAGE_META:
                return
            self._current_page = key
            for name, button in self._nav_buttons.items():
                # 手写互斥：一次只允许一个导航按钮处于选中态。
                button.setChecked(name == key)
            self.stack.setCurrentWidget(page)
            title, subtitle = PAGE_META[key]
            # 文案存的是中文原文，显示时才翻译，保证切换语言能实时生效。
            title, subtitle = tr(title), tr(subtitle)
            self.page_title.setText(title)
            self.page_subtitle.setText(subtitle)

        @property
        def current_page(self) -> str:
            """当前页面键（只读属性，供外部/测试查询）。"""
            return self._current_page

        # -- 共享状态 ----------------------------------------------------------
        def inference_options(self) -> InferenceOptions:
            """把当前设置翻译成推理参数对象。

            返回:
                :class:`~uavdet.types.InferenceOptions`；设置缺键或值非法时退回
                “只用 device 的默认参数”，保证推理调用永远能拿到一个对象。

            副作用:
                无（不写盘、不改 ``self.settings``）。
            """
            settings = self.settings
            try:
                return InferenceOptions(
                    imgsz=int(settings["imgsz"]),
                    conf=float(settings["conf"]),
                    iou=float(settings["iou"]),
                    max_det=int(settings["max_det"]),
                    device=str(settings.get("device") or "cpu"),
                )
            except (KeyError, TypeError, ValueError):
                return InferenceOptions(device=str(settings.get("device") or "cpu"))

        def has_model(self) -> bool:
            """是否已经有一个加载成功的模型会话。

            返回:
                ``True`` 表示可以推理；``False`` 时页面应提示先加载权重。
            """
            return self.session is not None and bool(self.session.loaded)

        def is_busy(self) -> bool:
            """当前是否有后台任务在跑（决定是否允许切换语言/模型等操作）。"""
            return bool(self._busy)

        def set_status(self, message: str, error: bool = False) -> None:
            """更新状态栏左侧文字，并用 ``error`` 属性驱动样式。

            参数:
                message: 要显示的文本（调用方已翻译）。
                error: ``True`` 时 QSS 会用错误色显示。

            返回:
                None。

            副作用:
                改 label 文本与动态属性；``unpolish/polish`` 让 QSS 立即重算样式。
            """
            line = getattr(self, "status_line", None)
            if line is None:
                # 状态栏还没建好（例如构造早期）：直接丢弃这条消息。
                return
            line.setText(str(message))
            line.setProperty("error", "true" if error else "false")
            style = line.style()
            style.unpolish(line)
            style.polish(line)

        def set_busy(self, busy: bool, message: str = "") -> None:
            """设置全局忙闲状态并通知所有页面。

            参数:
                busy: ``True`` 表示有任务在运行。
                message: 随 ``task_state_changed`` 一起发出的说明，可为空。

            返回:
                None。

            副作用:
                更新右下角指示与样式、调用每页的 ``on_busy_changed`` 钩子、
                发出 ``task_state_changed`` 信号。
            """
            self._busy = bool(busy)
            task_state = getattr(self, "task_state", None)
            if task_state is not None:
                task_state.setText(tr('● 任务运行中') if busy else tr('● 就绪'))
                task_state.setProperty("busy", "true" if busy else "false")
                style = task_state.style()
                style.unpolish(task_state)
                style.polish(task_state)
            for page in self.pages():
                hook = getattr(page, "on_busy_changed", None)
                if callable(hook):
                    hook(self._busy)  # 各页据此禁用/恢复自己的按钮
            self.task_state_changed.emit(self._busy, str(message))

        # -- 任务协调 ----------------------------------------------------------
        def acquire_task(self, task: Any, message: str = "") -> bool:
            """把 ``task`` 登记为当前唯一的运行任务（同时只允许一个）。

            参数:
                task: 任何带 ``finished`` 信号的对象（QThread/自定义任务）。
                message: 进入忙碌状态时显示/广播的说明。

            返回:
                ``True`` 表示抢到执行权；``False`` 表示已有任务在跑，调用方必须放弃。

            副作用:
                把任务接进 ``finished`` 槽、置忙、更新状态栏。
            """
            if self._active_task is not None:
                self.set_status(tr('已有任务正在运行，请等待结束或先停止'), error=True)
                return False
            self._active_task = task
            # 统一由 _on_task_finished 收尾：成功、失败、手动停止都会走到这里。
            task.finished.connect(self._on_task_finished)
            self.set_busy(True, message)
            return True

        def _on_task_finished(self) -> None:
            """任务 ``finished`` 信号的槽：清空当前任务并恢复 idle。

            返回:
                None。

            副作用:
                置 ``_active_task = None``、置忙为假。用 ``sender()`` 判断是不是
                自己登记的那个任务，避免旧任务的延迟信号误清新任务。
            """
            task = self.sender()
            if task is self._active_task:
                self._active_task = None
            self.set_busy(False, tr('就绪'))

        # -- 模型切换 ----------------------------------------------------------
        def load_model(self, weights: str, device: str) -> tuple[bool, str]:
            """在 worker 线程里加载 ``weights``；失败时保留旧模型。

            参数:
                weights: 权重文件路径。
                device: 目标设备字符串（如 ``cpu`` / ``0``）。

            返回:
                ``(是否已开始加载, 给用户看的消息)``。

            副作用:
                在主线程预热运行时（torch 等）、创建 :class:`DetectorSession` 与
                ``workers.ModelLoadTask``、登记为当前任务、``task.start()`` 启动线程。
            """
            if self._busy:
                # 运行中换模型会和正在推理的线程抢同一个模型，直接拒绝。
                return False, tr('当前有任务在运行：请先停止（或等待结束）后再切换模型')
            text = str(weights or "").strip()
            if not text:
                return False, tr('请先填写或选择 10 类训练权重文件')
            # 在“主线程”上导入推理栈：macOS 上在 QThread 里首次 import torch 会
            # 直接 abort 进程，所以必须在建线程之前完成这次导入。
            for warning in workers.warm_up_runtime():
                self.set_status(warning, error=True)
            session = DetectorSession(weights=text, device=str(device or "cpu"),
                                      factory=self.detector_factory)
            task = workers.ModelLoadTask(session)
            if not self.acquire_task(task, tr('加载模型中：{0}').format(Path(text).name)):
                return False, tr('当前已有任务在运行，无法加载模型')
            # 先记下 pending：加载成功才升格为 self.session，失败则直接关掉它。
            self._pending_session = session
            self._model_task = task
            task.loaded.connect(self._on_model_loaded)
            task.failed.connect(self._on_model_failed)
            task.start()  # 真正的加载在 worker 线程里跑，主线程不阻塞
            return True, tr('正在加载模型：{0}（device={1}）').format(text, device)

        def _on_model_loaded(self, session: Any, info: dict[str, Any]) -> None:
            """模型加载成功的槽：换上新会话、持久化设置、关闭旧会话。

            参数:
                session: 刚加载好的会话。
                info: 加载摘要（如 ``num_classes``），用于状态文案。

            返回:
                None。

            副作用:
                更新 ``self.session``、发两个模型信号、刷新徽标、写 settings.json、
                关闭被替换掉的旧会话（释放显存）。
            """
            previous = self.session
            self.session = session
            self._pending_session = None
            self.model_load_finished.emit(
                True, self._model_summary(session, info, prefix=tr('已加载模型')))
            self.model_status_changed.emit(self._model_summary(session, info))
            self._update_model_badge()
            # 记住“上次用的权重与设备”，下次启动直接带出来。
            ok, message = self.update_settings(
                {"weights": session.weights, "device": session.device})
            if not ok:
                self.set_status(message, error=True)
            else:
                self.set_status(self._model_summary(session, info))
            if previous is not None and previous is not session:
                # 旧会话必须显式关闭，否则模型/显存不会被释放。
                previous.close()

        def _on_model_failed(self, message: str) -> None:
            """模型加载失败的槽：关掉半成品会话，保持旧模型可用。

            参数:
                message: 失败原因（来自加载任务）。

            返回:
                None。

            副作用:
                关闭 ``_pending_session``、发出失败信号、刷新徽标、状态栏标红。
            """
            # 用元组交换把 pending 取出并置空，避免重复处理同一个会话。
            session, self._pending_session = self._pending_session, None
            if session is not None:
                session.close()
            text = tr('模型加载失败：{0}').format(message)
            if self.has_model():
                text += tr('（继续使用上一个有效模型）')
            self.model_status_changed.emit(text)
            self.model_load_finished.emit(False, text)
            self._update_model_badge()
            self.set_status(text, error=True)

        @staticmethod
        def _model_summary(session: Any, info: Mapping[str, Any] | None = None,
                           prefix: str = "") -> str:
            """拼一行模型摘要（“已加载模型：best.pt · device=cuda:0 · 10 类”）。

            参数:
                session: 会话对象，需有 ``weights`` / ``device`` / 可选 ``warnings``。
                info: 加载摘要，可能含 ``num_classes``。
                prefix: 句首前缀（如“已加载模型”）。

            返回:
                `` · `` 连接的可读字符串；会话提示会放在末尾括号里。

            副作用:
                无。
            """
            info = dict(info or {})
            parts = [f"{prefix}：" if prefix else "",
                     f"{Path(str(session.weights)).name}",
                     f"device={session.device}"]
            num_classes = info.get("num_classes")
            if num_classes is not None:
                parts.append(tr('{0} 类').format(num_classes))
            warnings = list(getattr(session, "warnings", None) or [])
            text = " · ".join(part for part in parts if part)  # 丢掉空片段
            if warnings:
                text += "（" + "；".join(warnings) + "）"
            return text

        def _update_model_badge(self) -> None:
            """刷新页头模型徽标（未加载 / 文件名 · 设备）。

            返回:
                None。

            副作用:
                改 label 文本与 ``loaded`` 动态属性，并 ``unpolish/polish`` 让样式生效。
            """
            badge = getattr(self, "model_badge", None)
            if badge is None:
                return
            if self.has_model():
                badge.setText(tr('模型：{0} · {1}').format(Path(str(self.session.weights)).name, self.session.device))
                badge.setProperty("loaded", "true")
            else:
                badge.setText(tr('模型：未加载'))
                badge.setProperty("loaded", "false")
            style = badge.style()
            style.unpolish(badge)
            style.polish(badge)

        # -- 设置持久化 --------------------------------------------------------
        def update_settings(self, values: Mapping[str, Any]) -> tuple[bool, str]:
            """校验并持久化推理设置；返回 ``(ok, message)``。

            参数:
                values: 要合并进来的键值对；不在 ``SETTINGS_KEYS`` 白名单里的键忽略。

            返回:
                ``(True, 成功消息)`` 或 ``(False, 错误消息)``；失败时 ``self.settings``
                保持原样（不做“改一半”的中间状态）。

            副作用:
                校验通过后原子写 ``self.settings_path``、更新 ``self.settings``、
                发出 ``settings_changed`` 信号。
            """
            merged = dict(self.settings)
            for key, value in dict(values).items():
                if key not in SETTINGS_KEYS:
                    # 白名单过滤：内部字段（session/run 等）不允许写进用户设置。
                    continue
                merged[key] = value
            # 先整体校验再落盘：任何一项非法都整笔拒绝，磁盘不会被写坏。
            try:
                InferenceOptions(
                    imgsz=int(merged["imgsz"]), conf=float(merged["conf"]),
                    iou=float(merged["iou"]), max_det=int(merged["max_det"]),
                    device=str(merged.get("device") or "cpu"),
                )
            except (KeyError, TypeError, ValueError) as exc:
                return False, tr('参数非法：{0}').format(exc)
            try:
                save_settings(self.settings_path, merged)
            except OSError as exc:
                # 只读目录/磁盘满：告诉用户具体路径，内存状态不回滚（界面已按新值显示）。
                return False, tr('无法写入设置文件 {0}: {1}').format(self.settings_path, exc)
            self.settings = merged
            self.settings_changed.emit(dict(merged))  # 发副本，防止订阅方改到内部状态
            return True, tr('已保存设置：{0}').format(self.settings_path)

        def recent_weights(self) -> str | None:
            """在 output_root 下找最近一个带 ``train/weights/best.pt`` 的 run。

            返回:
                权重路径字符串；``best.pt`` 不存在时退到同 run 的 ``last.pt``；
                一个都没有时返回 ``None``（页面据此提示用户手选）。

            副作用:
                只读：列 run 目录、探测文件是否存在。
            """
            from ..artifacts import list_runs

            root = Path(self.config["project"]["output_root"])
            for record in list_runs(root):
                run_dir = Path(str(record.get("run_dir")))
                for name in ("best.pt", "last.pt"):
                    candidate = run_dir / "train" / "weights" / name
                    if candidate.is_file():
                        return str(candidate)
            return None

        def _report_startup_warnings(self) -> None:
            """把启动期的配置/设置警告显示到状态栏；没有警告就显示引导文案。

            参数:
                无（读 ``self.config_warnings`` 与 ``self.settings_warnings``）。

            返回:
                None。

            副作用:
                调用 :meth:`set_status`（不置 error，避免一启动就红屏）。
            """
            warnings = list(self.config_warnings) + list(self.settings_warnings)
            if warnings:
                self.set_status(tr('启动提示：') + "；".join(warnings), error=False)
            else:
                self.set_status(tr('就绪：请先在【模型与参数】页加载 10 类权重'))

        # -- 关闭 --------------------------------------------------------------
        def shutdown(self) -> None:
            """停止并等待正在运行的 worker，然后释放模型与会话。

            返回:
                None。

            副作用:
                调用任务的 ``request_stop``、最多两轮 ``wait(5000)`` 等待线程退出；
                仍未退出就把它存进 ``_LINGERING_THREADS`` 保住引用（绝不析构运行中
                的 QThread）；通知各页 ``on_shutdown``；关闭 pending 与当前会话。
            """
            if self._shutdown_done:
                # 关闭可能被 UI 与 atexit 各触发一次，这里保证幂等。
                return
            self._shutdown_done = True
            task = self._active_task
            if task is not None and task.isRunning():
                stopper = getattr(task, "request_stop", None)
                if callable(stopper):
                    stopper()  # 协作式停止：任务自己在下一个检查点退出
                finished = task.wait(5000)  # 第一轮：等 5 秒
                if not finished:
                    if callable(stopper):
                        stopper()  # 第二轮再请求一次，然后继续等
                    finished = task.wait(5000)
                if not finished and task.isRunning():
                    # 硬关闭兜底：保存引用，让线程自然结束，Python 不会释放它。
                    _LINGERING_THREADS.append(task)
            self._active_task = None
            self.set_busy(False, tr('已关闭'))
            for page in self.pages():
                hook = getattr(page, "on_shutdown", None)
                if callable(hook):
                    hook()  # 各页释放摄像头/播放器/定时器
            for session in (self._pending_session, self.session):
                if session is not None:
                    session.close()
            self.session = None
            self._pending_session = None
            self._model_task = None

        def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt 的固定方法名
            """窗口关闭事件：先跑 :meth:`shutdown`，再接受关闭。

            参数:
                event: Qt 传来的关闭事件对象。

            返回:
                None。

            副作用:
                触发完整关闭流程并 ``event.accept()``（不拦截关闭动作）。
            """
            self.shutdown()
            event.accept()

    return {"MainWindow": MainWindow}
