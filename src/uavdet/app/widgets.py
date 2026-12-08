"""桌面端界面的共享控件、BGR→QImage 转换与应用样式表加载器。

职责
----
本模块是界面层的“公共零件库”，供四个页面（:mod:`uavdet.app.pages`）与主窗口
（:mod:`uavdet.app.main_window`）复用：

* 控件：``ImageView``（等比显示图片的画布）、``ClassCountsTable``（逐类计数
  表）、``DetectionTable``（检测框明细表）；
* 图像工具：BGR ndarray ↔ ``QImage``/``QPixmap``、图片文件读写；
* 资源工具：定位并读取 ``styles.qss`` 深色样式表。

页面只从这里取控件和已经转换好的 ``QImage``/``QPixmap``；主窗口只调用
:func:`load_stylesheet` 给整个窗口套样式。本模块不持有任何模型或会话状态。

设计约束（见 ``docs/INTERFACE_CONTRACT.md`` §3.7）
------------------------------------------------
* 导入本模块**不得**导入 PyQt6：命令行 ``python -m uavdet --help`` 必须能在没装
  Qt 的机器上正常工作。因此每个 Qt 类都定义在 :func:`_build` 内部，再由模块级
  ``__getattr__``（PEP 562）懒导出；``from uavdet.app.widgets import ImageView``
  照常可用，只是真正用到的那一刻才需要 Qt。
* BGR→RGB 的转换只在 :func:`bgr_to_qimage` 里发生**一次**。页面拿到的是现成的
  ``QImage``/``QPixmap``，不允许自己再转（重复转换正是颜色错乱的经典 bug）。
* ``ImageView`` 保持宽高比：绘制时用 ``KeepAspectRatio`` 缩放再居中，画面永不
  被拉伸变形。

约定
----
纯几何与资源函数（:func:`fit_size`、:func:`stylesheet_ref` 等）不需要 Qt，可直接
单测；图像函数在函数体内部延迟导入 OpenCV/NumPy，失败统一抛
:class:`uavdet.types.UAVDetError`，消息是可以直接显示给用户的中文原因。
"""

from __future__ import annotations

# 标准库与包内依赖；这里刻意不 import 任何 PyQt6 名字（延迟到 _build 里）。
import importlib.resources
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from . import i18n
from .i18n import tr

# 本模块的公开名字；带 Qt 的三个控件由 __getattr__ 按需构建。
__all__ = [
    "LazyExports",
    "PACKAGE_NAME",
    "STYLESHEET_NAME",
    "fit_size",
    "stylesheet_ref",
    "stylesheet_path",
    "load_stylesheet",
    "read_image_bgr",
    "write_image_bgr",
    "bgr_to_qimage",
    "bgr_to_pixmap",
    "pixmap_from_file",
    "ImageView",
    "ClassCountsTable",
    "DetectionTable",
]

#: 拥有 ``styles.qss`` 的包名（用 :mod:`importlib.resources` 查找资源）。
PACKAGE_NAME = "uavdet.app"
#: 深色样式表文件名，与包数据一起安装。
STYLESHEET_NAME = "styles.qss"


# ---------------------------------------------------------------------------
# 懒加载导出机制（桌面端每个模块共用）
# ---------------------------------------------------------------------------
class LazyExports:
    """把 Qt 类的构建推迟到真正读取某个名字时（模块级延迟导出）。

    用法（本包所有 GUI 模块都这样写）::

        _lazy = LazyExports(__name__, _build).register("ImageView")

        def __getattr__(name):
            return _lazy.resolve(name)

    ``_build()`` 负责导入 Qt、定义类并返回 ``{名字: 对象}``。结果会写进模块命名
    空间缓存，因此 ``_build`` 只会跑一次，之后的属性访问就是普通全局查找。

    参数:
        module_name: 目标模块的 ``__name__``，用于把类注入它的命名空间。
        builder: 无参可调用对象，返回 ``{name: object}``。
    """

    def __init__(self, module_name: str, builder: Callable[[], Mapping[str, Any]]):
        """记录目标模块与构建函数；此时不导入 Qt，也不构建任何类。"""
        # 只记住模块名与构建函数；此时既不导入 Qt，也不定义任何类。
        self.module_name = module_name
        self.builder = builder
        self.names: tuple[str, ...] = ()  # 允许懒加载的名字，由 register() 填充

    def register(self, *names: str) -> "LazyExports":
        """声明可以懒加载的属性名。

        参数:
            *names: 属性名列表（必须与 ``builder()`` 返回字典的键一致）。

        返回:
            ``self``，便于链式书写 ``LazyExports(...).register(...)``。
        """
        self.names = tuple(names)
        return self

    def __contains__(self, name: object) -> bool:
        """判断名字是否在可懒加载清单里；不会触发构建。"""
        # 支持 ``"ImageView" in _lazy`` 这种判断，且不会触发构建。
        return name in self.names

    def resolve(self, name: str) -> Any:
        """构建（仅一次）并返回 ``name``；未知名字抛 ``AttributeError``。

        参数:
            name: 被访问的属性名。

        返回:
            构建出来的对象（通常是 Qt 类）。

        异常:
            AttributeError: ``name`` 不在 :meth:`register` 声明的名单里。

        副作用:
            第一次调用会执行 ``builder``，并把返回的字典整体写进模块命名空间。
        """
        import sys

        if name not in self.names:
            # 不在白名单里就按 Python 的常规行为报 AttributeError。
            raise AttributeError(f"module {self.module_name!r} has no attribute {name!r}")
        namespace = vars(sys.modules[self.module_name])
        if name not in namespace:
            # 首次访问：导入 Qt、定义全部控件类，结果一次性缓存。
            namespace.update(dict(self.builder()))
        return namespace[name]


# ---------------------------------------------------------------------------
# 纯几何辅助（不需要 Qt，可直接单测）
# ---------------------------------------------------------------------------
def fit_size(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[int, int]:
    """按宽高比把 ``(src_w, src_h)`` 缩放进 ``(dst_w, dst_h)`` 的框内，不拉伸。

    参数:
        src_w: 源图宽度（像素）。
        src_h: 源图高度（像素）。
        dst_w: 可用框宽度（像素）。
        dst_h: 可用框高度（像素）。

    返回:
        缩放后的 ``(宽, 高)``；任一输入非正时返回 ``(0, 0)``。

    说明:
        纯几何计算，与 ``ImageView`` 绘制时用的 ``KeepAspectRatio`` 完全一致，
        测试可以直接调用它验证比例。
    """
    src_w, src_h = int(src_w), int(src_h)
    dst_w, dst_h = int(dst_w), int(dst_h)
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return (0, 0)  # 没有图或控件还没布局：不做缩放
    scale = min(dst_w / float(src_w), dst_h / float(src_h))  # 两个方向里更紧的那个比例
    return (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale))))


# ---------------------------------------------------------------------------
# 样式表资源（E04：用普通包安装后也必须能找到）
# ---------------------------------------------------------------------------
def stylesheet_ref() -> Any:
    """返回 ``styles.qss`` 的 ``importlib.resources`` 句柄（失败时 ``None``）。

    返回:
        ``Traversable`` 对象；包不存在或加载器不支持时返回 ``None``。

    说明:
        走资源接口而不是自己拼路径，这样以 wheel/zip 形式安装时同样能读到样式。
    """
    try:
        # files() 让样式表跟着包一起被定位，与安装位置无关。
        return importlib.resources.files(PACKAGE_NAME).joinpath(STYLESHEET_NAME)
    except (ModuleNotFoundError, AttributeError, TypeError):  # pragma: no cover
        return None


def stylesheet_path() -> Path | None:
    """``styles.qss`` 在磁盘上的真实路径；资源不在文件系统上时返回 ``None``。

    返回:
        已存在的 ``Path``；两处候选都不存在时返回 ``None``。

    说明:
        先问资源句柄，再退回“与本文件同目录”的源码布局，兼容开发态与安装态。
    """
    ref = stylesheet_ref()
    candidates: list[Path] = []  # 候选路径，按优先级从高到低排列
    if ref is not None:
        try:
            if ref.is_file():
                candidates.append(Path(str(ref)))
        except (OSError, TypeError):  # pragma: no cover - exotic loaders
            pass  # 资源层自己出错就只走下面的源码布局兜底
    # 兜底：开发态下 styles.qss 与本文件同目录（src/uavdet/app/）。
    candidates.append(Path(__file__).resolve().with_name(STYLESHEET_NAME))
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:  # pragma: no cover
            continue  # 该路径不可访问，试下一个候选
    return None


def load_stylesheet() -> str:
    """读取深色样式表文本；文件缺失时返回 ``""``（绝不抛异常）。

    返回:
        样式表内容；找不到或读失败时返回空字符串。

    副作用:
        只读文件，不改动任何状态；主窗口拿到后交给 ``setStyleSheet`` 使用。

    说明:
        样式是“锦上添花”，缺了也不能让界面启动失败，所以异常一律吞掉。
    """
    ref = stylesheet_ref()
    try:
        if ref is not None and ref.is_file():
            return ref.read_text(encoding="utf-8")
    except (OSError, TypeError, UnicodeDecodeError):  # pragma: no cover
        pass  # 资源方式读不到，退回到磁盘路径再试一次
    path = stylesheet_path()
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover
        return ""


# ---------------------------------------------------------------------------
# 图像读写（OpenCV 在函数内部导入）
# ---------------------------------------------------------------------------
def read_image_bgr(path: str | Path) -> Any:
    """把图片文件解码成 BGR ``uint8`` 数组。

    这里刻意走 ``np.fromfile`` + ``cv2.imdecode`` 的字节缓冲路线：``cv2.imread``
    在 Windows 上不支持非 ASCII 路径（例如 ``参考图片/示例.png``），而这条路线在
    各平台都能工作。

    参数:
        path: 图片文件路径。

    返回:
        形状为 ``(H, W, 3)`` 的 BGR ``uint8`` 数组。

    异常:
        UAVDetError: 文件读不到、文件为空、或格式无法解码。

    副作用:
        只读文件；成功时不会返回 ``None``，调用方不必再判空。
    """
    import cv2
    import numpy as np

    from ..types import UAVDetError

    target = Path(path)
    try:
        # 按字节读入内存，绕开 OpenCV 对路径编码的限制。
        data = np.fromfile(str(target), dtype=np.uint8)
    except OSError as exc:
        raise UAVDetError(tr('无法读取图片 {0}: {1}').format(target, exc)) from exc
    if data.size == 0:
        raise UAVDetError(tr('图片为空或不是文件: {0}').format(target))
    # 解码时强制三通道彩色，保证后续统一按 BGR 处理。
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or getattr(image, "size", 0) == 0:
        raise UAVDetError(tr('无法解码图片（格式不受支持或文件损坏）: {0}').format(target))
    return image


def write_image_bgr(path: str | Path, image_bgr: Any) -> Path:
    """把 BGR 数组按目标后缀编码写盘（PNG、JPEG 等自动选择）。

    参数:
        path: 输出路径；后缀决定编码格式，无后缀时按 ``.png`` 处理。
        image_bgr: 形状 ``(H, W, 3)`` 的 BGR 图像数组。

    返回:
        实际写入的 ``Path``。

    异常:
        UAVDetError: 不是三通道图像、编码失败。

    副作用:
        会自动创建缺失的父目录，并覆盖同名的既有文件。
    """
    import cv2
    import numpy as np

    from ..types import UAVDetError

    target = Path(path)
    suffix = target.suffix.lower() or ".png"  # 无后缀时默认存无损 PNG
    array = np.asarray(image_bgr)
    if array.ndim != 3 or array.shape[2] != 3:
        raise UAVDetError(tr('只能保存 BGR 三通道图像，收到 shape={0}').format(array.shape))
    # 先在内存里编码，再自己写字节，避免 OpenCV 的路径编码问题。
    ok, buffer = cv2.imencode(suffix, array)
    if not ok:
        raise UAVDetError(tr('无法编码图像为 {0}: {1}').format(suffix, target))
    # 输出目录可能还不存在（例如写到 run 子目录），先建好再写。
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(buffer.tobytes())
    return target


def bgr_to_qimage(image_bgr: Any) -> Any:
    """把 BGR ``uint8`` 数组转成独立拥有像素的 ``QImage``（全程序唯一转换点）。

    参数:
        image_bgr: BGR 数组；单通道灰度数组会被自动扩成三通道。

    返回:
        ``Format_RGB888`` 的 ``QImage``，像素数据归 Qt 所有。

    异常:
        UAVDetError: 传入 ``None``、维度或通道数不是三通道。

    副作用:
        无；不依赖 GUI 线程，可以在 worker 线程里安全调用。
    """
    import cv2
    import numpy as np

    from ..types import UAVDetError

    if image_bgr is None:
        raise UAVDetError(tr('没有可显示的图像'))
    array = np.asarray(image_bgr)
    if array.ndim == 2:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)  # 灰度先补成三通道再统一处理
    if array.ndim != 3 or array.shape[2] != 3:
        raise UAVDetError(tr('图像必须是 BGR 三通道，收到 shape={0}').format(array.shape))
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)  # 浮点/超范围数据先夹紧再取整
    rgb = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)  # 唯一一次 BGR→RGB
    rgb = np.ascontiguousarray(rgb)  # QImage 按行跨度读内存，必须连续

    from PyQt6.QtGui import QImage

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    # copy() 让 QImage 拥有自己的像素：numpy 缓冲随后可能被 worker 线程复用。
    return image.copy()


def bgr_to_pixmap(image_bgr: Any) -> Any:
    """把 BGR 数组转成 ``QPixmap``（只能在主线程调用）。

    参数:
        image_bgr: BGR 数组，语义同 :func:`bgr_to_qimage`。

    返回:
        可直接交给控件显示的 ``QPixmap``。

    说明:
        Qt 要求 ``QPixmap`` 只在 GUI 线程使用；worker 线程只负责产出 ndarray。
    """
    from PyQt6.QtGui import QPixmap

    return QPixmap.fromImage(bgr_to_qimage(image_bgr))


def pixmap_from_file(path: str | Path) -> Any:
    """把图片文件加载成 ``QPixmap``；读不出来时返回 ``None``。

    参数:
        path: 图片文件路径。

    返回:
        ``QPixmap`` 或 ``None``（文件缺失/格式不支持时 QPixmap 为 null）。

    说明:
        不抛异常：调用方（如图片页的选图预览）只依据空值决定是否给提示。
    """
    from PyQt6.QtGui import QPixmap

    pixmap = QPixmap(str(path))
    return None if pixmap.isNull() else pixmap


# ---------------------------------------------------------------------------
# 控件（在第一次访问时才构建）
# ---------------------------------------------------------------------------
# 注册三个控件名；lambda 只是延后调用 _build，此刻并不会导入 Qt。
_lazy = LazyExports(__name__, lambda: _build()).register(
    "ImageView", "ClassCountsTable", "DetectionTable"
)


def __getattr__(name: str) -> Any:
    """模块级属性钩子（PEP 562）：把控件名转交 :class:`LazyExports` 解析。

    参数:
        name: 被访问的属性名（``ImageView`` / ``ClassCountsTable`` 等）。

    返回:
        构建出来的 Qt 控件类。

    异常:
        AttributeError: 名字没有被 :meth:`LazyExports.register` 声明。
    """
    return _lazy.resolve(name)


def _build() -> dict[str, Any]:
    """导入 Qt 并定义全部控件类（只在首次访问控件时执行一次）。

    返回:
        ``{名字: 类}`` 字典，键与模块级 ``__getattr__`` 导出的名字一致。

    副作用:
        导入 PyQt6；返回的类会被 :meth:`LazyExports.resolve` 写进本模块命名空间，
        因此控件类只定义一次。
    """
    from PyQt6.QtCore import QSize, Qt
    from PyQt6.QtGui import QColor, QPainter, QPixmap
    from PyQt6.QtWidgets import (
        QAbstractItemView,
        QHeaderView,
        QSizePolicy,
        QTableWidget,
        QTableWidgetItem,
        QWidget,
    )

    from ..types import CLASS_NAMES, CLASS_NAMES_CN

    class ImageView(QWidget):
        """等比缩放显示图片的画布，没有图片时居中显示占位文案。

        图像在 ``paintEvent`` 里按控件当前尺寸缩放（``KeepAspectRatio``）后居中
        绘制，因此从不预先做会变形的缩放副本；``display_size()`` 把同一套计算暴露
        给测试，避免测试自己重算尺寸。

        参数:
            parent: 父控件。
            placeholder: 没有图片时显示的提示文案，可用 ``set_placeholder`` 更换。
            minimum: 控件最小尺寸 ``(宽, 高)``，防止被布局压扁。
        """

        def __init__(self, parent: QWidget | None = None,
                     placeholder: str = tr('尚未选择图片'), minimum: tuple[int, int] = (260, 200)):
            """初始化画布：最小尺寸、缩放策略与未选图时的占位文案。"""
            super().__init__(parent)
            self._pixmap: QPixmap | None = None  # 待显示的原始图；None 表示显示占位文案
            self._placeholder = str(placeholder)
            self.setMinimumSize(QSize(int(minimum[0]), int(minimum[1])))
            # 双向 Expanding：给多少空间用多少，缩放完全交给 paintEvent。
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            # 打开 WA_StyledBackground，样式表里的 background / border 才会被绘制。
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        # -- 对外接口 --------------------------------------------------------
        def set_placeholder(self, text: str) -> None:
            """更换占位文案并立即重绘。

            参数:
                text: 新的提示文字。

            副作用:
                触发 ``update()``，下一帧绘制时生效。
            """
            self._placeholder = str(text)
            self.update()

        def set_image_bgr(self, image_bgr: Any) -> None:
            """直接显示一张 BGR 数组（内部转成 pixmap）。

            参数:
                image_bgr: BGR 数组，交给 :func:`bgr_to_pixmap` 转换。

            异常:
                UAVDetError: 数组为空或不是三通道。
            """
            self.set_pixmap(bgr_to_pixmap(image_bgr))

        def set_pixmap(self, pixmap: QPixmap | None) -> None:
            """设置要显示的 pixmap（传 ``None`` 即回到占位文案）。

            参数:
                pixmap: 已加载好的图；本方法不复制像素。

            副作用:
                触发一次重绘。
            """
            self._pixmap = pixmap
            self.update()

        def set_image_file(self, path: str | Path) -> bool:
            """从文件加载并显示图片。

            参数:
                path: 图片文件路径。

            返回:
                ``True`` 表示加载成功；失败时控件回到占位状态并返回 ``False``。
            """
            pixmap = pixmap_from_file(path)
            self.set_pixmap(pixmap)  # 失败时是 None，控件自动回落成占位文案
            return pixmap is not None

        def clear(self) -> None:
            """清空当前图像（回到占位文案）。"""
            self._pixmap = None
            self.update()

        def has_image(self) -> bool:
            """是否有一张可显示的图（``None`` 或 null 的 QPixmap 都算没有）。"""
            return self._pixmap is not None and not self._pixmap.isNull()

        def image_size(self) -> tuple[int, int]:
            """原始图片尺寸 ``(宽, 高)``；没有图片时返回 ``(0, 0)``。"""
            if not self.has_image():
                return (0, 0)
            return (int(self._pixmap.width()), int(self._pixmap.height()))

        def display_size(self) -> tuple[int, int]:
            """图片当前在控件里实际占据的尺寸（等比缩放之后）。

            返回:
                ``(宽, 高)``；没有图片或控件尚未布局时返回 ``(0, 0)``。

            说明:
                与 ``paintEvent`` 共用 :func:`fit_size`，测试可直接校验缩放比例。
            """
            width, height = self.image_size()
            return fit_size(width, height, self.width(), self.height())

        # -- 绘制 ------------------------------------------------------------
        def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
            """Qt 绘制事件：铺底色，然后等比居中画图或画占位文案。

            参数:
                event: Qt 传入的绘制事件（本实现不读取其内容）。

            副作用:
                只在 painter 上绘制，不改动图片数据。
            """
            painter = QPainter(self)
            # 先铺深色底，图像小于画布时四周不会露出花边。
            painter.fillRect(self.rect(), QColor("#0b1220"))
            if not self.has_image():
                painter.setPen(QColor("#64748b"))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                                 self._placeholder)
                return  # 没有图就只画占位文字，画完立即返回
            width, height = self.display_size()
            scaled = self._pixmap.scaled(  # 按控件尺寸实时缩放，不缓存变形副本
                width, height,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) // 2  # 水平居中
            y = (self.height() - scaled.height()) // 2  # 垂直居中
            painter.drawPixmap(x, y, scaled)

        def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
            """布局器给的建议尺寸（没有其它约束时按 4:3 留一块画布）。"""
            return QSize(480, 360)

    class _BaseTable(QTableWidget):
        """所有表格共用的只读外观：无行号列、整行选中、交替行底色。

        参数:
            headers: 列标题序列，同时决定列数。
            parent: 父控件。
        """

        def __init__(self, headers: Sequence[str], parent: QWidget | None = None):
            """初始化只读表格：设置列标题、初始 0 行与选择/编辑行为。"""
            # 初始 0 行；行数由子类的 set_counts / set_detections 决定。
            super().__init__(0, len(headers), parent)
            self.setHorizontalHeaderLabels(list(headers))
            self.verticalHeader().setVisible(False)  # 隐藏行号列
            self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)  # 只读
            self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)  # 整行选中
            self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)  # 单选一行
            self.setAlternatingRowColors(True)  # 交替行底色，长表格更好读
            self.setShowGrid(False)  # 不画网格线，靠样式表做分隔
            self.verticalHeader().setDefaultSectionSize(24)  # 固定行高，刷新时不跳动
            header = self.horizontalHeader()
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)  # 列宽均分
            header.setHighlightSections(False)  # 点表头不高亮
            self.setMinimumHeight(140)  # 至少露出几行，避免被布局压没

        def _item(self, text: Any, align_right: bool = False) -> QTableWidgetItem:
            """造一个只读单元格（文本列左对齐，数值列右对齐）。

            参数:
                text: 单元格内容，会被 ``str()`` 转成文本。
                align_right: ``True`` 时为右对齐，用于数字列。

            返回:
                新的 ``QTableWidgetItem``，尚未挂到表格上，由调用方 ``setItem``。
            """
            item = QTableWidgetItem(str(text))
            if align_right:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            else:
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            return item

        def _set_row_count(self, count: int) -> None:
            """调整行数（减行时 Qt 会丢弃多出来的单元格）。"""
            self.setRowCount(int(count))

    class ClassCountsTable(_BaseTable):
        """当前图片 / 当前帧的逐类计数表，始终按 10 个类别的固定顺序列出。

        列：中文界面为“类别 / 英文名 / 数量”，英文界面为“类别 / 数量”。固定顺序
        来自 :data:`uavdet.types.CLASS_NAMES`，所以行号不会随数据跳动。
        """

        def __init__(self, parent: QWidget | None = None):
            """按当前界面语言决定列（中文 3 列 / 英文 2 列），并预填 10 类 0 值。"""
            english_only = i18n.get_language() == "en"  # 只有英文界面才省掉“英文名”列
            headers = ([tr('类别'), tr('数量')] if english_only
                       else [tr('类别'), tr('英文名'), tr('数量')])
            super().__init__(headers, parent)
            # 先填 10 行 0 值，控件一出现就是完整表格，不会从空白跳变。
            self.set_counts({})

        def set_counts(self, counts: Mapping[str, int] | None) -> None:
            """按固定类别顺序刷新整张表。

            参数:
                counts: ``{英文类名: 数量}``；缺失的类别按 0 显示，``None`` 等价空表。

            副作用:
                重写全部单元格；数量非零的单元格用高亮色，方便一眼看出有目标。
            """
            counts = dict(counts or {})
            english_only = i18n.get_language() == "en"
            self.setColumnCount(2 if english_only else 3)  # 切语言重建页面后列数可能变
            self._set_row_count(len(CLASS_NAMES))
            for row, (name, name_cn) in enumerate(zip(CLASS_NAMES, CLASS_NAMES_CN)):
                value = int(counts.get(name, 0) or 0)
                self.setItem(row, 0, self._item(name if english_only else name_cn))
                if not english_only:
                    self.setItem(row, 1, self._item(name))  # 中文界面额外显示英文类名
                count_item = self._item(value, align_right=True)
                if value:
                    count_item.setForeground(QColor("#93c5fd"))  # 有目标用蓝色突出
                self.setItem(row, 2 if not english_only else 1, count_item)

        def counts(self) -> dict[str, int]:
            """把表格内容读回 ``{英文类名: 数量}``（导出与测试用）。"""
            values: dict[str, int] = {}
            count_column = 1 if i18n.get_language() == "en" else 2  # 数量列随语言变化
            for row, name in enumerate(CLASS_NAMES):
                item = self.item(row, count_column)
                try:
                    values[name] = int(item.text()) if item is not None else 0
                except (TypeError, ValueError):  # pragma: no cover - defensive
                    values[name] = 0  # 文本异常时按 0 处理，保证导出不中断
            return values

    class DetectionTable(_BaseTable):
        """检测结果明细表：序号、类别、置信度与原始图像的 xyxy 坐标。

        表里显示的是**原图坐标**，不是控件里缩放后的坐标，可直接用于核对标签。
        """

        def __init__(self, parent: QWidget | None = None):
            """建立检测结果表：固定 7 列，前三列按内容自适应宽度。"""
            # 固定 7 列：序号、类别、置信度、x1、y1、x2、y2。
            super().__init__(["#", tr('类别'), tr('置信度'), "x1", "y1", "x2", "y2"], parent)
            header = self.horizontalHeader()
            for column in (0, 1, 2):
                # 前三列按内容自适应宽度，其余（坐标）列继续均分空间。
                header.setSectionResizeMode(
                    column, QHeaderView.ResizeMode.ResizeToContents)

        def set_detections(self, detections: Iterable[Any] | None) -> None:
            """用一次检测的全部框重建表格。

            参数:
                detections: 带 ``class_id`` / ``class_name`` / ``confidence`` /
                    ``xyxy`` 属性的检测对象序列；``None`` 视为空列表。

            副作用:
                重写全部行；类别名按当前界面语言显示（中文界面为“中文 / 英文”）。
            """
            rows = list(detections or [])
            self._set_row_count(len(rows))
            for row, detection in enumerate(rows):
                class_id = int(getattr(detection, "class_id", -1))
                # 越界的 class_id 只影响显示，用“未知”兜底而不是抛异常。
                name_cn = CLASS_NAMES_CN[class_id] if 0 <= class_id < len(CLASS_NAMES_CN) else tr('未知')
                name = str(getattr(detection, "class_name", ""))
                display = name if i18n.get_language() == "en" else f"{name_cn} / {name}"
                self.setItem(row, 0, self._item(row + 1, align_right=True))  # 序号从 1 开始
                self.setItem(row, 1, self._item(display))
                self.setItem(row, 2, self._item(f"{float(detection.confidence):.3f}",
                                               align_right=True))
                x1, y1, x2, y2 = (float(v) for v in detection.xyxy)
                for column, value in enumerate((x1, y1, x2, y2), start=3):
                    # 坐标占第 3~6 列，保留 1 位小数。
                    self.setItem(row, column, self._item(f"{value:.1f}", align_right=True))

        def row_count(self) -> int:
            """当前表格的数据行数（测试与导出用）。"""
            return int(self.rowCount())

    # 交给 LazyExports 注入模块命名空间：键必须与上面的 register() 一致。
    return {
        "ImageView": ImageView,
        "ClassCountsTable": ClassCountsTable,
        "DetectionTable": DetectionTable,
    }
