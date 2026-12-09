"""桌面应用入口：``python -m uavdet.app`` / ``uavdet-app``。

职责
----
把“命令行开关”变成一个正在运行的 Qt 应用：建 QApplication → 构造
:class:`~uavdet.app.main_window.MainWindow` → 显示窗口 → 进入 Qt 事件循环。
本模块是 GUI 的唯一进程入口，除此之外不做任何业务逻辑。

输入
----
``argv``（缺省取 ``sys.argv[1:]``）：

* ``--config PATH``：项目 YAML 配置；
* ``--settings PATH``：覆盖本地 ``settings.json`` 的位置；
* ``--weights PATH``：启动后自动加载这份权重（可选）；
* ``--device``：自动加载时使用的设备（cpu / 0 / mps）。

输出
----
进程退出码：

* ``0``：正常退出（窗口被关掉），或从别人手里借用了已有 QApplication；
* ``2``：PyQt6 没装（纯 CPU/无 GUI 的云环境就是这种情况）；
* ``1``：主窗口构造失败（配置/设置文件有问题等）；
* 解析参数时 ``--help`` 触发的 ``SystemExit.code``（通常是 0）。

关键概念
--------
* **只能有一个 QApplication**：Qt 不允许同进程建两个；若当前进程里已经有人建好
  （测试、notebook），这里就只负责显示窗口，不抢事件循环。
* **离屏运行**：``QT_QPA_PLATFORM=offscreen`` 时 Qt 用无显示后端，CI 里也能构造
  窗口，本模块对此不做任何特殊判断。
* **延迟导入**：模块顶部绝不导入 Qt，所以 ``import uavdet.app.main`` 本身在没装
  PyQt6 的机器上也能成功；只有 :func:`main` 真正执行时才去碰它。

与其他模块的关系
----------------
* :mod:`uavdet.app.main_window`：真正的窗口与任务协调逻辑，在 :func:`main` 内部
  才导入，保证“导入本模块不导入 Qt”的约定。
* :mod:`uavdet.app.i18n`：所有面向用户的字符串都过 ``tr()``，中英切换由窗口负责。
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence
from .i18n import tr

__all__ = ["main", "build_parser"]

PROG = "uavdet-app"

# 缺依赖时的提示文案：告诉用户“命令行不需要 Qt，可以先用命令行走完流程”。
_MISSING_QT = (
    "PyQt6 未安装，无法启动桌面界面。\n"
    "请安装 GUI 依赖：python -m pip install -e '.[gui]'\n"
    "（命令行检测/训练/绘图不需要 Qt，可继续使用 python -m uavdet）"
)


def build_parser() -> argparse.ArgumentParser:
    """构造桌面入口的参数解析器（只有两个全局选项，没有子命令）。

    参数:
        无。

    返回:
        :class:`argparse.ArgumentParser`；帮助文本经 ``tr()`` 输出，跟随当前语言。

    副作用:
        无。窗口标题、尺寸等 UI 状态由 :class:`MainWindow` 负责。
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=tr('VisDrone 无人机小目标检测桌面界面（PyQt6）'),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            tr('examples:\n  python -m uavdet.app\n  python -m uavdet.app --config configs/project.yaml\n  QT_QPA_PLATFORM=offscreen python -m uavdet.app   # 离屏/无显示环境\n')
        ),
    )
    # --config：不指定时由 MainWindow.resolve_config 自动查找 configs/project.yaml。
    parser.add_argument("--config", metavar="PATH", default=None,
                        help=tr('项目 YAML 配置（默认自动查找 configs/project.yaml）'))
    # --settings：不指定时用 <app_data_root>/settings.json，与窗口内部约定一致。
    parser.add_argument("--settings", metavar="PATH", default=None,
                        help=tr('覆盖本地 settings.json 路径（默认 <app_data_root>/settings.json）'))
    # --weights：给了就启动后自动加载；不改变“手动加载”的默认行为。
    parser.add_argument("--weights", metavar="PATH", default=None,
                        help=tr('启动后自动加载的权重 .pt（可选）'))
    # --device：只影响自动加载；手动加载仍用“模型与参数”页里的 device。
    parser.add_argument("--device", default="cpu",
                        help=tr('自动加载时使用的设备（cpu / 0 / mps）'))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """创建 QApplication、显示主窗口，并返回进程退出码。

    参数:
        argv: 参数列表；``None`` 时用 ``sys.argv[1:]``。

    返回:
        进程退出码：0 正常、2 缺少 PyQt6、1 主窗口构造失败；``--help`` 时返回
        解析器给出的退出码。

    异常:
        正常路径不向外抛；``--help/--version`` 由 argparse 以 ``SystemExit`` 结束
        进程，这里会被捕获并转成返回值，便于被测试调用。

    副作用:
        创建 QApplication、导入 PyQt6 与窗口模块、显示窗口并进入事件循环
        （后者会阻塞到窗口关闭）；启动失败时把提示写到 stderr。
    """
    # 统一成 list：下面既要用它解析参数，也要传给 QApplication。
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        options = build_parser().parse_args(arguments)
    except SystemExit as exc:  # --help / --version 会以 SystemExit 结束
        # 把 argparse 的退出码原样返回，而不是让 SystemExit 冒出去杀掉调用方。
        return int(exc.code or 0)

    try:
        from PyQt6.QtWidgets import QApplication
    except Exception:  # noqa: BLE001 - 缺 Qt 是云环境里的正常情况，不该崩溃
        # 2 是本项目约定的“环境缺依赖”退出码，和 1（运行时错误）区分开。
        print(tr(_MISSING_QT), file=sys.stderr)
        return 2

    # 窗口模块内部还要 import 一堆 PyQt6 控件，等确认 Qt 可用后再导入更清晰。
    from .main_window import MainWindow

    application = QApplication.instance()
    # 记录“这个 QApplication 是不是我们建的”：只在自己拥有事件循环时才 exec。
    owns_application = application is None
    if owns_application:
        application = QApplication([sys.argv[0] if sys.argv else PROG])
        # 应用名影响 Qt 的配置/持久化路径；显示名用于窗口管理器与关于对话框。
        application.setApplicationName(PROG)
        application.setApplicationDisplayName(tr('无人机航拍小目标检测系统'))

    try:
        # 构造窗口时就会读配置、读设置、建页面（可能抛出配置类异常）。
        window = MainWindow(config_path=options.config, settings_path=options.settings)
    except Exception as exc:  # noqa: BLE001 - 打印可读信息而不是裸 traceback
        print(tr('无法创建主窗口：{0}: {1}').format(type(exc).__name__, exc), file=sys.stderr)
        return 1

    window.show()
    # 可选：启动后自动加载指定权重（事件循环起来后再触发，避免阻塞窗口显示）。
    if options.weights:
        if owns_application:
            from PyQt6.QtCore import QTimer

            weights, device = str(options.weights), str(options.device or "cpu")
            # 延迟 300ms：让窗口先绘制出来，加载状态/进度才能在界面上显示。
            QTimer.singleShot(300, lambda: window.load_model(weights, device))
        else:
            # 没有自己的事件循环（测试/notebook）：直接同步触发，调用方可自行等待。
            window.load_model(str(options.weights), str(options.device or "cpu"))
    if not owns_application:
        # 别人（测试、notebook）拥有事件循环：只把窗口交出去，不阻塞在这里。
        return 0
    # 进入 Qt 事件循环，返回其退出码（0 通常是用户正常关窗）。
    return int(application.exec())


if __name__ == "__main__":  # pragma: no cover - 只用于手工 / 脚本方式启动
    sys.exit(main())
