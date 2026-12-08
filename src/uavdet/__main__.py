"""``python -m uavdet`` 包入口。

职责：把 ``python -m uavdet`` 转发到 :func:`uavdet.cli.main`，仅此而已。

为什么这么精简：``python -m uavdet --help`` 和 ``config check`` 需要在
没有 GPU、没有 torch 的机器上也能跑，所以这里刻意不导入 torch /
ultralytics / OpenCV / PyQt6；真正的子命令分发与重依赖加载都留在
:mod:`uavdet.cli` 里按需发生。

输入：命令行参数由 ``cli.main`` 自行用 argparse 解析。
输出：进程退出码 —— ``sys.exit(main())`` 把 ``main`` 的返回值变成 shell
看到的退出码（0 成功，非零见 :class:`uavdet.types.UAVDetError.exit_code`）。
副作用：执行 ``cli.main`` 会打印日志、读写运行目录；本模块自身无副作用。
"""

from __future__ import annotations

import sys

# 只导入轻量的 CLI 模块；此处不触发 torch/ultralytics 导入。
from .cli import main

# 仅在“被当作脚本执行”（python -m uavdet）时进入；被 import 时不执行。
if __name__ == "__main__":
    # 把 main() 返回的整数退出码交给解释器，供 shell / CI 判断成败。
    sys.exit(main())
