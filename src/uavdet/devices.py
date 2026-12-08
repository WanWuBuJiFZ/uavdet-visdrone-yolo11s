"""计算设备解析：把配置里写的 device 字符串映射成“这台机器实际能跑的”设备。

核心设计 —— 显式回退、绝不静默替换：
用户配置 ``device: 0``（想用第 0 号 CUDA GPU）而机器上没有 GPU 时，本模块
不会假装成功，而是返回 ``effective="cpu"`` 并在 ``warnings`` 里留下一条说明；
由调用方（训练/评测/基准）决定这个回退能不能接受，并把它写进运行记录
（``train_start`` 事件与阶段摘要；``environment.json`` 里记录的是 requested_device
原值和真实的 GPU 列表）。这样“在 CPU 上偷偷跑完的形式化实验”就不会发生。

输入 / 输出：
* 输入：配置中的设备串，如 ``"cpu"``、``"mps"``、``"0"``、``"0,1"``、``"cuda:1"``。
* 输出：:class:`DeviceChoice`，含 requested / effective / warnings / kind。

关键概念：
* ``requested`` 是配置原值，``effective`` 是真正交给 torch 的值，二者可能不同；
* ``kind`` 只取 ``cpu`` / ``cuda`` / ``mps`` 三种，供上层做分支判断。

与其他模块的关系：:mod:`uavdet.training`、:mod:`uavdet.benchmark`、
:mod:`uavdet.inference`、:mod:`uavdet.ultralytics_adapter` 都经由
:func:`resolve_device` 拿设备，再用 :func:`device_summary` 写进运行记录。
本模块只在函数内部 import torch，模块导入本身不依赖 torch。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["DeviceChoice", "resolve_device", "torch_available"]


@dataclass
class DeviceChoice:
    """一次设备解析的结果。

    字段：
        requested: 配置里原样写下的设备串（用于审计“用户本来想要什么”）。
        effective: 实际可用的设备串（``"cpu"`` / ``"mps"`` / ``"0"`` 等）。
        warnings: 回退或异常识别的说明，供写入日志；正常命中时为空列表。
        kind: 设备大类，恒为 ``cpu`` / ``cuda`` / ``mps`` 之一，供上层分支判断。
    """

    requested: str
    effective: str
    # field(default_factory=list)：每次实例化都新建列表，避免多个实例共享同一对象。
    warnings: list[str] = field(default_factory=list)
    kind: str = "cpu"  # cpu | cuda | mps


def torch_available() -> bool:
    """探测当前环境能否 import torch。

    返回：
        True 表示 torch 可导入（任何真实推理/训练的前提）；
        False 表示导入失败（例如只有 CPU 的精简环境、未安装依赖）。

    副作用：首次调用会触发 torch 模块加载（之后由 sys.modules 缓存）；
    异常被吞掉不外抛，因此本函数适合做能力探测而非错误定位。
    """
    try:
        # noqa 注释说明导入只为探测可用性，不实际使用 torch 的名字。
        import torch  # noqa: F401  (availability probe)
    except Exception:
        # 任何导入期异常都视为“不可用”，由调用方决定如何降级。
        return False
    return True


def resolve_device(requested: str | int | None) -> DeviceChoice:
    """把配置设备串解析为本机真正能用的设备，必要时回退到 CPU 并给出告警。

    参数：
        requested: 设备描述。``None`` 视为 ``"cpu"``；也可传整数（如 ``0``）。

    返回：
        :class:`DeviceChoice`。``effective`` 为实际可用设备，``warnings`` 非空
        时表示发生过回退或设备串无法识别。

    异常：
        正常情况下不向外抛异常：torch 缺失、MPS/CUDA 后端缺失都会转成 warning +
        CPU 回退。只有 torch 自身探测调用意外抛错时才会向上传播。

    副作用：可能 import torch；不修改任何全局状态，也不写文件。
    """
    # 统一成字符串：None 走默认 CPU，整数设备号（0）也转成 "0"。
    requested_text = "cpu" if requested is None else str(requested)
    # 先构造一个默认结果（effective=cpu、kind=cpu），后面成功才覆盖。
    choice = DeviceChoice(requested=requested_text, effective="cpu")

    try:
        # 设备能力探测必须依赖 torch；导入失败就记一条告警后直接返回 CPU。
        import torch
    except Exception as exc:
        # 把原始异常文本一起记下，方便判断是缺包还是 ABI 冲突。
        choice.warnings.append(f"torch is not importable ({exc}); using CPU without a model")
        return choice

    # 归一化：去掉首尾空白并转小写，容忍 "CUDA:0"、" cpu " 这类写法。
    text = requested_text.strip().lower()
    # 空串与 "cpu" 等价：明确使用 CPU，不需要任何告警。
    if text in ("cpu", ""):
        choice.kind = "cpu"
        return choice

    # 意图判断：MPS 是 Apple Silicon 后端；CUDA 支持 "cuda" / "cuda:N" / 纯数字设备号。
    wants_mps = text == "mps"
    # 纯数字（"0"、"0,1"）按 Ultralytics 约定也表示 CUDA 设备号，故用 isdigit 判断首字符。
    wants_cuda = text == "cuda" or text.startswith("cuda:") or text[0].isdigit()

    if wants_mps:
        # getattr 兜底：旧版 torch 可能没有 torch.backends.mps 属性。
        mps = getattr(torch.backends, "mps", None)
        # 同时要求后端对象存在且 is_available() 为真，才真正切到 mps。
        if mps is not None and mps.is_available():
            choice.effective = "mps"
            choice.kind = "mps"
            return choice
        # 后端不可用：保持 effective=cpu，并记录回退原因。
        choice.warnings.append(
            "device 'mps' requested but the MPS backend is unavailable; falling back to CPU"
        )
        return choice

    if wants_cuda:
        # 既要有可用的 CUDA，也要至少存在一块卡（device_count>0），避免选到空设备。
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            # 原本写 "cuda..." 就原样保留；纯数字串也按原值交给 Ultralytics 解释。
            choice.effective = requested_text if text.startswith("cuda") else str(requested_text)
            choice.kind = "cuda"
            return choice
        # 没有可用 GPU：不报错而是回退 CPU，把“想要 GPU 却没拿到”的决策权交给调用方。
        choice.warnings.append(
            "device '%s' requested but no CUDA GPU is available; falling back to CPU"
            % requested_text
        )
        return choice

    # 走到这里说明既不是 CPU/MPS，也不是可识别的 CUDA 写法（如 "gpu"、"tpu"）。
    choice.warnings.append(f"unrecognised device {requested_text!r}; using CPU")
    return choice


def device_summary(choice: DeviceChoice) -> dict[str, Any]:
    """把 :class:`DeviceChoice` 转成可 JSON 序列化的 dict，用于运行记录。

    参数：
        choice: :func:`resolve_device` 的返回值。

    返回：
        含 requested / effective / kind / warnings 四个键的新 dict；
        warnings 复制一份列表，调用方后续修改不会影响原对象。

    副作用：无（不写文件；落盘由调用方写进 manifest 事件与阶段摘要）。
    """
    return {
        "requested": choice.requested,
        "effective": choice.effective,
        "kind": choice.kind,
        # list(...) 做浅拷贝，避免把内部列表的引用泄露给调用方。
        "warnings": list(choice.warnings),
    }
