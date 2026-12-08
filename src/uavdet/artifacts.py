"""实验运行目录（run directory）、阶段状态机与原子化产物读写。

职责
----
1. **run 目录契约**：每个实验对应 ``outputs/<run_id>/`` 一个目录，全部产物固定
   落在下面的子结构里（约定见 设计规范 §5）::

       outputs/<run_id>/
         manifest.json            运行清单：配置指纹 + 五个阶段的状态/耗时/摘要
         config_resolved.yaml     本次运行“解析后”的完整配置（可复现的依据）
         environment.json         Python/依赖/设备/GPU 快照
         audit/                   data_manifest.json, dataset_stats.json, issues.csv
         train/                   args.yaml, results.csv, weights/{best,last}.pt, train.log
         evaluation/              metrics.json, per_class.csv, curves.npz, ...
         benchmark/               image_list.json, timings.csv, summary.json
         figures/<tag>/           *.png/*.pdf/*.svg, source_data/, figure_manifest.json
         logs/                    events.jsonl（追加式审计事件流）

   目录布局是**对外契约**：GUI、报告和作图都按相对路径读文件，不自己拼目录，
   所以任何阶段都不许把产物写到别的位置。

2. **阶段状态机**：阶段固定为 ``audit → train → evaluation → benchmark → figures``
   （顺序由 :data:`uavdet.types.STAGE_NAMES` 定义）。状态取值与转换::

       pending ──begin_stage──▶ running ──complete_stage──▶ complete
                                    ├──fail_stage────────▶ failed
                                    ├──interrupt_stage───▶ interrupted
                                    └──skip_stage────────▶ skipped

   两条不变量：
   * 一个阶段**只有在对应 transition 真正跑过之后**才会是 ``complete``；只看磁盘
     上有没有文件不算数（见 :func:`stage_products_ok`，两者都要成立）。
   * 一个“跑完了但含 ``skipped`` 阶段”的 run **不等于**完整 run；论文引用正式
     结果时必须用 ``scope=formal`` 且五阶段全 complete（见 :func:`run_summary`）。

   ``running`` 是唯一可能“悬空”的状态：进程被 kill / 断电时状态会停在 running，
   下一次 :func:`begin_stage` 会先把它改判成 ``interrupted``，让 manifest 记录的
   历史保持诚实，而不是假装那次尝试没发生。

3. **原子写 + 内容哈希**：所有 JSON / 文本都先写同目录临时文件，再用 ``os.replace``
   原子改名，读者永远不会读到写了一半的文件；``sha256_*`` 家族为审计与数据视图
   提供内容指纹（同样的内容 → 同样的 digest → 可以复用缓存）。

输入输出
--------
输入：``RunContext``（只做路径簿记，见 :mod:`uavdet.types`）与解析后的配置 dict。
输出：写盘的 manifest.json / JSON / JSONL 文件，以及本模块返回的普通 dict 摘要。

与其他模块的关系
----------------
* :mod:`uavdet.config` 提供 ``config_digest`` / ``protocol_digest`` /
  ``validate_run_id`` / ``write_resolved_config``，本模块只在函数体内延迟导入它们，
  避免 config ↔ artifacts 的循环导入；
* :mod:`uavdet.data` 的审计结果与数据视图靠本模块的原子写和 SHA256 落盘；
* CLI、GUI、report、figures 只读 manifest 或调用 :func:`run_summary`。

本模块只写 ``outputs/``（以及调用方传入的路径），**永不写原始数据集目录**。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

# 只从 types 取常量与异常类型：types 不依赖 Qt/torch，保证``uavdet --help``、
# ``check``、``plot`` 这类命令在没有深度学习环境的机器上也能导入本模块。
from .types import (
    STAGE_NAMES,
    STAGE_STATUS_COMPLETE,
    STAGE_STATUS_FAILED,
    STAGE_STATUS_INTERRUPTED,
    STAGE_STATUS_PENDING,
    STAGE_STATUS_RUNNING,
    STAGE_STATUS_SKIPPED,
    RunContext,
    RunError,
)

# 对外公开的 API：run 生命周期、阶段 transition、事件记录、原子写与哈希工具。
__all__ = [
    "open_run",
    "read_manifest",
    "list_runs",
    "begin_stage",
    "complete_stage",
    "fail_stage",
    "interrupt_stage",
    "skip_stage",
    "record_event",
    "save_resolved_config",
    "record_environment",
    "run_summary",
    "stage_products_ok",
    "missing_stage_products",
    "write_json_atomic",
    "write_text_atomic",
    "append_jsonl",
    "read_json",
    "read_jsonl",
    "sha256_file",
    "sha256_bytes",
    "sha256_text",
    "sha256_json",
    "file_sha_records",
    "now_iso",
    "utc_stamp",
]

# manifest 结构版本号：字段增删或含义变化时递增，旧 run 可据此被识别并按旧规则读。
MANIFEST_SCHEMA = 1
# manifest 里 events 列表的保留上限（最近的 _MAX_EVENTS 条）。
# 完整历史按追加方式写在 logs/events.jsonl，不会丢；manifest 只留最近若干条，
# 避免清单文件随运行次数无限膨胀、拖慢 GUI 读取和每次 _save_manifest 的写盘。
_MAX_EVENTS = 500


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def now_iso() -> str:
    """本地时区的 ISO-8601 时间戳，供人类阅读的日志与 manifest 时间字段使用。

    返回:
        形如 ``2026-12-08T14:13:25+0800`` 的字符串（``%z`` 不带冒号）。

    说明:
        刻意用**本地时间**而不是 UTC，这样 manifest 里的时间与运行者看到的系统
        时间一致，排障时不用换算。:func:`_elapsed` 按同一格式解析它，两者必须同步改。
    """
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def utc_stamp() -> str:
    """文件名安全的 UTC 时间戳（``20261208T061325Z``）。

    返回:
        紧凑、无冒号和连字符的字符串，可直接拼进文件名/标签而不触发路径问题。

    说明:
        与 :func:`now_iso` 不同，这里用 UTC：生成的文件名在不同时区的机器上
        含义一致，便于跨机器比对。
    """
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def sha256_bytes(data: bytes) -> str:
    """计算字节串的 SHA256（十六进制小写）。

    参数:
        data: 任意字节内容。

    返回:
        64 位十六进制摘要字符串。
    """
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """计算字符串的 SHA256；统一按 UTF-8 编码后再哈希。

    参数:
        text: 任意文本（含中文类名等非 ASCII 内容）。

    返回:
        64 位十六进制摘要字符串。

    说明:
        固定 UTF-8 编码是关键：否则同一文本在不同默认编码的机器上摘要会不同。
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(payload: Any) -> str:
    """计算一个 JSON 兼容对象的“规范化”SHA256。

    参数:
        payload: 可被 ``json.dumps`` 序列化的对象。

    返回:
        64 位十六进制摘要字符串。

    说明:
        ``sort_keys=True`` 消除 dict 键顺序差异，``separators`` 去掉多余空格，
        因此语义相同、写法不同的两个对象会得到同一个摘要；``ensure_ascii=False``
        让中文按原字符参与哈希（与 ``sort_keys`` 一起保证结果跨版本稳定）。
    """
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """流式计算文件的 SHA256，不把整个文件读进内存。

    参数:
        path: 目标文件路径。
        chunk_size: 每次读取的字节数，默认 1 MiB（``1 << 20``）。

    返回:
        64 位十六进制摘要字符串。

    异常:
        OSError: 文件不存在或不可读时由 ``open`` 抛出。

    说明:
        权重文件可能有几十到上百 MB，用 ``iter(lambda: ...)`` 逐块喂给
        hashlib，内存占用恒定在 ``chunk_size`` 量级。
    """
    digest = hashlib.sha256()
    # 以二进制读；read 返回空字节串时迭代结束，是文件读完的自然终止条件。
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha_records(paths: Iterable[str | Path], base: Path | None = None) -> dict[str, str]:
    """为一组文件建立 ``路径 -> sha256`` 映射（只收录真实存在的文件）。

    参数:
        paths: 待计算哈希的文件路径集合。
        base: 可选的基准目录；给了就把 key 转成相对该目录的 POSIX 路径。

    返回:
        dict，key 是相对路径（给了 base 且能相对化时）或原路径字符串，value 是摘要。

    说明:
        相对路径让记录可以跨机器/跨 workspace 移动仍然可读；当文件不在 base 之下
        （``relative_to`` 抛 ``ValueError``）时退回绝对路径，绝不因为路径对不上
        就把这条记录丢掉。目录或不存在路径直接跳过，不做报错。
    """
    records: dict[str, str] = {}
    for raw in paths:
        path = Path(raw)
        # 只处理真实文件：目录、断链、不存在的路径都跳过，让调用方拿到“存在的产物”。
        if not path.is_file():
            continue
        key = str(path)
        if base is not None:
            try:
                # as_posix() 统一成 "/" 分隔，避免 Windows 的 "\\" 混进记录里。
                key = path.resolve().relative_to(base.resolve()).as_posix()
            except ValueError:
                # 不在 base 目录树内（或符号链接解析后跑到别处）：保留原路径更诚实。
                key = str(path)
        records[key] = sha256_file(path)
    return records


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """用“临时文件 + ``os.replace``”原子地写 JSON，读者不会看到半个文件。

    参数:
        path: 目标 JSON 文件路径。
        payload: 任意可 JSON 序列化的对象。

    返回:
        目标 ``Path``。

    异常:
        TypeError / ValueError: payload 不可序列化，或含 NaN/inf
            （``allow_nan=False`` 明确拒绝，避免产出非法 JSON 让下游解析器报错）。

    副作用:
        自动创建父目录；在目标同目录写一个 ``.<name>.<pid>.tmp`` 临时文件，
        然后原子改名；成功时临时文件消失。
    """
    target = Path(path)
    # 父目录可能还不存在（首次写某个子目录），落盘前先建好。
    target.parent.mkdir(parents=True, exist_ok=True)
    # indent=2 便于人工 diff；ensure_ascii=False 保留中文类名；allow_nan=False 让坏数据
    # 当场报错而不是写出 {"map50": NaN} 这种非法 JSON。
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    # 临时文件名带 pid：同一目录被多个进程同时写时不会互相覆盖临时文件。
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    # os.replace 在同一文件系统内是原子操作：目标要么是旧内容，要么是新内容。
    os.replace(tmp, target)
    return target


def write_text_atomic(path: str | Path, text: str) -> Path:
    """原子地写文本文件（与 :func:`write_json_atomic` 同一策略，不做 JSON 序列化）。

    参数:
        path: 目标文件路径。
        text: 要写入的完整文本（调用方负责结尾换行，本函数不追加）。

    返回:
        目标 ``Path``。

    副作用:
        创建父目录；写入同目录 ``.<name>.<pid>.tmp`` 临时文件后 ``os.replace``。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)
    return target


def read_json(path: str | Path, default: Any = None) -> Any:
    """读 JSON 文件；缺失时的行为由 ``default`` 决定。

    参数:
        path: JSON 文件路径。
        default: 文件不存在时返回的兜底值。是 ``None`` 表示“缺失即为错误”。

    返回:
        解析后的 JSON 对象；或文件不存在时的 ``default``。

    异常:
        FileNotFoundError: 文件不存在且 ``default is None``。
        json.JSONDecodeError / OSError: 文件存在但读不了或不是合法 JSON
            （这里**故意不吞**：损坏的 manifest 必须暴露出来）。

    说明:
        “``default=None`` 等于必填”这个约定让调用方用 ``read_json(p, default={})``
        就能表达“可选、缺失当空”，不用额外判断。
    """
    target = Path(path)
    if not target.exists():
        if default is not None:
            return default
        raise FileNotFoundError(str(target))
    with open(target, "r", encoding="utf-8") as handle:
        return json.load(handle)


def append_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    """把若干条记录以 JSON Lines（一行一个对象）追加到文件末尾。

    参数:
        path: 目标 .jsonl 路径。
        rows: 可迭代的 dict 序列；每条会被转成一行。

    返回:
        目标 ``Path``。

    副作用:
        创建父目录；以 ``"a"`` 模式打开（不覆盖已有内容），每条写一行并补 ``\\n``。

    说明:
        只追加、不改写，所以即使进程在写某一行时崩溃，之前的行仍然完整可读；
        ``allow_nan=False`` 与 JSON 写入保持同一严格度。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n")
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSON Lines 文件，返回对象列表。

    参数:
        path: .jsonl 路径。

    返回:
        list[dict]；文件不存在时返回空列表（调用方不用先判断存在性）。

    异常:
        json.JSONDecodeError: 某一行不是合法 JSON（通常是写入被截断的痕迹）。

    说明:
        空行被跳过，所以文件末尾的多余换行不会产生空记录。
    """
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(target, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# run lifecycle
# ---------------------------------------------------------------------------
def _initial_manifest(config: Mapping[str, Any], run_id: str, scope: str,
                      parent_run_id: str | None) -> dict[str, Any]:
    """构造一个全新 run 的 manifest 骨架（还没写盘）。

    参数:
        config: 解析后的完整配置 dict。
        run_id: 运行标识（已通过 ``validate_run_id`` 校验）。
        scope: 运行范围，``formal``（正式）或 ``smoke``（冒烟子集）。
        parent_run_id: 派生 run 指向的父 run；独立运行为 ``None``。

    返回:
        可直接 ``json.dumps`` 的 manifest dict，五个阶段全部处于 ``pending``。

    说明:
        这里同时记录两个指纹，用途不同、缺一不可：
        * ``config_digest`` 覆盖整份解析后配置——只要路径/设备/worker 变了它就变；
        * ``protocol_digest`` 只覆盖“训练协议”（batch/epochs/lr/数据与类别顺序）
          ——它变了就必须换新 run，否则实验结果不可比。
    """
    # 延迟导入：config 模块本身会 import types，但不应在 import 期被 artifacts 反向拉进来。
    from .config import config_digest, protocol_digest

    return {
        "schema": MANIFEST_SCHEMA,
        "run_id": run_id,
        "scope": scope,
        "parent_run_id": parent_run_id,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "config_digest": config_digest(config),
        "protocol_digest": protocol_digest(config),
        "project_name": config["project"]["name"],
        "data_root": config["data"].get("root"),
        # 五个阶段一次性全部登记为 pending：后面任何 transition 都只是改这几块，
        # 不会“临时新增”阶段，manifest 的键集合因此始终可预测。
        "stages": {
            stage: {
                "status": STAGE_STATUS_PENDING,
                "attempts": 0,
                "started_at": None,
                "finished_at": None,
                "duration_s": None,
                "summary": {},
                "error": None,
            }
            for stage in STAGE_NAMES
        },
        "events": [],
    }


def _save_manifest(run: RunContext) -> None:
    """把内存里的 manifest 原子写回 ``manifest.json``。

    参数:
        run: 运行上下文；读写 ``run.manifest`` 与 ``run.manifest_path``。

    副作用:
        先把 ``updated_at`` 刷成当前时间，再整体原子重写文件。

    说明:
        这里**不记 event**：本函数会被 :func:`record_event` 内部调用，若再记事件
        就会递归。事件只由 :func:`record_event` 追加。
    """
    run.manifest["updated_at"] = now_iso()
    write_json_atomic(run.manifest_path, run.manifest)


def record_event(run: RunContext, kind: str, message: str, **data: Any) -> dict[str, Any]:
    """追加一条审计事件（manifest 内 + ``logs/events.jsonl`` 双写）。

    参数:
        run: 运行上下文。
        kind: 事件类型短标识，如 ``created`` / ``stage_start`` / ``config_rebase``。
        message: 人类可读的一句话描述。
        **data: 附加上下文字段（``Path`` 等会被转成 JSON 友好值）。

    返回:
        新增的事件 dict（含 ``at`` / ``kind`` / ``message``，有附加数据时含 ``data``）。

    副作用:
        修改 ``run.manifest["events"]``（超过 :data:`_MAX_EVENTS` 时丢弃最旧的）、
        追加一行到 ``run.logs_dir/events.jsonl``、原子重写 manifest。

    说明:
        两个落点分工：manifest 内是“最近的、给 GUI 快速展示的”子集；
        events.jsonl 是只追加的完整历史，永不截断，便于事后还原时间线。
    """
    event = {"at": now_iso(), "kind": str(kind), "message": str(message)}
    if data:
        # 只对显式传入的附加字段做 JSON 化，避免把任意对象塞进 manifest 导致写盘失败。
        event["data"] = {k: _jsonable(v) for k, v in data.items()}
    events = run.manifest.setdefault("events", [])
    events.append(event)
    if len(events) > _MAX_EVENTS:
        # 只保留最新 _MAX_EVENTS 条：删掉前面超出的部分（切片保留尾部）。
        del events[: len(events) - _MAX_EVENTS]
    run.logs_dir.mkdir(parents=True, exist_ok=True)
    append_jsonl(run.logs_dir / "events.jsonl", [event])
    _save_manifest(run)
    return event


def _jsonable(value: Any) -> Any:
    """把常见非 JSON 对象转成可序列化形式（递归，仅覆盖 Path/序列/Mapping）。

    参数:
        value: 任意值。

    返回:
        ``Path`` → ``str``；list/tuple → list（元素递归转换）；
        Mapping → 键强制为 str 的 dict（值递归转换）；其余原样返回。

    说明:
        这是“尽力而为”的浅层规整：set、dataclass、numpy 标量等未覆盖的类型会
        原样透传，最终由 ``json.dumps`` 抛错——比静默丢弃字段更容易发现问题。
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def open_run(
    config: Mapping[str, Any],
    run_id: str,
    parent_run_id: str | None = None,
) -> RunContext:
    """打开（或创建）``outputs/<run_id>`` 并返回其运行上下文。

    参数:
        config: 解析后的完整配置；``config["project"]["output_root"]`` 决定输出根目录，
            ``config["project"]["workspace_root"]`` 等字段由下游模块使用。
        run_id: 运行标识，只允许 ``[A-Za-z0-9_-]{1,64}``。
        parent_run_id: 可选，标记这是从哪个 run 派生出来的（写进 manifest 供追溯）。

    返回:
        :class:`~uavdet.types.RunContext`，已 ``ensure_dirs`` 并写盘 manifest。

    异常:
        ConfigError: ``run_id`` 非法（由 ``validate_run_id`` 抛出）。
        RunError: 目录里已有 manifest 但训练协议指纹变了；
            或目录存在、非空却没有 manifest（拒绝接管陌生目录）。

    副作用:
        创建 run 目录及其子目录；首次创建时写 ``manifest.json`` 与
        ``config_resolved.yaml``；重开时可能写一份旧配置备份并追加 ``config_rebase`` 事件。
        **绝不删除已有产物。**

    重复打开已有 run 的三种情况:
        * 训练协议（batch/lr/数据/类别顺序）变了 → 报错，要求换新的 ``--run-id``；
        * 只有路径/设备/worker 变了 → 记录 ``config_rebase`` 事件，旧配置留备份；
        * 什么都没变 → 原样返回，已完成的阶段仍然是 complete。
    """
    # 延迟导入同 _initial_manifest：避免 config ↔ artifacts 的导入环。
    from .config import config_digest, protocol_digest, validate_run_id

    # run_id 会直接拼进路径，必须先校验，防止 "../" 之类的越权写入。
    validate_run_id(run_id)
    output_root = Path(config["project"]["output_root"])
    run_dir = output_root / run_id
    scope = str(config.get("scope", "formal"))

    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        # ---- 分支 A：run 已存在，走“重开/续跑”路径 ----
        manifest = read_json(manifest_path)
        # 训练协议变了说明这不是同一次实验：覆盖会污染已有结果，必须让用户换 run_id。
        if manifest.get("protocol_digest") != protocol_digest(config):
            raise RunError(
                f"run '{run_id}' exists with a different training protocol "
                f"(batch/epochs/lr/data/class order changed). Create a new --run-id "
                f"instead of overwriting a finished experiment."
            )
        run = RunContext(run_id=run_id, run_dir=run_dir, config=dict(config),
                         scope=str(manifest.get("scope", scope)), manifest=manifest)
        changed = manifest.get("config_digest") != config_digest(config)
        if changed:
            # Paths/device/workers moved; keep the old resolved config for audit.
            # 只有“非协议”配置变了（换机器、换输出路径、换 worker 数）才允许继续：
            # 旧配置按旧指纹前缀另存一份，保证事后能看出这次运行前后配置差异。
            old_digest = str(manifest.get("config_digest", ""))[:8]
            backup = run_dir / f"config_resolved.{old_digest or 'old'}.yaml"
            if run.resolved_config_path.exists() and not backup.exists():
                # copy2 保留 mtime；not backup.exists() 保证重复重开不会覆盖第一份备份。
                shutil.copy2(run.resolved_config_path, backup)
            save_resolved_config(run, config)
            record_event(
                run,
                "config_rebase",
                "resolved config changed (path/device/workers move); protocol unchanged",
                old_digest=manifest.get("config_digest"),
                new_digest=config_digest(config),
            )
        # 无论是否 rebase，都把 manifest 里的 config_digest 同步成当前配置。
        run.manifest["config_digest"] = config_digest(config)
        run.ensure_dirs()
        _save_manifest(run)
        return run

    if run_dir.exists() and any(run_dir.iterdir()):
        # 有内容但没有 manifest：这不是我们创建的 run（可能是用户手放的目录），
        # 直接报错而不是往里写 manifest 强行“收养”——那会把别人的数据认成实验产物。
        raise RunError(
            f"{run_dir} already exists but has no manifest.json; refusing to adopt an "
            f"unknown directory. Use another --run-id or move it away yourself."
        )

    # ---- 分支 B：全新 run ----
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = _initial_manifest(config, run_id, scope, parent_run_id)
    run = RunContext(run_id=run_id, run_dir=run_dir, config=dict(config),
                     scope=scope, manifest=manifest)
    # 先建齐 audit/train/evaluation/benchmark/logs 子目录，下游阶段不必各自 mkdir。
    run.ensure_dirs()
    # 落盘“解析后的配置”：这是复现实验的唯一权威来源（含 CLI override 的结果）。
    save_resolved_config(run, config)
    # 事件里带上 parent_run_id，派生的 smoke run 能反查到正式 run。
    record_event(run, "created", f"run '{run_id}' created with scope={scope}",
                 parent_run_id=parent_run_id)
    _save_manifest(run)
    return run


def read_manifest(run_dir: str | Path) -> dict[str, Any]:
    """读取某个 run 目录的 ``manifest.json``。

    参数:
        run_dir: run 目录（``outputs/<run_id>``）。

    返回:
        manifest dict。

    异常:
        RunError: 该目录下没有 ``manifest.json``（说明它不是本工具创建的 run）。
        json.JSONDecodeError: manifest 存在但损坏。

    说明:
        所有“目录 → run 摘要”的读取都先过这个检查，避免在非 run 目录上继续操作。
    """
    path = Path(run_dir) / "manifest.json"
    if not path.exists():
        raise RunError(f"no manifest.json in {run_dir}")
    return read_json(path)


def list_runs(output_root: str | Path) -> list[dict[str, Any]]:
    """扫描输出根目录下所有 run，返回按创建时间倒序的摘要列表。

    参数:
        output_root: 输出根目录（通常是 ``outputs/``）。

    返回:
        每个 run 一个 dict：``run_id`` / ``run_dir`` / ``scope`` /
        ``created_at`` / ``updated_at`` / ``stages``（阶段名 → 状态字符串）。
        根目录不存在时返回空列表。

    副作用:
        无（只读）；不创建任何目录。

    说明:
        跳过没有 manifest 的子目录，以及 manifest 解析失败（例如被中途截断）的
        目录——GUI 列历史时不该因为一个坏 run 整体报错。
        ``created_at`` 是 ISO-8601，字符串排序等价于时间排序，故直接倒序即可。
    """
    root = Path(output_root)
    if not root.exists():
        return []
    summaries: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        # 只看目录；顺便跳过 outputs 下的散落文件（如 README、临时文件）。
        if not child.is_dir():
            continue
        manifest_path = child / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            manifest = read_json(manifest_path)
        except (json.JSONDecodeError, OSError):
            # 损坏/不可读的 run 直接跳过：列表要稳，不能因为一个坏目录整页失败。
            continue
        summaries.append(
            {
                "run_id": manifest.get("run_id", child.name),
                "run_dir": str(child),
                "scope": manifest.get("scope", "?"),
                "created_at": manifest.get("created_at"),
                "updated_at": manifest.get("updated_at"),
                "stages": {
                    # 缺失阶段块按 pending 处理，保证返回的键集合对每个 run 都一致。
                    name: (block or {}).get("status", STAGE_STATUS_PENDING)
                    for name, block in (manifest.get("stages") or {}).items()
                },
            }
        )
    summaries.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return summaries


def save_resolved_config(run: RunContext, config: Mapping[str, Any] | None = None) -> Path:
    """把（当前或指定的）配置写成 run 目录里的 ``config_resolved.yaml``。

    参数:
        run: 运行上下文；目标路径取自 ``run.resolved_config_path``。
        config: 要写的配置；省略时写 ``run.config``。

    返回:
        写出的 YAML 路径。

    副作用:
        创建父目录并以原子方式重写 ``config_resolved.yaml``。

    说明:
        具体写盘格式由 :func:`uavdet.config.write_resolved_config` 负责；本函数只是
        “给谁写、写到哪”的薄封装，保持 artifacts 侧 API 统一。
    """
    from .config import write_resolved_config

    return write_resolved_config(config or run.config, run.resolved_config_path)


# ---------------------------------------------------------------------------
# stage transitions
# ---------------------------------------------------------------------------
# 下面一组函数是状态机的**唯一入口**：任何代码都不应直接改
# ``manifest["stages"][...]["status"]``，否则耗时/事件/错误字段会与状态不一致。
# 统一模式：校验阶段名 → 取阶段块 → 检查当前状态是否允许该转换 → 更新字段 →
# 落盘 manifest → 追加事件；返回值都是阶段块的浅拷贝（防止调用方改到内存状态）。
def _require_stage_name(stage: str) -> str:
    """校验阶段名属于 :data:`uavdet.types.STAGE_NAMES` 并原样返回。

    参数:
        stage: 待校验的阶段名。

    返回:
        校验通过的阶段名。

    异常:
        RunError: 名称拼错或不在固定五阶段内（否则会在 manifest 里凭空多出一个
            永远不会被检查的阶段块）。
    """
    if stage not in STAGE_NAMES:
        raise RunError(f"unknown stage {stage!r}; expected one of {list(STAGE_NAMES)}")
    return stage


def begin_stage(run: RunContext, stage: str, allow_repeat: bool = False) -> dict[str, Any]:
    """把 ``stage`` 置为 ``running``，开始一次新的尝试。

    参数:
        run: 运行上下文。
        stage: 阶段名（audit/train/evaluation/benchmark/figures）。
        allow_repeat: 允许重跑已 ``complete`` 的阶段。仅当操作者明确要求重跑
            （例如换一个 figure tag 重新作图）时才传 ``True``。

    返回:
        更新后的阶段块拷贝（含 ``attempts`` / ``started_at`` 等）。

    异常:
        RunError: 阶段名非法；或阶段已 ``complete`` 且未给 ``allow_repeat``。

    副作用:
        重写 manifest；追加 ``stage_start`` 事件；若发现上次遗留的 ``running``
        状态，先追加一条 ``stage_interrupted`` 事件。

    说明:
        “已 complete 就拒绝重跑”是刻意设计：正式结果一旦跑完就不该被无声覆盖，
        要重跑就该换新的 ``--run-id``（或走显式开关）。
        上次进程崩溃留下的 ``running`` 会先被记成 ``interrupted``，
        这样 manifest 里的历史不会假装那次尝试从未发生。
    """
    _require_stage_name(stage)
    # setdefault 链：兼容手工编辑过、缺少 stages 或某阶段块的旧 manifest。
    block = run.manifest.setdefault("stages", {}).setdefault(stage, {})
    status = block.get("status", STAGE_STATUS_PENDING)

    if status == STAGE_STATUS_COMPLETE and not allow_repeat:
        raise RunError(
            f"stage '{stage}' of run '{run.run_id}' is already complete; "
            f"refusing to overwrite it (use a new --run-id, or the explicit "
            f"re-run flag if the command supports it)"
        )
    if status == STAGE_STATUS_RUNNING:
        # 悬空的 running = 上一次进程没走完 transition 就退出了（kill/断电/崩溃）。
        # 先落一个 interrupted 记录并写清原因，再把状态推进到新的一次 running。
        block["status"] = STAGE_STATUS_INTERRUPTED
        block["error"] = "previous process ended while the stage was running"
        record_event(run, "stage_interrupted", f"stage '{stage}' found stale 'running' state")

    block["status"] = STAGE_STATUS_RUNNING
    # attempts 记录“试了几次”，续跑后的统计与排障都依赖它。
    block["attempts"] = int(block.get("attempts") or 0) + 1
    block["started_at"] = now_iso()
    # 新一轮开始，旧一轮的收尾字段必须清空，否则 complete_stage 会算出错误的耗时。
    block["finished_at"] = None
    block["duration_s"] = None
    block["error"] = None
    block["summary"] = {}
    _save_manifest(run)
    record_event(run, "stage_start", f"stage '{stage}' started", attempt=block["attempts"])
    return dict(block)


def complete_stage(run: RunContext, stage: str, **summary: Any) -> dict[str, Any]:
    """把 ``stage`` 标记为 ``complete``，并记录 JSON 安全的摘要。

    参数:
        run: 运行上下文。
        stage: 阶段名。
        **summary: 阶段摘要（如样本数、指标路径等），会被转换成 JSON 友好值后
            存进 manifest 的阶段块。

    返回:
        更新后的阶段块拷贝。

    异常:
        RunError: 阶段名非法；或当前状态不是 ``running``/``pending``
            （``failed``/``interrupted``/``skipped``/``complete`` 都不可直接完成）。

    副作用:
        重写 manifest；追加 ``stage_complete`` 事件（带耗时）。

    说明:
        起点只接受 ``running`` 或 ``pending``；``started_at`` 为空时耗时记 ``None``，
        不会瞎编一个数。``failed``/``interrupted``/``skipped``/``complete`` 一律拒绝，
        保证一个失败的阶段不可能被读成完成。
    """
    _require_stage_name(stage)
    block = run.manifest.setdefault("stages", {}).setdefault(stage, {})
    if block.get("status") not in (STAGE_STATUS_RUNNING, STAGE_STATUS_PENDING):
        raise RunError(
            f"cannot complete stage '{stage}' from status {block.get('status')!r}"
        )
    started = block.get("started_at")
    block["status"] = STAGE_STATUS_COMPLETE
    block["finished_at"] = now_iso()
    # 耗时由 started_at 推算；解析失败时为 None，绝不写入伪造的数值。
    block["duration_s"] = _elapsed(started)
    block["error"] = None
    # summary 必须能进 JSON：Path 之类先转字符串，否则 _save_manifest 会整体失败。
    block["summary"] = {k: _jsonable(v) for k, v in summary.items()}
    _save_manifest(run)
    record_event(run, "stage_complete", f"stage '{stage}' complete",
                 duration_s=block["duration_s"])
    return dict(block)


def fail_stage(run: RunContext, stage: str, error: str) -> dict[str, Any]:
    """把 ``stage`` 标记为 ``failed`` 并保存错误信息。

    参数:
        run: 运行上下文。
        stage: 阶段名。
        error: 失败原因（异常信息或一句话描述），会转成字符串存入 ``error``。

    返回:
        更新后的阶段块拷贝。

    异常:
        RunError: 阶段名非法。

    副作用:
        重写 manifest；追加 ``stage_failed`` 事件。

    说明:
        失败阶段的 ``status`` 明确是 ``failed`` 而不是 ``complete``——审计/报告里
        一个失败的阶段**绝不能读起来像完成了**；``summary`` 保持原样不清空，
        便于看出失败前做到了哪一步。
    """
    _require_stage_name(stage)
    block = run.manifest.setdefault("stages", {}).setdefault(stage, {})
    started = block.get("started_at")
    block["status"] = STAGE_STATUS_FAILED
    block["finished_at"] = now_iso()
    block["duration_s"] = _elapsed(started)
    block["error"] = str(error)
    _save_manifest(run)
    record_event(run, "stage_failed", f"stage '{stage}' failed: {error}")
    return dict(block)


def interrupt_stage(run: RunContext, stage: str, reason: str) -> dict[str, Any]:
    """把 ``stage`` 标记为 ``interrupted``（Ctrl-C / 用户停止 / 机器重启）。

    参数:
        run: 运行上下文。
        stage: 阶段名。
        reason: 中断原因，存进 ``error`` 字段。

    返回:
        更新后的阶段块拷贝。

    异常:
        RunError: 阶段名非法。

    副作用:
        重写 manifest；追加 ``stage_interrupted`` 事件。

    说明:
        与 ``failed`` 区分开：中断通常可续跑，失败通常需要修 bug 或换参数，
        报告里统计“有效运行次数”时不应把中断算成失败。
    """
    _require_stage_name(stage)
    block = run.manifest.setdefault("stages", {}).setdefault(stage, {})
    started = block.get("started_at")
    block["status"] = STAGE_STATUS_INTERRUPTED
    block["finished_at"] = now_iso()
    block["duration_s"] = _elapsed(started)
    block["error"] = str(reason)
    _save_manifest(run)
    record_event(run, "stage_interrupted", f"stage '{stage}' interrupted: {reason}")
    return dict(block)


def skip_stage(run: RunContext, stage: str, reason: str) -> dict[str, Any]:
    """把 ``stage`` 标记为 ``skipped``，表示它明确不属于本次运行。

    参数:
        run: 运行上下文。
        stage: 阶段名。
        reason: 跳过原因，存进 ``summary["reason"]``。

    返回:
        更新后的阶段块拷贝。

    异常:
        RunError: 阶段名非法。

    副作用:
        重写 manifest；追加 ``stage_skipped`` 事件。

    说明:
        与 ``failed`` 的关键区别：``skipped`` 的 ``error`` 被清成 ``None``
        （跳过不是错误），原因进 ``summary``。但 ``skipped`` **不等于** ``complete``：
        :func:`run_summary` 里的 ``is_formal_complete`` 要求五阶段全 complete，
        含跳过阶段的 run 不会被当成完整正式运行。
    """
    _require_stage_name(stage)
    block = run.manifest.setdefault("stages", {}).setdefault(stage, {})
    block["status"] = STAGE_STATUS_SKIPPED
    block["finished_at"] = now_iso()
    # 跳过是“有意的决定”，不是错误：error 清空，原因只放 summary。
    block["error"] = None
    block["summary"] = {"reason": str(reason)}
    _save_manifest(run)
    record_event(run, "stage_skipped", f"stage '{stage}' skipped: {reason}")
    return dict(block)


def _elapsed(started_at: str | None) -> float | None:
    """根据 :func:`now_iso` 格式的起始时间算出已过秒数。

    参数:
        started_at: ``%Y-%m-%dT%H:%M:%S%z`` 格式的时间串，或 ``None``。

    返回:
        秒数（保留 3 位小数，负数被夹到 0）；``started_at`` 为空或无法解析时返回 ``None``。

    说明:
        ``time.strptime`` 解析带 ``%z`` 的时间后，``time.mktime`` 按**本地时区**
        换算成 epoch，与 :func:`now_iso` 用本地时间写戳的约定一致。
        ``max(0.0, ...)`` 防止系统时钟回拨导致负数耗时。
    """
    if not started_at:
        return None
    # 只支持一种格式：时间戳格式由 now_iso 统一产生，多格式会掩盖格式漂移的 bug。
    for fmt in ("%Y-%m-%dT%H:%M:%S%z",):
        try:
            start = time.mktime(time.strptime(started_at, fmt))
            return round(max(0.0, time.time() - start), 3)
        except (ValueError, OverflowError):
            # 格式不符或超出可表示范围：交给下一个格式/最终返回 None，绝不抛。
            continue
    return None


# ---------------------------------------------------------------------------
# environment snapshot
# ---------------------------------------------------------------------------
def _module_version(name: str) -> str | None:
    """尽量读取某个已安装模块的 ``__version__``。

    参数:
        name: 模块导入名（如 ``"torch"`` / ``"cv2"`` / ``"PyQt6"``）。

    返回:
        版本字符串；模块缺失或是 ``__version__`` 为 ``"unknown"`` 时返回 ``None``。
        导入成功但没有版本属性时返回 ``"unknown"``。

    说明:
        任何导入异常都被吞掉：环境快照是“附带信息”，绝不能因为缺一个可选依赖
        就让整个 run 失败。
    """
    try:
        module = __import__(name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "unknown"))


def record_environment(run: RunContext, device: str | None = None) -> dict[str, Any]:
    """采集真实的 Python/依赖/设备/GPU 事实并写进 run 目录的 ``environment.json``。

    参数:
        run: 运行上下文；输出路径取自 ``run.environment_path``。
        device: 本次请求的设备字符串（如 ``"cuda:0"`` / ``"mps"`` / ``"cpu"``），
            原样记录，供事后核对“实际用的是否与请求一致”。

    返回:
        采集到的环境 dict（与写盘内容相同）。

    副作用:
        以原子写方式创建/覆盖 ``environment.json``。

    说明:
        * 各类包版本逐个尽力读取，缺失的不写入 ``packages``；
        * torch 缺失是**允许**的（只作图/只审计的机器），此时 ``torch`` 字段退化为
          ``{"error": "..."}``，不会抛异常；
        * MPS 用 ``getattr(torch.backends, "mps", None)`` 做能力探测，老版本 torch
          没有这个后端时不会 AttributeError；
        * GPU 显存从字节换算成 GiB 并保留两位小数，便于人读。
    """
    info: dict[str, Any] = {
        "recorded_at": now_iso(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {},
        "requested_device": device,
        "torch": None,
        "gpus": [],
    }
    # 只记录本项目实际用到的包；导入失败（未安装）就跳过，不记录空版本。
    for name in ("torch", "torchvision", "ultralytics", "cv2", "numpy", "pandas",
                 "matplotlib", "PIL", "yaml", "PyQt6"):
        version = _module_version(name)
        if version is not None:
            info["packages"][name] = version
    try:
        import torch

        info["torch"] = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": getattr(torch.version, "cuda", None),
            # MPS 后端是老版本 torch 可能没有的对象，先探测再问 is_available。
            "mps_available": bool(getattr(torch.backends, "mps", None)
                                  and torch.backends.mps.is_available()),
            "threads": torch.get_num_threads(),
        }
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                info["gpus"].append(
                    {
                        "index": index,
                        "name": props.name,
                        # total_memory 是字节；1024**3 换算成 GiB 并保留 2 位小数。
                        "total_memory_gb": round(props.total_memory / 1024 ** 3, 2),
                    }
                )
    except Exception as exc:  # torch missing is allowed for plot-only machines
        # 只作图/只审计的机器没有 torch：记下原因即可，不中断运行。
        info["torch"] = {"error": f"{type(exc).__name__}: {exc}"}
    write_json_atomic(run.environment_path, info)
    return info


# ---------------------------------------------------------------------------
# summaries / pipeline helpers
# ---------------------------------------------------------------------------
# 每个阶段“算真正完成”所必需的关键产物（相对 run 目录）。仅凭 manifest 里的
# complete 标记不够——文件可能被手动删掉或移动到别处，下载/拷贝也会丢文件；
# 两者都成立才算该阶段可用。
_STAGE_PRODUCTS: dict[str, tuple[str, ...]] = {
    "audit": ("audit/data_manifest.json", "audit/dataset_stats.json"),
    "train": ("train/results.csv", "train/weights/best.pt"),
    "evaluation": ("evaluation/metrics.json", "evaluation/per_class.csv"),
    "benchmark": ("benchmark/summary.json",),
}


def missing_stage_products(run: RunContext, stage: str,
                           figure_tag: str | None = None) -> list[str]:
    """列出 ``stage`` 缺失的关键产物（相对 run 目录的 POSIX 路径）。

    参数:
        run: 运行上下文。
        stage: 阶段名；未在 :data:`_STAGE_PRODUCTS` 中登记的阶段视为“没有必须产物”。
        figure_tag: 仅 ``figures`` 阶段使用，缺省 ``"v1"``。

    返回:
        缺失文件的相对路径列表；全部存在时返回空列表。

    说明:
        ``figures`` 单独处理：它的产物按标签分目录，判据是
        ``figures/<tag>/figure_manifest.json`` 是否存在，而不是固定文件名。
        返回相对路径而不是绝对路径，是为了让报错能直接指向 run 目录内的位置。
    """
    if stage == "figures":
        tag = figure_tag or "v1"
        rel = f"figures/{tag}/figure_manifest.json"
        return [] if (run.run_dir / rel).exists() else [rel]
    return [rel for rel in _STAGE_PRODUCTS.get(stage, ())
            if not (run.run_dir / rel).exists()]


def stage_products_ok(run: RunContext, stage: str, figure_tag: str | None = None) -> bool:
    """阶段是否“真的完成”：manifest 状态为 complete **且** 关键产物都在磁盘上。

    参数:
        run: 运行上下文。
        stage: 阶段名。
        figure_tag: 仅 ``figures`` 阶段使用。

    返回:
        两者同时成立时 ``True``，否则 ``False``。

    说明:
        这是给“要不要重跑/能不能接着跑”做判断用的；缺产物时返回 ``False``，
        调用方可用 :func:`missing_stage_products` 告诉用户到底缺什么。
    """
    if run.stage_status(stage) != STAGE_STATUS_COMPLETE:
        return False
    return not missing_stage_products(run, stage, figure_tag)


def run_summary(run: RunContext) -> dict[str, Any]:
    """给 GUI / 报告用的紧凑、JSON 安全的运行摘要。

    参数:
        run: 运行上下文。

    返回:
        dict，含 ``run_id`` / ``run_dir`` / ``scope`` / 时间戳、五个阶段的状态块、
        从 ``evaluation/metrics.json`` 摘出的常用指标、图目录标签列表，
        以及 ``is_formal_complete`` 判定。

    副作用:
        只读（不写盘）；文件缺失时用空值兜底，绝不因为缺少 metrics.json 抛错。

    说明:
        :data:`STAGE_NAMES` 是固定五阶段，所以摘要的键集合对每个 run 都一样，
        GUI 无需做存在性判断。
        ``is_formal_complete`` 要求 ``scope == "formal"`` 且 audit/train/
        evaluation/benchmark/figures **五个都 complete**：被跳过的阶段不算完成，
        冒烟 run 也不算——避免把半成品展示成“正式结果”。
    """
    stages = {
        name: {
            "status": run.stage_status(name),
            "attempts": int(run.stage_block(name).get("attempts") or 0),
            "finished_at": run.stage_block(name).get("finished_at"),
            "error": run.stage_block(name).get("error"),
            # 阶段摘要缺失时给空 dict，保证结构稳定。
            "summary": run.stage_block(name).get("summary") or {},
        }
        for name in STAGE_NAMES
    }
    metrics_path = run.evaluation_dir / "metrics.json"
    # 只读取已存在的 metrics；缺失说明评估还没跑完，用空 dict 表示“暂无指标”。
    metrics = read_json(metrics_path, default={}) if metrics_path.exists() else {}
    figure_dirs = sorted(
        p.name for p in (run.run_dir / "figures").glob("*") if p.is_dir()
    ) if (run.run_dir / "figures").exists() else []
    return {
        "run_id": run.run_id,
        "run_dir": str(run.run_dir),
        "scope": run.scope,
        "created_at": run.manifest.get("created_at"),
        "updated_at": run.manifest.get("updated_at"),
        "stages": stages,
        # 只挑报告会用到的指标键，避免把整个 metrics.json 塞进摘要；None 值直接省略。
        "metrics": {
            key: metrics.get(key)
            for key in ("map50", "map50_95", "precision", "recall", "num_images",
                        "num_instances", "split", "status")
            if metrics.get(key) is not None
        },
        "figure_tags": figure_dirs,
        # 正式且五阶段全 complete 才算“完整正式运行”；skipped 不算。
        "is_formal_complete": bool(
            run.scope == "formal"
            and all(run.stage_status(s) == STAGE_STATUS_COMPLETE
                    for s in ("audit", "train", "evaluation", "benchmark", "figures"))
        ),
    }


def tools_summary() -> dict[str, Any]:
    """列出可选工具链的安装情况（供 CLI ``--help`` 的附加信息使用）。

    返回:
        模块名 → 版本字符串（未安装的为 ``None``）。

    说明:
        故意不放进 ``__all__``：它是内部小工具，不属于对外 API 契约。
    """
    return {
        "torch": _module_version("torch"),
        "ultralytics": _module_version("ultralytics"),
        "cv2": _module_version("cv2"),
        "PyQt6": _module_version("PyQt6"),
    }
