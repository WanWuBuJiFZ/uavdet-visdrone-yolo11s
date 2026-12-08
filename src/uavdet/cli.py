"""命令行入口：``python -m uavdet --config <yaml> <command>``。

职责
----
把“命令行参数 + YAML 配置”翻译成一次可审计的运行：解析配置 → 校验 ``run_id``
→ 打开 run 目录 → 按阶段调度（audit → train → evaluation → benchmark →
figures）→ 把成功/失败映射成进程退出码。

输入
----
``argv``（缺省取 ``sys.argv[1:]``）：全局选项 ``--config``、``--override``、
``--data-root``，加一个子命令（check / train / val / benchmark / plot / predict /
pipeline / fetch-weights / info）。

输出
----
* 进程退出码：0 表示成功，7（``EXIT_PARTIAL``）表示图表只生成了一部分，
  130 表示被 Ctrl-C 中断，其余由 ``UAVDetError.exit_code`` 或默认值 1 决定。
* 磁盘产物：本模块自己不写结果，只驱动其他模块写 run 目录（阶段状态、环境
  快照、事件日志、图表清单等）。

关键概念
--------
* **run（运行记录）**：一个 ``run_id`` 对应 ``<output_root>/<run_id>/`` 一个
  目录，由 :func:`uavdet.artifacts.open_run` 创建或校验。
* **stage（阶段）**：audit / train / evaluation / benchmark / figures。进入阶段
  先 :func:`~uavdet.artifacts.begin_stage`，结束按结果调用 complete / fail /
  interrupt，所以即使抛异常，run 目录里也留得下原因。
* **override（参数覆盖）**：``--override SECTION.KEY=VALUE`` 形式的点号键，
  优先级高于 YAML 文件。本文件还会把 ``--device``、``--epochs``、``--conf`` 等
  独立选项翻译成同样的点号键，统一交给 :func:`~uavdet.config.load_config`。
* **audit（数据体检）**：训练前的数据/环境审查。复用结论前必须按数据根、
  期望张数、类别顺序和文件哈希重新核对（见 :func:`_audit_reuse_problems`），
  否则换了数据挂载点也能“通过”审查。

与其他模块的关系
----------------
* :mod:`uavdet.config`：读 YAML、解析覆盖项、校验 ``run_id``。
* :mod:`uavdet.artifacts`：run 目录、阶段状态、事件、环境快照、run 汇总。
* :mod:`uavdet.types`：错误类型；``UAVDetError`` 子类自带 ``exit_code``。
* 重计算栈（torch / Ultralytics / OpenCV / Qt）只在真正需要它的命令内部导入，
  这样 ``--help``、``check``、``plot`` 在没有 GPU、没有 GUI 的机器上也能跑。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

# 包内“轻量”依赖：这里只导入不碰 torch/Ultralytics 的模块，保证 --help 很快。
from . import __version__
from .artifacts import (
    begin_stage,
    complete_stage,
    fail_stage,
    interrupt_stage,
    missing_stage_products,
    open_run,
    record_environment,
    record_event,
    run_summary,
    stage_products_ok,
)
from .config import (
    default_config_path,
    load_config,
    parse_overrides,
    validate_run_id,
)
from .types import (
    DataError,
    EvaluationError,
    RunContext,
    RunError,
    UAVDetError,
    WeightError,
)

__all__ = ["main", "build_parser"]

# 程序名；argparse 用它渲染用法提示（``uavdet --help``）。
PROG = "uavdet"

#: 图表运行时只产出了应有集合中的一部分时使用的退出码（0 之外唯一的“半成功”）。
EXIT_PARTIAL = 7


# ---------------------------------------------------------------------------
# parser / 参数解析
# ---------------------------------------------------------------------------
def _add_common(parser: argparse.ArgumentParser) -> None:
    """给主解析器或某个子命令解析器挂上三个全局选项。

    参数:
        parser: 目标解析器。主解析器与每个子命令解析器都会调用本函数，因此
            ``--config`` 之类既能写在子命令前面，也能写在子命令后面。

    返回:
        None（就地修改 ``parser``）。

    副作用:
        前两个选项用 ``default=argparse.SUPPRESS`` 注册：命令行里没出现时，
        ``Namespace`` 上干脆没有这个属性，于是不会把子命令（或后续合并逻辑）
        已经设好的默认值覆盖掉；读取一方统一用 ``getattr(args, ..., None)``。
    """
    # --config：YAML 路径；SUPPRESS 让“未指定”与“指定为默认值”可区分。
    parser.add_argument("--config", metavar="PATH", default=argparse.SUPPRESS,
                        help="YAML config (defaults to configs/project.yaml)")
    # --override：可重复出现的点号覆盖项，最终由 parse_overrides 解析成字典。
    parser.add_argument("--override", metavar="SECTION.KEY=VALUE", action="append",
                        default=argparse.SUPPRESS,
                        help="dotted config override, repeatable (wins over the file)")
    # --data-root：数据根目录的专用快捷方式，等价于 --override data.root=...
    parser.add_argument("--data-root", metavar="PATH", default=None,
                        help="override data.root (dataset mount point)")


def build_parser() -> argparse.ArgumentParser:
    """构造完整的命令行解析器（主选项 + 9 个子命令）。

    参数:
        无。别名与帮助文本都写死在这里，便于文档和 ``--help`` 保持一致。

    返回:
        :class:`argparse.ArgumentParser`，尚未解析任何参数。

    副作用:
        无（纯构造）。注意本函数不导入任何重计算栈的模块。
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="VisDrone UAV small-object detection: audit, train, evaluate, "
                    "benchmark, plot and infer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m uavdet --config configs/project.yaml check --run-id preflight_001\n"
            "  python -m uavdet --config configs/project.yaml pipeline --run-id formal_001 --device 0\n"
            "  python -m uavdet --config configs/project.yaml plot --run-id formal_001\n"
            "  python -m uavdet.app   # desktop GUI (needs PyQt6)\n"
        ),
    )
    # --version 由 argparse 直接处理：打印后以 SystemExit(0) 结束整个进程。
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    _add_common(parser)
    # dest="command" 是 main() 用来查 _COMMANDS 的键；没有子命令时为 None。
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # -- check：只体检，不训练、不下载；唯一的“写盘”是 run 目录里的审查记录。
    check = sub.add_parser("check", help="audit data/environment, never trains or downloads")
    check.add_argument("--run-id", required=True)  # 必填：决定结果落到哪个 run 目录
    check.add_argument("--device", default=None, help="device recorded in the audit (not used)")
    # --allow-fail：体检失败也返回 0，只用于“先看一眼哪里坏了”的场景。
    check.add_argument("--allow-fail", action="store_true",
                       help="exit 0 even when the audit fails (for inspection only)")
    _add_common(check)

    # -- train：从配置指定的预训练权重开始训练 YOLO11s。
    train = sub.add_parser("train", help="train YOLO11s from the configured pretrained weights")
    train.add_argument("--run-id", required=True)
    train.add_argument("--device", default=None)
    # --resume：从同一个 run 的 last.pt 续训，而不是新开一次训练。
    train.add_argument("--resume", metavar="LAST_PT", default=None,
                       help="resume the same run from its last.pt checkpoint")
    # 以下两个数字选项最终会被翻译成 train.epochs / train.batch 覆盖项。
    train.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    train.add_argument("--batch", type=int, default=None, help="override train.batch")
    _add_common(train)

    # -- val：跑 Ultralytics 原生验证并导出原始数组（供图表使用）。
    val = sub.add_parser("val", help="run the native Ultralytics validation and export raw arrays")
    val.add_argument("--run-id", required=True)
    # 不传 --weights 时用本 run 的 train/weights/best.pt（last.pt 仅告警后兜底）。
    val.add_argument("--weights", default=None,
                     help="weights to evaluate (default: this run's train/weights/best.pt; "
                          "last.pt is used only with a logged warning when best.pt is absent)")
    # --split 只允许 val / test：test 还需要数据侧真的定义了该划分。
    val.add_argument("--split", choices=("val", "test"), default=None)
    val.add_argument("--device", default=None)
    # 复审场景：说明“这份权重是哪次训练来的”，会写进 run 的父子关系。
    val.add_argument("--parent-run-id", default=None,
                     help="run whose training produced --weights (revalidation audits)")
    # --force：允许在已完成的 evaluation 上重跑；默认拒绝并要求新开 run。
    val.add_argument("--force", action="store_true",
                     help="re-run a completed evaluation in the same run (default: refuse; "
                          "prefer a new --run-id with --parent-run-id)")
    _add_common(val)

    # -- benchmark：用固定图片清单做计时基准，指标要和数据内容解耦。
    bench = sub.add_parser("benchmark", help="timing benchmark with a fixed image list")
    bench.add_argument("--run-id", required=True)
    bench.add_argument("--weights", default=None)
    bench.add_argument("--device", default=None)
    bench.add_argument("--images", type=int, default=None, help="override benchmark.num_images")
    bench.add_argument("--force", action="store_true",
                       help="re-run a completed benchmark in the same run (default: refuse)")
    _add_common(bench)

    # -- plot：只读已保存的结果重绘图表，绝不会重新训练或重新推理。
    plot = sub.add_parser("plot", help="regenerate report figures from saved results only")
    plot.add_argument("--run-id", required=True)
    # --figure-tag：figures/ 下的子目录名；换字体/换风格必须换 tag，避免覆盖旧图。
    plot.add_argument("--figure-tag", default=None, help="sub-directory under figures/")
    _add_common(plot)

    # -- predict：无界面的图片推理，用来做部署侧的冒烟检查。
    predict = sub.add_parser("predict", help="headless image inference (deployment check)")
    predict.add_argument("--weights", required=True)  # 这里必须显式给权重，没有默认值
    predict.add_argument("--source", required=True, help="image file or directory")
    predict.add_argument("--out", default=None, help="output directory")
    predict.add_argument("--device", default=None)
    # 下面四项是推理参数，缺省时沿用配置里的 predict.* 值。
    predict.add_argument("--conf", type=float, default=None)
    predict.add_argument("--iou", type=float, default=None)
    predict.add_argument("--max-det", type=int, default=None)
    predict.add_argument("--imgsz", type=int, default=None)
    _add_common(predict)

    # -- pipeline：一条命令跑完 check → train → val → benchmark → plot。
    pipe = sub.add_parser("pipeline", help="check -> train -> val -> benchmark -> plot")
    pipe.add_argument("--run-id", required=True)
    pipe.add_argument("--device", default=None)
    pipe.add_argument("--figure-tag", default=None)
    # dest="continue_"：continue 是 Python 关键字，不能直接当属性名用。
    pipe.add_argument("--continue", dest="continue_", action="store_true",
                      help="skip stages that are complete AND whose products exist")
    pipe.add_argument("--epochs", type=int, default=None)
    pipe.add_argument("--batch", type=int, default=None)
    _add_common(pipe)

    # -- fetch-weights：显式下载官方预训练权重（绝不隐式联网）。
    fetch = sub.add_parser("fetch-weights",
                           help="explicitly download official YOLO11 pretrained weights")
    fetch.add_argument("--name", default="yolo11s.pt")
    # --dir 缺省为 <project.root>/weights，和训练代码查找权重的约定一致。
    fetch.add_argument("--dir", default=None, help="target directory (default: <root>/weights)")
    fetch.add_argument("--force", action="store_true", help="overwrite an existing file")
    _add_common(fetch)

    # -- info：打印解析后的配置、路径与已安装版本，用于排障和报告留档。
    info = sub.add_parser("info", help="print resolved config, paths and installed versions")
    _add_common(info)

    return parser


# ---------------------------------------------------------------------------
# config / run 基础设施
# ---------------------------------------------------------------------------
def _resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    """把命令行选项合并成一份最终配置字典。

    参数:
        args: argparse 解析出的命名空间。所有属性都用 ``getattr(..., None)``
            读取，因为 ``--config`` / ``--override`` 是 SUPPRESS 注册的，可能不存在。

    返回:
        :func:`uavdet.config.load_config` 的返回值：已校验、已合并覆盖项的配置
        （普通 dict，带 ``meta.config_path`` 等元信息）。

    异常:
        文件不存在/缺少必填键/YAML 语法错等由 ``load_config`` 抛出
        ``ConfigError`` 或 ``OSError``；本函数不吞异常。

    副作用:
        读文件（YAML、被 include 的配置链）。不写盘。

    覆盖优先级（低 → 高）::

        代码默认值  <  YAML 文件  <  --override  <  各专用选项（--device 等）
    """
    config_path = getattr(args, "config", None)
    # 有 --config 就按用户给的路径；否则用仓库约定的 configs/project.yaml。
    path = Path(config_path) if config_path else default_config_path()
    # --override 是 append 型选项，可能是 None / 列表；统一解析成点号键字典。
    overrides = parse_overrides(getattr(args, "override", None))
    # --data-root 是 data.root 的语法糖，覆盖同名点号键。
    data_root = getattr(args, "data_root", None)
    if data_root:
        overrides["data.root"] = data_root
    # --device 一次覆盖四个 section：训练、验证、推理、基准用同一个设备。
    device = getattr(args, "device", None)
    if device:
        for section in ("train", "eval", "predict", "benchmark"):
            overrides[f"{section}.device"] = device
    # --epochs / --batch 只影响 train 段；显式转 int 以挡住字符串形式的输入。
    epochs = getattr(args, "epochs", None)
    if epochs is not None:
        overrides["train.epochs"] = int(epochs)
    batch = getattr(args, "batch", None)
    if batch is not None:
        overrides["train.batch"] = int(batch)
    # 推理参数：只有真正传了才覆盖，None 表示“沿用配置文件里的值”。
    for attribute, key in (("conf", "predict.conf"), ("iou", "predict.iou"),
                           ("imgsz", "predict.imgsz")):
        value = getattr(args, attribute, None)
        if value is not None:
            overrides[key] = value
    max_det = getattr(args, "max_det", None)
    if max_det is not None:
        overrides["predict.max_det"] = int(max_det)
    # 基准模式用 --images 覆盖要测的图片张数。
    images = getattr(args, "images", None)
    if images is not None:
        overrides["benchmark.num_images"] = int(images)
    # 最后一次性交给 config 层：类型检查、默认值填充、数据划分校验都在那里做。
    return load_config(path, overrides)


def _run_id(args: argparse.Namespace) -> str:
    """取出并校验 ``--run-id``，返回用作目录名的合法字符串。

    参数:
        args: 命令行的命名空间；``--run-id`` 在需要它的子命令里都是 required。

    返回:
        校验后的 run_id（同一字符串，可能是规范化后的形式）。

    异常:
        ``ConfigError``：格式不合法（含路径分隔符、``..``、非法字符等），
        由 :func:`uavdet.config.validate_run_id` 抛出，随后在 main() 里映射成退出码。
    """
    return validate_run_id(str(getattr(args, "run_id")))


def _log(message: str) -> None:
    """把一行进度打到 stdout，并强制刷新。

    参数:
        message: 已格式化好的单行文本（调用方负责加 ``[train]`` 之类前缀）。

    返回:
        None。

    副作用:
        写 stdout；``flush=True`` 让长任务在管道/重定向下也能实时看到进度。
    """
    print(message, flush=True)


def _audit_or_fail(config: Mapping[str, Any], run: RunContext) -> dict[str, Any]:
    """执行数据集体检并落盘；体检不通过时抛错。

    参数:
        config: 解析后的配置（只读）。
        run: 当前 run 上下文，用于定位 ``audit/`` 输出目录。

    返回:
        体检结果字典（含 ``status`` / ``totals`` / ``splits`` / ``manifest_digest``）。

    异常:
        ``DataError``：``status != "ok"`` 时抛出，消息里带前 5 条问题与
        ``issues.csv`` 的位置。

    副作用:
        写 ``run.audit_dir``（审查 JSON/CSV 等)；
        通过 ``progress=_log`` 把进度打印到 stdout。
    """
    # 延迟导入：data 包会带 numpy/PIL，--help 阶段不需要它们。
    from .data import audit_dataset, save_audit

    audit = audit_dataset(config, progress=_log)
    save_audit(audit, run)
    # 只有 status == "ok" 才算通过；其余状态一律当失败处理。
    if audit["status"] != "ok":
        details = "; ".join(audit.get("failures", [])[:5])
        raise DataError(
            f"dataset audit failed with {len(audit.get('failures') or [])} problem(s): "
            f"{details}{' …' if len(audit.get('failures') or []) > 5 else ''}. "
            f"See {run.audit_dir / 'issues.csv'}"
        )
    return audit


def _audit_reuse_problems(saved: Mapping[str, Any], config: Mapping[str, Any]) -> list[str]:
    """判断已保存的体检结果为什么不能再用于当前数据配置。

    一次体检只对“它当时看到的数据根与内容”有效。换了挂载点/根目录还复用旧
    结论，正是错误云端路径混过审查关卡的典型路径，所以这里重新核对：数据根、
    期望图片张数、类别顺序，以及每个划分里按 image_id 排序后的确定性抽样
    （首、中、末三条）的文件哈希。

    参数:
        saved: :func:`uavdet.data.load_audit` 读出的体检记录。
        config: 当前生效的配置。

    返回:
        问题描述的列表；空列表表示可以安全复用。

    副作用:
        只读文件（对抽样文件做 sha256）。
    """
    from .artifacts import sha256_file

    problems: list[str] = []
    # 1) 数据根必须是同一个目录（resolve 掉符号链接后再比）。
    if Path(str(saved.get("data_root") or "")).resolve() != Path(config["data"]["root"]).resolve():
        problems.append(
            f"data root changed: audit={saved.get('data_root')} now={config['data']['root']}"
        )
    # 2) 期望图片张数：配置里的数字必须与该划分在旧体检里的记录一致。
    expected = saved.get("expected_images") or {}
    for split_key, split_name in (("expected_train_images", config["data"]["train_split"]),
                                  ("expected_val_images", config["data"]["val_split"])):
        if str(config["data"][split_key]) != str(expected.get(str(split_name))):
            problems.append(
                f"expected {split_name} image count changed: audit={expected.get(split_name)} "
                f"now={config['data'][split_key]}"
            )
    # 3) 类别顺序必须一致：索引顺序变了，同一条标签就对应到别的类。
    if list(saved.get("class_names") or []) != list(config["data"]["class_names"]):
        problems.append("class order changed since the audit")
    # 4) 内容抽样：每个 split 里按 image_id 排序后取首/中/末，校验图片与标签哈希。
    entries = list(saved.get("images") or [])
    if entries:
        by_split: dict[str, list[Mapping[str, Any]]] = {}
        for entry in entries:
            by_split.setdefault(str(entry.get("split")), []).append(entry)
        for split, split_entries in by_split.items():
            ordered = sorted(split_entries, key=lambda item: str(item.get("image_id")))
            if not ordered:
                continue
            # 三处抽样足够发现“换了一批图/文件被改写”，又不必哈希整个数据集。
            sample = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
            for entry in sample:
                # 图片与标签各查一次：两者任意一个变了都算内容变化。
                for key, rel in (("image_sha256", entry.get("image_rel")),
                                 ("label_sha256", entry.get("label_rel"))):
                    digest = entry.get(key)
                    if not digest or not rel:
                        continue
                    path = Path(config["data"]["root"]) / str(rel)
                    if not path.is_file():
                        problems.append(f"{split}/{entry.get('image_id')}: {rel} is missing")
                    elif sha256_file(path) != digest:
                        problems.append(f"{split}/{entry.get('image_id')}: {rel} content changed")
    return problems


def _require_audit(config: Mapping[str, Any], run: RunContext) -> dict[str, Any]:
    """取得一份（尽量复用的）体检结果；不满足复用条件就重新体检。

    参数:
        config: 当前配置。
        run: 当前 run。

    返回:
        体检结果字典（复用旧结果或刚跑出来的新结果）。

    异常:
        ``DataError``：重新体检失败时从 :func:`_audit_or_fail` 向上抛。

    副作用:
        可能写 ``run.audit_dir``、追加事件、记录环境快照；并把 audit 阶段标记为
        complete / failed / interrupted。
    """
    from .data import load_audit

    # 只有“已 complete”的 audit 才值得尝试复用；否则直接重跑。
    if run.stage_status("audit") == "complete":
        try:
            saved = load_audit(run)
            # 旧记录自身必须 ok，其余再交给逐项一致性检查。
            problems = _audit_reuse_problems(saved, config) if saved["status"] == "ok" else [
                f"saved audit status is {saved['status']!r}"
            ]
            if not problems:
                return saved
            # 拒绝复用要留痕：事件里记下前 10 条问题，stdout 只打前 3 条。
            record_event(run, "audit_reuse_rejected",
                         "saved audit does not match the current data; re-auditing",
                         problems=problems[:10])
            _log("[audit] saved audit rejected: " + "; ".join(problems[:3]))
        except (DataError, OSError, ValueError) as exc:
            # 旧文件损坏/格式不符：不是致命错误，退回“重新体检”。
            _log(f"[audit] cannot reuse the saved audit ({exc}); re-auditing")
    # allow_repeat=True：同一个 run 里允许重复进入 audit 阶段（复检是正常操作）。
    begin_stage(run, "audit", allow_repeat=True)
    try:
        audit = _audit_or_fail(config, run)
        record_environment(run, config["train"]["device"])
        # 只把摘要写进阶段记录，完整清单在 audit/ 目录里。
        complete_stage(
            run, "audit",
            status="ok",
            manifest_digest=audit["manifest_digest"],
            num_images=audit["totals"]["num_images"],
            num_instances=audit["totals"]["num_instances"],
            splits={split: block["num_images"] for split, block in audit["splits"].items()},
        )
        return audit
    except BaseException as exc:  # 含 KeyboardInterrupt：分别记成 interrupted / failed
        if isinstance(exc, KeyboardInterrupt):
            interrupt_stage(run, "audit", "interrupted by the operator")
        else:
            fail_stage(run, "audit", str(exc))
        raise


def _prepare_view(config: Mapping[str, Any], run: RunContext, audit: Mapping[str, Any]) -> Path:
    """生成（或复用）训练/验证可写的数据集视图，返回其 ``data.yaml`` 路径。

    参数:
        config: 当前配置。
        run: 当前 run（视图目录挂在 run 下面）。
        audit: 体检结果，作为视图的输入清单。

    返回:
        生成的 ``data.yaml`` 的路径，随后传给 Ultralytics。

    副作用:
        写 ``run`` 下的视图目录；追加一条 ``dataset_view`` 事件。
    """
    from .data import prepare_dataset_view

    data_yaml = prepare_dataset_view(audit, run, config)
    record_event(run, "dataset_view", "writable dataset view ready", data_yaml=str(data_yaml))
    return data_yaml


def _refuse_existing_figure_tag(run: RunContext, figure_tag: str) -> None:
    """若该 figure tag 下已有图表清单，则拒绝覆盖。

    必须在任何阶段状态迁移之前调用：一个拼错的 tag 不应该把 figures 阶段
    的状态翻成 running/failed。

    参数:
        run: 当前 run。
        figure_tag: ``figures/`` 下的子目录名。

    返回:
        None（目录里没有清单时）。

    异常:
        ``RunError``：``figure_manifest.json`` 已存在，提示换一个新 tag。
    """
    manifest = run.figures_dir(figure_tag) / "figure_manifest.json"
    if manifest.exists():
        raise RunError(
            f"figures/{figure_tag} already has a figure_manifest.json; refusing to overwrite "
            f"it. Use a new --figure-tag (a style/font change also needs a new tag)."
        )


def _ensure_split_available(config: Mapping[str, Any], split: str) -> None:
    """快速失败：请求的划分必须真的存在于这份数据集里。

    参数:
        config: 当前配置。
        split: 请求的划分名（通常来自 ``--split`` 或 ``eval.split``）。

    返回:
        None（划分存在）。

    异常:
        ``DataError``：划分既不是配置的 train/val，也不在数据侧 ``data.yaml``
        里；错误消息会列出可用划分。

    副作用:
        只读 ``<data.root>/data.yaml``。
    """
    train_split = str(config["data"]["train_split"])
    val_split = str(config["data"]["val_split"])
    # 配置里已声明的 train/val 直接放行，不必读数据侧的 yaml。
    if str(split) in (train_split, val_split):
        return
    import yaml as _yaml

    data_yaml_path = Path(config["data"]["root"]) / "data.yaml"
    available: list[str] = []
    if data_yaml_path.exists():
        payload = _yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
        # 只有 data.yaml 里出现 train/val/test 键，才算这个划分可用。
        available = [key for key in ("train", "val", "test") if key in payload]
    raise DataError(
        f"split {split!r} is not configured for this dataset (available: {available or ['train', 'val']}). "
        f"The shipped VisDrone copy has train/val only; add a 'test' entry to data.yaml, set "
        f"data.val_split, and document the purpose before validating on it."
    )


def _default_weights(run: RunContext) -> Path:
    """返回本 run 该用的权重：优先 ``best.pt``，``last.pt`` 只作兜底且记录告警。

    参数:
        run: 当前 run。

    返回:
        权重文件路径。

    异常:
        ``WeightError``：两个检查点都不存在（还没训练）。

    副作用:
        使用 ``last.pt`` 时打印 warning 并追加一条 ``weights_fallback`` 事件，
        保证“退而求其次”这件事在 run 记录里可审计。
    """
    best = run.train_dir / "weights" / "best.pt"
    if best.exists():
        return best
    last = run.train_dir / "weights" / "last.pt"
    if last.exists():
        message = ("best.pt is missing, so last.pt is used for evaluation; this is NOT the "
                   "checkpoint selection rule of the formal protocol")
        _log(f"[val] warning: {message}")
        record_event(run, "weights_fallback", message, weights=str(last))
        return last
    raise WeightError(
        f"run '{run.run_id}' has no trained weights yet; pass --weights explicitly "
        f"or run the 'train' command first"
    )


# ---------------------------------------------------------------------------
# 各子命令实现（每个 cmd_* 返回进程退出码）
# ---------------------------------------------------------------------------
def cmd_check(args: argparse.Namespace) -> int:
    """``check``：解析设备、跑数据体检，把结论写进 run 目录。

    参数:
        args: 已解析的命令行（``--run-id`` 必填，``--allow-fail`` 可放宽失败）。

    返回:
        0 表示体检通过；``--allow-fail`` 时体检失败也返回 0。

    异常:
        ``DataError``：体检不通过且没给 ``--allow-fail``，由 main() 映射成退出码。

    副作用:
        创建/打开 run 目录；写 audit 结果、设备回退事件与环境快照。
    """
    config = _resolve_config(args)
    run_id = _run_id(args)
    run = open_run(config, run_id)
    from .devices import resolve_device

    # 设备只写进审计记录（check 本身不训练），但回退告警必须留痕。
    choice = resolve_device(config["train"]["device"])
    for warning in choice.warnings:
        _log(f"[check] warning: {warning}")
        record_event(run, "device_fallback", warning,
                     requested=choice.requested, effective=choice.effective)
    _log(f"[check] run={run_id} scope={config['scope']} data={config['data']['root']}")
    try:
        _require_audit(config, run)
    except DataError as exc:
        if args.allow_fail:
            # 仅用于“先看看哪里坏了”：问题已经打印，但退出码仍为 0。
            _log(f"[check] audit failed (allowed): {exc}")
            return 0
        raise
    summary = run_summary(run)
    _log(f"[check] ok — stages: {summary['stages']}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """``train``：先确保体检与数据视图就绪，再调用训练流程。

    参数:
        args: 已解析的命令行；``--resume`` 给定时在同一 run 上续训。

    返回:
        0 表示训练阶段完成。

    异常:
        训练/体检抛出的 ``UAVDetError`` 子类（由 main() 统一映射退出码）。

    副作用:
        写 run 目录（train 阶段状态、权重、日志）；启动 Ultralytics 训练。
    """
    from .training import train_model

    config = _resolve_config(args)
    run_id = _run_id(args)
    # resume 路径先 resolve 成绝对路径，避免相对 cwd 的歧义。
    resume = Path(args.resume).resolve() if args.resume else None
    run = open_run(config, run_id)
    _log(f"[train] run={run_id} scope={config['scope']} resume={resume or 'no'}")
    audit = _require_audit(config, run)
    _prepare_view(config, run, audit)
    # 续训允许重复进入 train 阶段；全新训练则不允许覆盖已完成的阶段。
    begin_stage(run, "train", allow_repeat=bool(resume))
    try:
        result = train_model(config, run, resume=resume)
        complete_stage(run, "train", **result)
        _log(f"[train] complete — best={result.get('best_weights')} epochs={result.get('epochs_done')}")
        return 0
    except BaseException as exc:
        # 中断与失败分开记录：前者说明是人为 Ctrl-C，后者带异常文本。
        if isinstance(exc, KeyboardInterrupt):
            interrupt_stage(run, "train", "interrupted by the operator")
        else:
            fail_stage(run, "train", str(exc))
        raise


def cmd_val(args: argparse.Namespace) -> int:
    """``val``：在指定划分上评估一份权重，并导出原始数组供图表使用。

    参数:
        args: 已解析的命令行；``--weights`` 缺省用本 run 的 ``best.pt``，
            ``--split`` 缺省用 ``config["eval"]["split"]``，``--force`` 允许重跑。

    返回:
        0 表示评估完成（已写入 mAP 等指标）。

    异常:
        ``RunError``：run 里已有完成的 evaluation 且没给 ``--force``。
        ``DataError``：请求了数据集里不存在的划分。
        ``WeightError``：找不到可用权重。

    副作用:
        写 run 目录（evaluation 阶段状态、指标 JSON、原始数组）。
    """
    from .evaluation import evaluate_model

    config = _resolve_config(args)
    run_id = _run_id(args)
    # parent_run_id 会写进 run 的元信息，用于复审时追溯权重来源。
    run = open_run(config, run_id, parent_run_id=getattr(args, "parent_run_id", None))
    if run.stage_complete("evaluation") and not getattr(args, "force", False):
        raise RunError(
            f"run '{run_id}' already has a complete evaluation. Re-validate in a NEW run "
            f"(python -m uavdet ... val --run-id reval_002 --weights ... "
            f"--parent-run-id {run_id}); pass --force only for an explicitly recorded re-run."
        )
    if args.split:
        # --split 属于 eval 段：重新加载配置，把 eval.split 作为额外覆盖项带上。
        # 这里用 meta.config_path 回到同一个文件，保证其余覆盖项（如 --override）可重放。
        config = load_config(
            Path(config["meta"]["config_path"]),
            _collect_overrides(args, extra={"eval.split": args.split}),
        )
    _ensure_split_available(config, config["eval"]["split"])
    audit = _require_audit(config, run)
    data_yaml = _prepare_view(config, run, audit)
    # --weights 显式给了就用它（resolve 成绝对路径），否则走 best.pt / last.pt 兜底。
    weights = Path(args.weights).resolve() if args.weights else _default_weights(run)
    _log(f"[val] run={run_id} weights={weights} split={config['eval']['split']}")
    begin_stage(run, "evaluation", allow_repeat=bool(getattr(args, "force", False)))
    try:
        result = evaluate_model(config, run, weights, split=config["eval"]["split"],
                                data_yaml=data_yaml)
        complete_stage(run, "evaluation", **result)
        _log(f"[val] done — mAP50={result.get('map50'):.4f} mAP50-95={result.get('map50_95'):.4f} "
             f"images={result.get('num_images')}")
        return 0
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            interrupt_stage(run, "evaluation", "interrupted by the operator")
        else:
            fail_stage(run, "evaluation", str(exc))
        raise


def cmd_benchmark(args: argparse.Namespace) -> int:
    """``benchmark``：用固定图片清单测推理时延（mean / p95 / fps）。

    参数:
        args: 已解析的命令行；``--images`` 覆盖 ``benchmark.num_images``，
            ``--force`` 允许在已完成的 benchmark 上重跑。

    返回:
        0 表示基准完成。

    异常:
        ``RunError``：已是完成的 benchmark 且没给 ``--force``。
        ``WeightError``：找不到可用权重。

    副作用:
        写 run 目录（benchmark 阶段状态与计时结果）。
    """
    from .benchmark import run_benchmark

    config = _resolve_config(args)
    run_id = _run_id(args)
    run = open_run(config, run_id)
    if run.stage_complete("benchmark") and not getattr(args, "force", False):
        raise RunError(
            f"run '{run_id}' already has a complete benchmark; use a new --run-id (or --force "
            f"for an explicitly recorded re-run)."
        )
    audit = _require_audit(config, run)
    data_yaml = _prepare_view(config, run, audit)
    weights = Path(args.weights).resolve() if args.weights else _default_weights(run)
    _log(f"[benchmark] run={run_id} weights={weights}")
    begin_stage(run, "benchmark", allow_repeat=bool(getattr(args, "force", False)))
    try:
        result = run_benchmark(config, run, weights, data_yaml=data_yaml)
        complete_stage(run, "benchmark", **result)
        _log(f"[benchmark] mean={result.get('mean_ms'):.2f} ms "
             f"p95={result.get('p95_ms'):.2f} ms fps={result.get('fps'):.1f}")
        return 0
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            interrupt_stage(run, "benchmark", "interrupted by the operator")
        else:
            fail_stage(run, "benchmark", str(exc))
        raise


def cmd_plot(args: argparse.Namespace) -> int:
    """``plot``：只读已保存的结果重绘报告图表。

    参数:
        args: 已解析的命令行；``--figure-tag`` 缺省取 ``config["figures"]["tag"]``。

    返回:
        0 表示全部图表生成成功；``EXIT_PARTIAL``（7）表示只产出了应有集合的一部分。

    异常:
        ``RunError``：该 tag 下已有图表清单，拒绝覆盖。

    副作用:
        写 ``figures/<tag>/`` 与 figures 阶段状态；不训练、不推理。
    """
    from .report import build_figures

    config = _resolve_config(args)
    run_id = _run_id(args)
    run = open_run(config, run_id)
    figure_tag = args.figure_tag or config["figures"]["tag"]
    _log(f"[plot] run={run_id} tag={figure_tag}")
    # 先查 tag 再动阶段状态：拼错 tag 不该把阶段翻成 running。
    _refuse_existing_figure_tag(run, figure_tag)
    begin_stage(run, "figures", allow_repeat=True)
    try:
        result = build_figures(run, figure_tag=figure_tag)
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            interrupt_stage(run, "figures", "interrupted by the operator")
        else:
            fail_stage(run, "figures", str(exc))
        raise
    status = result.get("status")
    if status == "ok":
        # 图表对象本身不进阶段 JSON（不可序列化/太大），只存可序列化的元信息。
        complete_stage(run, "figures", **{k: v for k, v in result.items() if k != "figures"})
        _log(f"[plot] {len(result.get('produced') or [])} figure(s) written to "
             f"{run.figures_dir(figure_tag)}")
        return 0
    # 没全成：阶段记 fail，但逐条列出缺了哪张图、为什么，并返回“半成功”退出码。
    fail_stage(run, "figures", f"figure status={status}; missing={result.get('missing')}")
    _log(f"[plot] incomplete: status={status}")
    for item in result.get("missing") or []:
        _log(f"  missing {item.get('figure_id')}: {item.get('reason')}")
    return EXIT_PARTIAL


def cmd_predict(args: argparse.Namespace) -> int:
    """``predict``：无界面批量图片推理（部署侧冒烟检查）。

    参数:
        args: 已解析的命令行；``--weights`` 与 ``--source`` 必填，其余推理参数
            缺省沿用配置 ``predict.*``。

    返回:
        0 表示推理完成，结果已写到输出目录。

    异常:
        ``UAVDetError``：``--source`` 不存在，或其下找不到任何图片。

    副作用:
        创建输出目录（缺省 ``<output_root>/predict/<时间戳>``）并写入标注图/CSV；
        实例化并关闭 :class:`~uavdet.inference.Detector`（加载 torch 模型）。
    """
    from .inference import Detector, save_predictions

    config = _resolve_config(args)
    weights = Path(args.weights).resolve()
    # 命令行显式给的推理参数优先；None 表示“让 InferenceOptions.from_config 用配置值”。
    options_overrides = {
        "conf": args.conf, "iou": args.iou, "max_det": args.max_det, "imgsz": args.imgsz,
        "device": config["predict"]["device"],
    }
    from .types import InferenceOptions

    options = InferenceOptions.from_config(
        config, "predict", **{k: v for k, v in options_overrides.items() if v is not None}
    )
    # 没给 --out 时用时间戳目录，避免两次推理互相覆盖。
    out_dir = Path(args.out) if args.out else Path(config["project"]["output_root"]) / "predict" / time.strftime("%Y%m%dT%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Path(args.source)
    if not source.exists():
        raise UAVDetError(f"--source does not exist: {source}")
    # 单个文件直接算一张；目录则递归收集受支持的图片后缀（排序保证可复现）。
    images = [source] if source.is_file() else sorted(
        p for p in source.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )
    if not images:
        raise UAVDetError(f"no images found under {source}")
    _log(f"[predict] weights={weights} images={len(images)} conf={options.conf} "
         f"iou={options.iou} max_det={options.max_det} imgsz={options.imgsz}")
    detector = Detector(weights, device=options.device)
    try:
        results = save_predictions(detector, images, out_dir, options)
    finally:
        # 无论成功与否都释放模型/显存；finally 保证异常路径不泄漏。
        detector.close()
    _log(f"[predict] wrote {len(results)} result(s) to {out_dir}")
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    """``pipeline``：按 audit → train → evaluation → benchmark → figures 顺序跑完。

    参数:
        args: 已解析的命令行；``--continue`` 表示跳过“阶段已完成且产物齐全”的
            阶段，``--figure-tag`` 指定图表子目录。

    返回:
        0 表示整条流水线完成；``EXIT_PARTIAL``（7）表示图表只完成一部分。

    异常:
        ``RunError``：``--continue`` 时发现阶段标记完成但产物缺失（绝不重写）；
        正式（formal）范围内验证张数或基准张数不足时抛
        ``EvaluationError`` / ``UAVDetError``，该阶段不会被标成完成。

    副作用:
        完整写 run 目录（各阶段状态、权重、指标、图表）；按需启动 torch 训练与验证。
    """
    from .benchmark import run_benchmark
    from .evaluation import evaluate_model
    from .report import build_figures
    from .training import train_model

    config = _resolve_config(args)
    run_id = _run_id(args)
    run = open_run(config, run_id)
    figure_tag = args.figure_tag or config["figures"]["tag"]
    _log(f"[pipeline] run={run_id} scope={config['scope']} continue={args.continue_}")

    # 阶段固定顺序推进；--continue 先做一次“产物完整性”预检，不合格立刻报错。
    planned = ["audit", "train", "evaluation", "benchmark", "figures"]
    if args.continue_:
        for stage in planned:
            if run.stage_status(stage) != "complete":
                continue
            missing = missing_stage_products(run, stage, figure_tag)
            if not missing:
                _log(f"[pipeline] stage '{stage}' already complete with all products — skipping")
                continue
            # 完成但产物缺失 = 磁盘被改动过：拒绝静默重跑，把决定权交回操作者。
            raise RunError(
                f"stage '{stage}' is marked complete but its product(s) {missing} are missing. "
                f"--continue never rewrites a completed stage: restore the file(s), or start a "
                f"new run for that stage."
            )

    # 1. audit：--continue 且产物齐全则跳过，但无论如何都要拿到 audit 结果做视图。
    if not (args.continue_ and stage_products_ok(run, "audit")):
        _require_audit(config, run)
        _log("[pipeline] audit complete")
    audit = _require_audit(config, run)
    data_yaml = _prepare_view(config, run, audit)

    # 2. train：这里没有 --resume，所以用 begin_stage 的非重复语义。
    if not (args.continue_ and stage_products_ok(run, "train")):
        begin_stage(run, "train")
        try:
            result = train_model(config, run)
            complete_stage(run, "train", **result)
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                interrupt_stage(run, "train", "interrupted by the operator")
            else:
                fail_stage(run, "train", str(exc))
            raise
        _log("[pipeline] train complete")
    else:
        _log("[pipeline] train stage reused")

    # 训练“成功但没产出 best.pt”也算异常，后面所有阶段都依赖这份权重。
    weights = run.train_dir / "weights" / "best.pt"
    if not weights.exists():
        raise WeightError(f"training finished without {weights}")

    # 3. evaluation：formal 范围要求验证集张数必须完整，否则该阶段不标完成。
    if not (args.continue_ and stage_products_ok(run, "evaluation")):
        begin_stage(run, "evaluation")
        try:
            result = evaluate_model(config, run, weights, split=config["eval"]["split"],
                                    data_yaml=data_yaml)
            expected = int(config["data"]["expected_val_images"])
            if config["scope"] == "formal" and int(result.get("num_images") or 0) != expected:
                raise EvaluationError(
                    f"formal pipeline requires a complete validation over {expected} images, but "
                    f"{result.get('num_images')} were evaluated; the stage is not complete"
                )
            complete_stage(run, "evaluation", **result)
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                interrupt_stage(run, "evaluation", "interrupted by the operator")
            else:
                fail_stage(run, "evaluation", str(exc))
            raise
        _log("[pipeline] evaluation complete")
    else:
        _log("[pipeline] evaluation stage reused")

    # 4. benchmark：formal 范围要求固定清单的图片全部可用。
    if not (args.continue_ and stage_products_ok(run, "benchmark")):
        begin_stage(run, "benchmark")
        try:
            result = run_benchmark(config, run, weights, data_yaml=data_yaml)
            # requested/available 只有新版基准会返回，旧结果用 num_images 兜底。
            requested = int(result.get("requested_images") or result.get("num_images") or 0)
            available = int(result.get("available_images") or result.get("num_images") or 0)
            if config["scope"] == "formal" and available < requested:
                raise UAVDetError(
                    f"formal pipeline requires the fixed benchmark list ({requested} images) but "
                    f"the dataset view only has {available}; the stage is not complete"
                )
            complete_stage(run, "benchmark", **result)
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                interrupt_stage(run, "benchmark", "interrupted by the operator")
            else:
                fail_stage(run, "benchmark", str(exc))
            raise
        _log("[pipeline] benchmark complete")
    else:
        _log("[pipeline] benchmark stage reused")

    # 5. figures：可重复生成，所以 --continue 只跳过“产物齐全 + tag 匹配”的情况。
    if args.continue_ and stage_products_ok(run, "figures", figure_tag):
        _log(f"[pipeline] figures stage reused (tag '{figure_tag}')")
        _log("[pipeline] complete")
        return 0
    _refuse_existing_figure_tag(run, figure_tag)
    begin_stage(run, "figures", allow_repeat=True)
    try:
        result = build_figures(run, figure_tag=figure_tag)
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            interrupt_stage(run, "figures", "interrupted by the operator")
        else:
            fail_stage(run, "figures", str(exc))
        raise
    if result.get("status") != "ok":
        # 部分完成：记 fail + 列缺失项，返回 7，而不是假装成功。
        fail_stage(run, "figures", f"status={result.get('status')}")
        for item in result.get("missing") or []:
            _log(f"[pipeline] missing figure {item.get('figure_id')}: {item.get('reason')}")
        return EXIT_PARTIAL
    complete_stage(run, "figures", **{k: v for k, v in result.items() if k != "figures"})
    _log(f"[pipeline] complete — {len(result.get('produced') or [])} figure(s) in "
         f"{run.figures_dir(figure_tag)}")
    return 0


def cmd_fetch_weights(args: argparse.Namespace) -> int:
    """``fetch-weights``：显式下载官方 YOLO11 预训练权重。

    参数:
        args: 已解析的命令行；``--name`` 缺省 ``yolo11s.pt``，``--dir`` 缺省
            ``<project.root>/weights``，``--force`` 允许覆盖已存在的文件。

    返回:
        0 表示权重已在位（已存在或刚下载成功）。

    异常:
        ``WeightError``：下载失败；此时不会留下占位文件，避免“随机初始化”被当成
        预训练权重误用。

    副作用:
        联网下载、写权重文件，并打印 sha256 便于记录。
    """
    config = _resolve_config(args)
    name = str(args.name)
    # 允许只写 yolo11s，自动补 .pt 后缀。
    if not name.endswith(".pt"):
        name = f"{name}.pt"
    target_dir = Path(args.dir) if args.dir else Path(config["project"]["root"]) / "weights"
    target = target_dir / name
    if target.exists() and not args.force:
        from .artifacts import sha256_file

        _log(f"[fetch-weights] already present: {target} sha256={sha256_file(target)}")
        return 0
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded = _download_pretrained(name, target_dir)
    if downloaded is None:
        raise WeightError(
            f"could not download {name}. No file was created, so no random-initialised "
            f"'pretrained' run can happen by accident. Place the official weights at "
            f"{target} manually and re-run."
        )
    from .artifacts import sha256_file

    _log(f"[fetch-weights] downloaded {downloaded} sha256={sha256_file(downloaded)}")
    return 0


def _download_pretrained(name: str, target_dir: Path) -> Path | None:
    """借 Ultralytics 自己的资源解析器下载官方 YOLO11 权重。

    参数:
        name: 权重文件名（如 ``yolo11s.pt``）。
        target_dir: 目标目录，最终文件统一放到这里。

    返回:
        目标文件路径；任何一步失败都返回 ``None``（调用方据此抛 ``WeightError``）。

    副作用:
        联网下载；必要时把文件复制到 ``target_dir``，并清理落错位置（cwd）的副本。
    """
    try:
        from ultralytics.utils.downloads import attempt_download_asset
    except Exception as exc:  # pragma: no cover - 需要 ultralytics
        _log(f"[fetch-weights] ultralytics download helper unavailable: {exc}")
        return None
    try:
        path = attempt_download_asset(name)
    except Exception as exc:
        # 下载失败不是崩溃：返回 None，由上层给出可照做的提示。
        _log(f"[fetch-weights] download failed: {exc}")
        return None
    source = Path(str(path))
    if not source.exists():
        return None
    target = target_dir / name
    # attempt_download_asset 可能在别处返回已有文件；只有位置不同才复制。
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
        # Ultralytics 找不到目标目录时会下到 cwd；别留下第二份 19 MB 的副本。
        if source.parent.resolve() == Path.cwd().resolve():
            source.unlink(missing_ok=True)
    return target


def cmd_info(args: argparse.Namespace) -> int:
    """``info``：把解析后的配置、工具版本与已有 run 列表打成 JSON 打印。

    参数:
        args: 已解析的命令行（只需要全局选项）。

    返回:
        0（始终成功，除非配置本身加载失败）。

    副作用:
        只读：读配置、探测工具版本、列 run 目录；把 JSON 写到 stdout。
    """
    from .artifacts import tools_summary

    config = _resolve_config(args)
    # 一次性打包成结构化 JSON，便于贴进报告或 diff 两次环境。
    payload = {
        "uavdet_version": __version__,
        "scope": config["scope"],
        "config": config,
        "tools": tools_summary(),
        "runs": None,
    }
    from .artifacts import list_runs

    # runs 单独填：list_runs 需要 output_root，而它来自刚解析好的 config。
    payload["runs"] = list_runs(config["project"]["output_root"])
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------------------
# 分发与退出码映射
# ---------------------------------------------------------------------------
# 子命令名 → 处理函数的唯一映射；main() 用它把 dest="command" 落到具体实现。
_COMMANDS = {
    "check": cmd_check,
    "train": cmd_train,
    "val": cmd_val,
    "benchmark": cmd_benchmark,
    "plot": cmd_plot,
    "predict": cmd_predict,
    "pipeline": cmd_pipeline,
    "fetch-weights": cmd_fetch_weights,
    "info": cmd_info,
}


def _collect_overrides(args: argparse.Namespace, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """收集本次调用的全部覆盖项（用于需要重新加载配置的场景）。

    与 :func:`_resolve_config` 的区别：这里只返回覆盖字典，不加载文件，方便
    调用方用同一个配置文件路径再叠加 ``extra``（例如 ``val --split``）。

    参数:
        args: 命令行命名空间。
        extra: 额外的点号键覆盖项，优先级最高。

    返回:
        ``{SECTION.KEY: value}`` 形式的覆盖字典。
    """
    overrides = parse_overrides(getattr(args, "override", None))
    # 与 _resolve_config 保持同一套映射规则，避免两处行为漂移。
    if getattr(args, "data_root", None):
        overrides["data.root"] = args.data_root
    if getattr(args, "device", None):
        for section in ("train", "eval", "predict", "benchmark"):
            overrides[f"{section}.device"] = args.device
    for key, value in (extra or {}).items():
        overrides[key] = value
    return overrides


def main(argv: Sequence[str] | None = None) -> int:
    """命令行总入口：解析参数、分发子命令、把异常映射成退出码。

    参数:
        argv: 参数列表；``None`` 表示用 ``sys.argv[1:]``（``__main__`` 的行为）。

    返回:
        进程退出码：

        * ``0``：成功，或只打印了帮助（没有子命令）；
        * ``handler`` 的返回值（如 ``EXIT_PARTIAL = 7``）；
        * ``UAVDetError.exit_code``（缺省 1）：业务错误，如数据/权重/run 问题；
        * ``1``：``FileNotFoundError``（缺文件）；
        * ``130``：用户 Ctrl-C 中断（shell 对 SIGINT 的惯例退出码）。

    异常:
        正常路径不向外抛异常；只有 ``parser.error``（未知命令）会以
        ``SystemExit`` 结束进程。

    副作用:
        打印帮助或错误到 stdout/stderr；真正写盘的动作都在各 ``cmd_*`` 里。
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    # 没给子命令：打印帮助并正常退出，避免“什么也没发生”的困惑。
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    handler = _COMMANDS.get(args.command)
    if handler is None:  # pragma: no cover - argparse 已经保证不会走到这里
        parser.error(f"unknown command {args.command}")
    # --config 是 SUPPRESS 注册的：没显式给就补上项目默认路径。
    if not getattr(args, "config", None):
        args.config = str(default_config_path())
    try:
        return int(handler(args) or 0)
    except UAVDetError as exc:
        # 业务错误：类型名本身就是最有用的上下文（DataError / WeightError / ...），
        # 退出码优先取异常自带的 exit_code，没有就用 1。
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return int(getattr(exc, "exit_code", 1))
    except FileNotFoundError as exc:
        # 缺文件是最常见的环境问题，单独给一行更直观的提示。
        print(f"[error] missing file: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        # Ctrl-C：按 shell 惯例返回 130（= 128 + SIGINT）。
        print("[error] interrupted", file=sys.stderr)
        return 130
