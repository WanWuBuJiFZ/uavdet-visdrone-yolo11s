# 本模块只依据“已落盘的运行产物”出图：不加载模型、不碰 CUDA/Qt、不跑推理。
# 注意：tests/test_figures.py 会剥掉 # 注释后检查源码，因此本文件的 docstring
# 与所有字符串字面量必须保持英文，中文只能写在这种 # 注释里。
"""Build the report figure set from saved run artefacts only.

``build_figures`` never loads a model, never touches CUDA/Qt and never runs
inference: it reads the audit JSON, ``train/results.csv``, ``evaluation/*`` and
the recorded predictions, calls the figure renderers and writes:

* ``figures/<tag>/*.png``/``*.pdf``/``*.svg``
* ``figures/<tag>/source_data/`` — the exact numbers plotted
* ``figures/<tag>/figure_manifest.json`` — full provenance per figure
* ``figures/<tag>/figure_index.md`` — human index with neutral caption templates

Missing inputs are reported (``data_status="missing"``), never replaced by a
blank figure, and make the run non-``ok``. Artefacts from another scope (a smoke
run's metrics inside a formal report) are refused instead of being mixed in.
"""

from __future__ import annotations

# 标准库：数据类、路径与类型标注
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

# 同包内部依赖：原子读写、时间戳、文件哈希记录
from .artifacts import (
    file_sha_records,
    now_iso,
    read_json,
    write_json_atomic,
    write_text_atomic,
)
# 绘图基础设施：样式版本、单图记录类型、缺失/软件版本辅助函数
from .plotting import STYLE_VERSION, FigureRecord, missing_record, software_versions
# 四个绘图分组模块：每组的 render(run, out_dir) 返回一组图记录
from .plotting import cases as cases_plots
from .plotting import dataset as dataset_plots
from .plotting import evaluation as evaluation_plots
from .plotting import training as training_plots
from .types import RunContext, RunError

# 本模块对外导出的公开接口
__all__ = ["build_figures", "FIGURE_META", "figure_manifest", "read_figure_manifest"]

#: figure id -> (output basename, title, manuscript section)
#: 这里是全部 12 张图的“总目录”：id、文件名主干、标题与建议章节都由此单一来源
#: 决定，renderer 只负责画，不负责起名。
FIGURE_META: dict[str, tuple[str, str, str]] = {
    "F01": ("class_distribution", "Ground-truth instances per class and split", "Dataset"),
    "F02": ("object_size_distribution", "Relative object area distribution", "Dataset"),
    "F03": ("objects_per_image", "Objects per image (train vs val)", "Dataset"),
    "F04": ("loss_curves", "Training and validation losses", "Training analysis"),
    "F05": ("map_curves", "mAP during training", "Training analysis"),
    "F06": ("precision_recall_epochs", "Precision and recall during training", "Training analysis"),
    "F07": ("per_class_ap", "Per-class AP@0.5 and AP@0.5:0.95", "Results"),
    "F08": ("confusion_matrix", "Confusion matrix (counts and GT-normalised)", "Results"),
    "F09": ("pr_curve", "Precision-recall curves", "Results"),
    "F10": ("f1_confidence", "F1 versus confidence", "Results"),
    "F11": ("successful_cases", "Successful detections at conf=0.25", "Qualitative results"),
    "F12": ("failure_cases", "Missed, false and crowded detections at conf=0.25", "Qualitative results"),
}

#: module -> figure ids it renders
#: id 到绘图模块的反向索引，用于“某个模块渲染失败/不适用”时补齐对应记录。
MODULE_FIGURES: dict[str, tuple[str, ...]] = {
    "dataset": ("F01", "F02", "F03"),
    "training": ("F04", "F05", "F06"),
    "evaluation": ("F07", "F08", "F09", "F10"),
    "cases": ("F11", "F12"),
}


@dataclass
class _Module:
    """A figure group: its name and the renderer that produces it."""

    name: str
    render: Callable[[RunContext, Path], list[dict[str, Any]]]


# 绘图模块的固定执行顺序；顺序决定 manifest 里 records 的排列
_MODULES: tuple[_Module, ...] = (
    _Module("dataset", dataset_plots.render),
    _Module("training", training_plots.render),
    _Module("evaluation", evaluation_plots.render),
    _Module("cases", cases_plots.render),
)


def figure_manifest(run: RunContext, figure_tag: str = "v1") -> dict[str, Any]:
    """Read the saved figure manifest of one run.

    Args:
        run: Run whose artefacts are read.
        figure_tag: Figure directory tag (``figures/<tag>/``).

    Returns:
        The decoded ``figure_manifest.json`` payload.

    Raises:
        RunError: when this run has no manifest for the requested tag.
    """
    path = run.figures_dir(figure_tag) / "figure_manifest.json"
    if not path.exists():
        raise RunError(f"no figure manifest for tag '{figure_tag}' in {run.run_dir}")
    return read_json(path)


def read_figure_manifest(run: RunContext, figure_tag: str = "v1") -> dict[str, Any]:
    """Convenience alias of :func:`figure_manifest` (read-as-verb name)."""
    return figure_manifest(run, figure_tag)


def _not_applicable_record(figure_id: str, *, run_id: str, scope: str,
                           figure_tag: str, reason: str) -> dict[str, Any]:
    """Record for a figure group this run cannot support (no stage, no data)."""
    payload = FigureRecord(
        figure_id=figure_id,
        title=FIGURE_META[figure_id][1],  # 标题同样取自 FIGURE_META，保证单一来源
        manuscript_section=FIGURE_META[figure_id][2],
        run_id=run_id,
        scope=scope,
        figure_tag=figure_tag,
        data_status="not_applicable",  # 与 missing 区分：不是输入坏了，而是本就没这阶段
        notes=reason,
    ).to_dict()
    payload["reason"] = reason  # 索引里要显示原因，单独再放一个字段
    return payload


def _check_scope_consistency(run: RunContext) -> None:
    """Refuse to build a report when artefacts come from a different scope.

    A smoke run's metrics can never silently become the formal report, and a
    stale ``formal`` metrics.json cannot be attached to a smoke run.
    """
    mismatches: list[str] = []
    stats_path = run.audit_dir / "dataset_stats.json"
    if stats_path.exists():
        # 审计产物的 scope 必须与本次运行一致
        audit_scope = read_json(stats_path).get("scope")
        if audit_scope and audit_scope != run.scope:
            mismatches.append(f"audit scope={audit_scope!r}")
    metrics_path = run.evaluation_dir / "metrics.json"
    if metrics_path.exists():
        # 评估产物的 scope 同样必须一致
        metrics_scope = read_json(metrics_path).get("scope")
        if metrics_scope and metrics_scope != run.scope:
            mismatches.append(f"evaluation scope={metrics_scope!r}")
    if mismatches:
        # 一旦发现混用，直接拒绝出报告，而不是挑一部分用
        raise RunError(
            f"run '{run.run_id}' is scope={run.scope!r} but its saved artefacts disagree "
            f"({', '.join(mismatches)}). Refusing to mix smoke/historical results into a "
            f"report; rebuild the missing stage inside this run."
        )


def _applicable_modules(run: RunContext) -> list[str]:
    """Which figure groups this run can support, based on completed stages."""
    modules = ["dataset"]
    # dataset 组无条件尝试：它的输入若真缺失，renderer 会自己给出 missing 记录
    if run.stage_status("train") == "complete" and (run.train_dir / "results.csv").exists():
        modules.append("training")  # 训练曲线要求训练阶段完成且有 results.csv
    if run.stage_status("evaluation") == "complete" and (
        run.evaluation_dir / "metrics.json"
    ).exists():
        modules.extend(["evaluation", "cases"])  # 指标与定性样例都依赖评估产物
    return modules


def build_figures(run: RunContext, figure_tag: str = "v1") -> dict[str, Any]:
    """Render every applicable figure group; return the aggregated status.

    The call is single-shot per tag: an existing ``figure_manifest.json`` blocks
    a rebuild so a published figure set is never silently overwritten.

    Args:
        run: Run whose saved artefacts are plotted.
        figure_tag: Output sub-directory name under ``figures/``.

    Returns:
        Dict with ``status`` (``ok``/``partial``/``failed``), ``figure_tag``,
        ``figure_dir``, the produced/missing figure ids, renderer ``errors`` and
        the full ``figures`` records.

    Raises:
        RunError: invalid tag, manifest already present, or scope mismatch.

    Side effects:
        Writes ``figure_manifest.json`` and ``figure_index.md`` under the tag dir,
        plus every figure file the renderers emit.
    """
    figure_tag = str(figure_tag)
    if not figure_tag or "/" in figure_tag or "\\" in figure_tag or ".." in figure_tag:
        # 路径分隔符与 .. 一律拒绝，防止把图写到 figures/ 之外
        raise RunError(f"invalid figure tag {figure_tag!r}")
    out_dir = run.figures_dir(figure_tag)
    if (out_dir / "figure_manifest.json").exists():
        # 一个 tag 只允许生成一次：避免悄悄覆盖已经引用进报告里的图
        raise RunError(
            f"figures/{figure_tag} already has a figure_manifest.json; refusing to "
            f"overwrite it. Use --figure-tag with a new tag (a new style/font change "
            f"also requires a new tag)."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_scope_consistency(run)  # 先验 scope，再画任何东西

    applicable = _applicable_modules(run)
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    for module in _MODULES:
        if module.name not in applicable:
            continue
        try:
            produced = module.render(run, out_dir) or []
        except Exception as exc:  # one broken figure must not hide the others
            # 单个模块渲染失败：记下错误，并用 missing 记录占住该模块的全部 id
            errors.append(f"{module.name}: {type(exc).__name__}: {exc}")
            produced = [
                missing_record(
                    figure_id,
                    FIGURE_META[figure_id][1],
                    FIGURE_META[figure_id][2],
                    run_id=run.run_id,
                    scope=run.scope,
                    figure_tag=figure_tag,
                    reason=f"renderer failed: {type(exc).__name__}: {exc}",
                )
                for figure_id in MODULE_FIGURES[module.name]
            ]
        records.extend(produced)

    # Figures of groups this run cannot support at all are reported explicitly as
    # not-applicable (an honest "this run has no such stage", not a broken input).
    for module in _MODULES:
        if module.name in applicable:
            continue
        for figure_id in MODULE_FIGURES[module.name]:
            records.append(
                _not_applicable_record(
                    figure_id,
                    run_id=run.run_id,
                    scope=run.scope,
                    figure_tag=figure_tag,
                    reason=(
                        f"this run has no completed "
                        f"{'training' if module.name == 'training' else 'evaluation'} stage"
                    ),
                )
            )

    # 按 data_status 分桶：ok 产出、missing 输入缺失、not_applicable 本阶段不适用
    produced = [rec for rec in records if rec.get("data_status") == "ok"]
    missing = [rec for rec in records if rec.get("data_status") == "missing"]
    not_applicable = [rec for rec in records if rec.get("data_status") == "not_applicable"]
    unseen = sorted(set(FIGURE_META) - {rec["figure_id"] for rec in records})
    for figure_id in unseen:  # defensive: a renderer skipped an id silently
        # 防御：renderer 漏掉某个 id 时，不能让它从清单里凭空消失
        missing.append(
            missing_record(
                figure_id,
                FIGURE_META[figure_id][1],
                FIGURE_META[figure_id][2],
                run_id=run.run_id,
                scope=run.scope,
                figure_tag=figure_tag,
                reason="renderer returned no record for this figure id",
            )
        )

    # 三种状态：有产出但有缺失 => partial；全有 => ok；完全没有 => failed
    if produced and missing:
        status = "partial"
    elif produced:
        status = "ok"
    else:
        status = "failed"

    manifest = {
        "schema": 1,  # 产出物格式版本
        "run_id": run.run_id,
        "scope": run.scope,
        "figure_tag": figure_tag,
        "created_at": now_iso(),
        "style_version": STYLE_VERSION,  # 样式版本进 manifest：换样式即换 tag
        "software_versions": software_versions(),
        "applicable_modules": applicable,
        "figures": records,  # 逐图完整记录（含溯源字段）
        "produced": [rec["figure_id"] for rec in produced],
        "missing": [
            {"figure_id": rec["figure_id"], "reason": rec.get("reason", ""),
             "missing_inputs": rec.get("missing_inputs", [])}
            for rec in missing
        ],
        "not_applicable": [
            {"figure_id": rec["figure_id"], "reason": rec.get("reason", "")}
            for rec in not_applicable
        ],
        "errors": errors,
        "status": status,
    }
    write_json_atomic(out_dir / "figure_manifest.json", manifest)  # 机器可读的主清单
    write_text_atomic(out_dir / "figure_index.md", _render_index(manifest))  # 人读索引
    return {
        "status": status,
        "figure_tag": figure_tag,
        "figure_dir": str(out_dir),
        "produced": [rec["figure_id"] for rec in produced],
        "missing": manifest["missing"],
        "errors": errors,
        "figures": records,
    }


def _display_path(path: Any) -> str:
    """Portable, ASCII-safe path for the human-facing index.

    The manifest keeps the full (possibly absolute) provenance path; the index
    only shows run-relative paths or bare file names so a shared report never
    leaks a local user directory (which may contain non-ASCII characters).
    """
    text = str(path)
    candidate = Path(text)
    if candidate.is_absolute():
        # 绝对路径只留文件名，避免把本机用户名/中文目录带进分享的报告
        return candidate.name
    return text


def _render_index(manifest: Mapping[str, Any]) -> str:
    """Render the human-readable Markdown index for one figure manifest.

    Args:
        manifest: The manifest written by :func:`build_figures`.

    Returns:
        Markdown text: produced figures with evidence and caption templates,
        then missing / not-applicable / renderer-error sections, then the
        data-honesty notes.

    Raises:
        KeyError: only if the manifest is internally inconsistent (a produced
        figure id without a matching record); every other field is read with
        ``.get``.
    """
    lines: list[str] = []
    lines.append(f"# Report figure index — run `{manifest['run_id']}` (scope: {manifest['scope']})")
    lines.append("")
    lines.append(f"Figure tag: `{manifest['figure_tag']}` · style `{manifest['style_version']}` · "
                 f"status: **{manifest['status']}**")
    lines.append("")
    if manifest.get("produced"):
        lines.append("## Produced figures")
        lines.append("")
        by_id = {rec["figure_id"]: rec for rec in manifest["figures"]}  # id -> 完整记录
        for figure_id in manifest["produced"]:
            record = by_id[figure_id]
            lines.append(f"### {figure_id} — {record['title']}")
            lines.append("")
            lines.append(f"- Suggested section: {record['manuscript_section']}")
            # 证据路径只显示相对路径或文件名（见 _display_path）
            evidence = [_display_path(item) for item in (record.get("input_paths") or [])]
            lines.append(f"- Evidence: {', '.join(evidence or ['(see manifest)'])}")
            counts = record.get("sample_count") or {}
            if counts:
                counts_text = ", ".join(f"{key}={value}" for key, value in counts.items())
                lines.append(f"- Sample count: {counts_text}")
            if record.get("warnings"):
                lines.append(f"- Warnings: {'; '.join(record['warnings'])}")
            lines.append(f"- Files: {', '.join(Path(p).name for p in record.get('output_paths') or [])}")
            lines.append("")
            # 图注模板：作者需按实际内容改写，不能直接当最终图注
            lines.append(f"> {record.get('notes') or '(no caption template)'}")
            lines.append("")
    if manifest.get("missing"):
        lines.append("## Missing figures (inputs absent — nothing fabricated)")
        lines.append("")
        for item in manifest["missing"]:
            lines.append(f"- **{item['figure_id']}**: {item['reason']}")
            for path in item.get("missing_inputs") or []:
                lines.append(f"  - missing input: `{path}`")
        lines.append("")
    if manifest.get("not_applicable"):
        lines.append("## Figures not applicable to this run")
        lines.append("")
        for item in manifest["not_applicable"]:
            lines.append(f"- **{item['figure_id']}**: {item['reason']}")
        lines.append("")
    if manifest.get("errors"):
        lines.append("## Renderer errors")
        lines.append("")
        for error in manifest["errors"]:
            lines.append(f"- {error}")
        lines.append("")
    # 固定的“数据诚实”声明：指标单位、source_data 内容与可编辑性
    lines.append("## Data honesty notes")
    lines.append("")
    lines.append("- Metrics are stored 0-1 in the run artefacts and multiplied by 100 exactly "
                 "once for display.")
    lines.append("- `source_data/` holds the plotted numbers (npz/csv) and the transform "
                 "metadata (json).")
    lines.append("- Photo panels (F11/F12) are raster content; only text/curves are editable "
                 "vector elements.")
    lines.append("")
    return "\n".join(lines)


def figure_input_hashes(paths: list[str | Path]) -> dict[str, str]:
    """SHA256 for existing inputs, used in each record's provenance block."""
    return file_sha_records(paths)
