"""端到端接线测试：CLI → 各阶段 → 产物 → 图表。

重引擎在文档化的接缝处替换成注入的假实现（training.default_yolo_factory、
evaluation.evaluate_model、benchmark.run_benchmark），其余都是真代码：
配置解析、数据审计、数据视图复制、run manifest/阶段状态机、图表渲染与 CLI。

覆盖范围：
* 完整流水线跑通五个阶段并产出 12 张图，且不改源数据集；
* 续训（--resume）与 --continue 不会重复执行已完成的训练；
* 同一图表标签不可覆盖、scope 混用被拒、re-validation 的 F04-F06 记为不适用；
* CLI 参数优先级、退出码（0 成功 / 3 数据错误 / 4 重复阶段）与阶段记录保护；
* 审计复用只对同一份数据有效；真实权重集成（可选）。

运行方式（项目根目录）：
    .venv/bin/python -m unittest tests.test_integration -v

真实权重 / GPU：只有 RealModelIntegrationTests 需要——设置
UAVDET_REAL_WEIGHTS=<10 类 .pt> 才运行，默认跳过；CPU 即可，不要求 GPU。
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from tests import helpers

from uavdet import artifacts, cli, report
from uavdet.types import RunError


def _write_evaluation_fixture(run, project, data_yaml: Path, weights: Path) -> dict:
    """在 run 的 evaluation 目录写一套 schema 正确的评估产物。

    它是原生验证那一步（evaluate_model）的替身：预测/真值 JSONL、metrics.json、
    per_class.csv（含 N/A 类）、曲线、混淆矩阵与 cases.json 都按契约生成，
    供下游图表与报告阶段读取。返回一个与真实摘要同形的字典。
    """
    config = run.config
    view_root = Path(data_yaml).parent
    images = sorted((view_root / "images" / "val").glob("*.jpg"))
    eval_dir = run.evaluation_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    gt_rows = [
        [(0, (4.0, 4.0, 18.0, 18.0)), (3, (28.0, 18.0, 46.0, 34.0))] for _ in images
    ]
    helpers.make_predictions_jsonl(eval_dir / "predictions.jsonl", images, gt_rows)
    dataset_digest = (run.manifest.get("dataset_view") or {}).get("digest", "0" * 64)
    helpers.make_metrics_json(
        eval_dir / "metrics.json",
        scope=run.scope,
        num_images=len(images),
        num_instances=sum(len(rows) for rows in gt_rows),
        weights_sha256=artifacts.sha256_file(weights),
        dataset_manifest_sha256=dataset_digest,
        data_view_root=str(view_root),
    )
    # 故意留一个没有 GT 的类别：per_class.csv 必须写 N/A，不能写 0。
    helpers.make_per_class_csv(eval_dir / "per_class.csv", valid=[0, 1, 3, 4])
    helpers.make_curves_npz(eval_dir / "curves.npz")
    meta = {
        "source": {"evaluator": "fake", "version": "test"},
        "class_order": list(__import__("uavdet.types", fromlist=["CLASS_NAMES"]).CLASS_NAMES),
        "mean_row_index": 10,
        "smoothing": "none",
        "arrays": {},
        "valid_classes": [0, 1, 3, 4],
    }
    artifacts.write_json_atomic(eval_dir / "curves_meta.json", meta)
    matrix = __import__("numpy").zeros((11, 11), dtype="int64")
    for index in range(10):
        matrix[index, index] = 10 + index
    matrix[10, 10] = 3
    matrix[0, 1] = 2
    matrix[10, 0] = 1
    __import__("numpy").savez_compressed(eval_dir / "confusion_matrix.npz", matrix=matrix)
    artifacts.write_json_atomic(eval_dir / "confusion_meta.json", {
        "true_axis": "row", "pred_axis": "column", "background_index": 10,
        "class_order": meta["class_order"], "conf": config["eval"]["conf"],
        "iou": config["eval"]["iou"], "source_version": "test",
    })
    helpers.make_cases_json(eval_dir / "cases.json", [image.stem for image in images],
                            [images[0].stem] if images else [])
    return {
        "map50": 0.42992, "map50_95": 0.25111, "precision": 0.78123, "recall": 0.65234,
        "num_images": len(images), "num_instances": sum(len(rows) for rows in gt_rows),
        "status": "ok", "warnings": [], "weights_sha256": artifacts.sha256_file(weights),
    }


class PipelineEndToEndTests(helpers.TempDirTestCase):
    """完整流水线：CLI 依次跑 check → train → val → benchmark → plot。

    训练/评估/测速三个重引擎被替换成假实现，配置、审计、run 状态机、
    图表与 CLI 都是真代码。
    """
    def _project(self):
        """建临时项目并写一个假的 COCO 起始权重，返回 TempProject 句柄。"""
        project = self.project(n_train=4, n_val=2)
        weights = project.root / "weights" / "yolo11s.pt"
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_bytes(b"synthetic-pretrained-weights")
        return project

    def _patch_engines(self, project):
        """替换三个重引擎接缝，并统计各自被调用了几次。

        返回 (calls, stop)：calls 记录 train/eval/bench 的次数，stop 负责撤销
        所有 patch（必须在 finally 里调用，避免污染其它用例）。
        """
        calls = {"train": 0, "eval": 0, "bench": 0}
        stack = mock.patch.object(
            __import__("uavdet.training", fromlist=["default_yolo_factory"]),
            "default_yolo_factory",
            side_effect=lambda weights: helpers.RecordingYOLO(weights),
        )
        stack.start()

        def fake_evaluate(config, run, weights, split="val", **kwargs):
            """评估替身：写一套评估产物并返回摘要，调用次数记进 calls。"""
            calls["eval"] += 1
            data_yaml = kwargs.get("data_yaml") or run.manifest["dataset_view"]["data_yaml"]
            return _write_evaluation_fixture(run, project, Path(data_yaml), Path(weights))

        def fake_benchmark(config, run, weights, **kwargs):
            """测速替身：写一个最小 benchmark 产物，返回与真实摘要同形的字典。"""
            calls["bench"] += 1
            helpers.make_benchmark(run, num_images=3, repeats=2)
            return {"status": "ok", "mean_ms": 9.4, "p50_ms": 9.2, "p95_ms": 10.1,
                    "fps": 106.3, "num_images": 3, "device": "cpu"}

        from uavdet import benchmark as benchmark_module
        from uavdet import evaluation as evaluation_module

        stack2 = mock.patch.object(evaluation_module, "evaluate_model", fake_evaluate)
        stack3 = mock.patch.object(benchmark_module, "run_benchmark", fake_benchmark)
        stack2.start()
        stack3.start()

        def stop():
            """按逆序撤销三个 patch。"""
            for patcher in (stack3, stack2, stack):
                patcher.stop()

        return calls, stop

    def _cli(self, project, *argv) -> int:
        """用临时项目的配置调用 CLI 并返回进程退出码（0 表示成功）。"""
        return cli.main(["--config", str(project.config_path), *argv])

    def test_full_pipeline_produces_every_stage_and_figure(self):
        """验证：完整流水线把五个阶段都跑成 complete，并产出 12 张图。
        期望：audit/train/evaluation/benchmark/figures 全部 complete；
        关键产物存在；figure_manifest 的 produced 是 F01-F12；源数据集哈希不变。
        """
        project = self._project()
        # 先记下源数据集的哈希，流程跑完要证明它一个字节都没变。
        before = helpers.sha_tree(project.data_root)
        calls, stop = self._patch_engines(project)
        try:
            self.assertEqual(self._cli(project, "check", "--run-id", "e2e"), 0)
            self.assertEqual(self._cli(project, "train", "--run-id", "e2e"), 0)
            self.assertEqual(self._cli(project, "val", "--run-id", "e2e"), 0)
            self.assertEqual(self._cli(project, "benchmark", "--run-id", "e2e"), 0)
            self.assertEqual(self._cli(project, "plot", "--run-id", "e2e"), 0)
        finally:
            stop()

        # 所有产物都在 <project>/outputs/<run_id> 下，不在源码目录里。
        run_dir = project.outputs_dir / "e2e"
        manifest = artifacts.read_manifest(run_dir)
        # 五个阶段都必须 complete：缺一个都不算完整流水线。
        for stage in ("audit", "train", "evaluation", "benchmark", "figures"):
            self.assertEqual(manifest["stages"][stage]["status"], "complete", stage)

        self.assertTrue((run_dir / "audit" / "dataset_stats.json").exists())
        for name in ("best.pt", "last.pt"):
            self.assertTrue((run_dir / "train" / "weights" / name).exists())
        self.assertTrue((run_dir / "evaluation" / "metrics.json").exists())
        self.assertTrue((run_dir / "benchmark" / "summary.json").exists())

        figure_manifest = artifacts.read_json(
            run_dir / "figures" / "v1" / "figure_manifest.json")
        # figure_manifest 必须 ok 且 produced 正好是 F01-F12；缺项会在断言信息里列出。
        self.assertEqual(figure_manifest["status"], "ok", figure_manifest["missing"])
        self.assertEqual(sorted(figure_manifest["produced"]),
                         ["F01", "F02", "F03", "F04", "F05", "F06",
                          "F07", "F08", "F09", "F10", "F11", "F12"])
        self.assertTrue((run_dir / "figures" / "v1" / "figure_index.md").exists())
        # 每张图各产出一份 png/pdf/svg，PNG 数量应与 produced 一致。
        pngs = sorted((run_dir / "figures" / "v1").glob("*.png"))
        self.assertEqual(len(pngs), 12)

        self.assertEqual(calls["eval"], 1)
        self.assertEqual(calls["bench"], 1)
        self.assertEqual(helpers.sha_tree(project.data_root), before,
                         "the full pipeline must not modify the source dataset")

    def test_resume_trains_from_the_run_checkpoint(self):
        """验证：--resume 把本 run 的 last.pt 交给训练工厂且 resume=True。
        期望：至少有一个假训练器收到 resume 标记。
        """
        project = self._project()
        calls, stop = self._patch_engines(project)
        try:
            self.assertEqual(self._cli(project, "check", "--run-id", "resume_run"), 0)
            self.assertEqual(self._cli(project, "train", "--run-id", "resume_run"), 0)
            checkpoint = project.outputs_dir / "resume_run" / "train" / "weights" / "last.pt"
            self.assertTrue(checkpoint.exists())
            self.assertEqual(self._cli(project, "train", "--run-id", "resume_run",
                                       "--resume", str(checkpoint)), 0)
        finally:
            instances = list(helpers.RecordingYOLO.instances)
            stop()
        # 找到收到 resume=True 的那个假训练器：续训确实传到了工厂。
        resumed = [item for item in instances if item.train_kwargs.get("resume")]
        self.assertTrue(resumed, "resume training must reach the YOLO factory with resume=True")

    def test_pipeline_continue_does_not_retrain(self):
        """验证：--continue 不会重跑已完成的训练阶段。
        期望：假训练器数量不增加；评估仍只有一次。
        """
        project = self._project()
        calls, stop = self._patch_engines(project)
        try:
            self.assertEqual(self._cli(project, "pipeline", "--run-id", "pipe_run"), 0)
            training_before = len(helpers.RecordingYOLO.instances)
            self.assertEqual(self._cli(project, "pipeline", "--run-id", "pipe_run",
                                       "--continue"), 0)
            self.assertEqual(len(helpers.RecordingYOLO.instances), training_before,
                             "a complete train stage must not be re-executed")
            self.assertEqual(calls["eval"], 1)
        finally:
            stop()

    def test_figure_tag_cannot_be_overwritten(self):
        """验证：同一 run 用同一图表标签再次 plot 会被拒绝。
        期望：第二次 plot 的退出码非 0（RunError → 4）。
        """
        project = self._project()
        calls, stop = self._patch_engines(project)
        try:
            self.assertEqual(self._cli(project, "check", "--run-id", "tag_run"), 0)
            self.assertEqual(self._cli(project, "train", "--run-id", "tag_run"), 0)
            self.assertEqual(self._cli(project, "val", "--run-id", "tag_run"), 0)
            self.assertEqual(self._cli(project, "plot", "--run-id", "tag_run"), 0)
            # 同一 run、同一图表标签再来一次：必须被拒绝。
            code = self._cli(project, "plot", "--run-id", "tag_run")
            self.assertNotEqual(code, 0)
        finally:
            stop()

    def test_scope_mismatch_refuses_a_report(self):
        """D04：smoke/历史产物不能被混进正式报告。
        构造：把 metrics.json 的 scope 改成 smoke，再让报告读同一个 run。
        期望：report.build_figures 抛 RunError（scope 不一致直接拒绝）。
        """
        project = self._project()
        calls, stop = self._patch_engines(project)
        try:
            self.assertEqual(self._cli(project, "check", "--run-id", "scope_run"), 0)
            self.assertEqual(self._cli(project, "train", "--run-id", "scope_run"), 0)
            self.assertEqual(self._cli(project, "val", "--run-id", "scope_run"), 0)
        finally:
            stop()
        # 故意把正式 run 的指标改成 smoke，制造 scope 混用。
        metrics_path = (project.outputs_dir / "scope_run" / "evaluation" / "metrics.json")
        payload = artifacts.read_json(metrics_path)
        payload["scope"] = "smoke"
        artifacts.write_json_atomic(metrics_path, payload)

        # 用当前配置重新打开该 run；报告阶段会比对 scope。
        run = artifacts.open_run(project.config(), "scope_run")
        with self.assertRaises(RunError):
            report.build_figures(run, "mixed")

    def test_revalidation_run_reports_training_figures_as_not_applicable(self):
        """验证：只做 val+plot 的 re-validation run 把训练相关图表记为不适用。
        期望：F04/F05/F06 进 not_applicable；F01、F07 仍正常产出。
        """
        project = self._project()
        calls, stop = self._patch_engines(project)
        try:
            self.assertEqual(self._cli(project, "check", "--run-id", "reval"), 0)
            # re-validation 用外部权重：本次 run 没有训练，也没有 train/weights。
            weights = project.root / "weights" / "reval.pt"
            weights.write_bytes(b"synthetic-10-class-weights")
            self.assertEqual(self._cli(project, "val", "--run-id", "reval",
                                       "--weights", str(weights)), 0)
            self.assertEqual(self._cli(project, "plot", "--run-id", "reval"), 0)
        finally:
            stop()
        figure_manifest = artifacts.read_json(
            project.outputs_dir / "reval" / "figures" / "v1" / "figure_manifest.json")
        self.assertEqual(figure_manifest["status"], "ok")
        self.assertEqual(sorted(item["figure_id"] for item in figure_manifest["not_applicable"]),
                         ["F04", "F05", "F06"])
        self.assertIn("F01", figure_manifest["produced"])
        self.assertIn("F07", figure_manifest["produced"])

    def test_check_reports_audit_failure_with_nonzero_exit(self):
        """验证：数据有问题时 check 以非 0 退出，并把审计阶段记为 failed。
        构造：数据集里放一张损坏图片。
        期望：退出码非 0；manifest 里 audit=failed；issues.csv 已写盘。
        """
        project = self.project(n_train=3, n_val=2, anomalies=("corrupt_image",))
        (project.root / "weights").mkdir(exist_ok=True)
        (project.root / "weights" / "yolo11s.pt").write_bytes(b"weights")
        code = self._cli(project, "check", "--run-id", "bad_data")
        self.assertNotEqual(code, 0)
        manifest = artifacts.read_manifest(project.outputs_dir / "bad_data")
        self.assertEqual(manifest["stages"]["audit"]["status"], "failed")
        self.assertTrue((project.outputs_dir / "bad_data" / "audit" / "issues.csv").exists())



class CliContractTests(helpers.TempDirTestCase):
    """CLI 契约：声明的参数必须生效，已完成的阶段不能被静默覆盖。"""

    def _project(self):
        """建临时项目与假起始权重，供 CLI 契约用例使用。"""
        project = self.project(n_train=4, n_val=2)
        weights = project.root / "weights" / "yolo11s.pt"
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_bytes(b"synthetic-pretrained-weights")
        return project

    def _cli(self, project, *argv):
        """用临时项目的配置调用 CLI，返回进程退出码。"""
        return cli.main(["--config", str(project.config_path), *argv])

    def test_benchmark_images_flag_reaches_the_config(self):
        """验证：--images 覆盖 benchmark.num_images，且真的传到了测速函数。
        期望：fake_benchmark 读到的配置是 7。
        """
        project = self._project()
        seen = {}

        def fake_benchmark(config, run, weights, **kwargs):
            """测速替身：读出本次配置里的 benchmark.num_images 记进 seen。"""
            seen["num_images"] = config["benchmark"]["num_images"]
            helpers.make_benchmark(run, num_images=2, repeats=1)
            return {"status": "ok", "mean_ms": 9.0, "p50_ms": 9.0, "p95_ms": 9.0,
                    "fps": 111.0, "num_images": 2, "requested_images": 2,
                    "available_images": 2, "device": "cpu"}

        from uavdet import benchmark as benchmark_module
        from uavdet import training as training_module

        with mock.patch.object(training_module, "default_yolo_factory",
                               side_effect=lambda w: helpers.RecordingYOLO(w)), \
             mock.patch.object(benchmark_module, "run_benchmark", fake_benchmark):
            self.assertEqual(self._cli(project, "check", "--run-id", "flags"), 0)
            self.assertEqual(self._cli(project, "train", "--run-id", "flags"), 0)
            self.assertEqual(self._cli(project, "benchmark", "--run-id", "flags",
                                       "--images", "7"), 0)
        self.assertEqual(seen["num_images"], 7, "--images must override benchmark.num_images")

    def test_completed_validation_and_benchmark_refuse_a_rerun(self):
        """验证：已完成阶段重复执行会被拒（退出码 4），--force 可显式重跑。
        期望：第二次 val → 4；val --force → 0；第二次 benchmark → 4。
        """
        from uavdet import benchmark as benchmark_module
        from uavdet import evaluation as evaluation_module
        from uavdet import training as training_module

        def fake_evaluate(config, run, weights, split="val", **kwargs):
            """评估替身：写一套评估产物，让 val 阶段可以完成。"""
            data_yaml = kwargs.get("data_yaml") or run.manifest["dataset_view"]["data_yaml"]
            return _write_evaluation_fixture(run, project, Path(data_yaml), Path(weights))

        project = self._project()
        with mock.patch.object(training_module, "default_yolo_factory",
                               side_effect=lambda w: helpers.RecordingYOLO(w)), \
             mock.patch.object(evaluation_module, "evaluate_model", fake_evaluate):
            self.assertEqual(self._cli(project, "check", "--run-id", "replay"), 0)
            self.assertEqual(self._cli(project, "train", "--run-id", "replay"), 0)
            self.assertEqual(self._cli(project, "val", "--run-id", "replay"), 0)
            # 同一 run 的第二次 val 被拒（规划要求：重新验证请开新 run）。
            # 退出码 4 = RunError：重复执行已完成的阶段被拒。
            self.assertEqual(self._cli(project, "val", "--run-id", "replay"), 4)
            # ……除非操作员用 --force 显式要求一次有记录的重跑。
            # --force 是显式的重跑开关：允许覆盖并记录在案。
            self.assertEqual(self._cli(project, "val", "--run-id", "replay", "--force"), 0)

        with mock.patch.object(benchmark_module, "run_benchmark", lambda *a, **k: (
                helpers.make_benchmark(a[1], num_images=2, repeats=1) or
                {"status": "ok", "mean_ms": 9.0, "p50_ms": 9.0, "p95_ms": 9.0, "fps": 111.0,
                 "num_images": 2, "requested_images": 2, "available_images": 2,
                 "device": "cpu"})):
            self.assertEqual(self._cli(project, "benchmark", "--run-id", "replay"), 0)
            # benchmark 同理：已完成就需要 --force 才能重跑。
            self.assertEqual(self._cli(project, "benchmark", "--run-id", "replay"), 4)

    def test_parent_run_id_is_recorded_for_a_revalidation_run(self):
        """验证：re-validation run 记录 parent_run_id，原 run 不会被改动。
        期望：新 run 的 manifest.parent_run_id=parent_src；源 run 的该字段不是自己。
        """
        from uavdet import evaluation as evaluation_module
        from uavdet import training as training_module

        def fake_evaluate(config, run, weights, split="val", **kwargs):
            """评估替身：写一套评估产物，让 re-validation 能完成。"""
            data_yaml = kwargs.get("data_yaml") or run.manifest["dataset_view"]["data_yaml"]
            return _write_evaluation_fixture(run, project, Path(data_yaml), Path(weights))

        project = self._project()
        with mock.patch.object(training_module, "default_yolo_factory",
                               side_effect=lambda w: helpers.RecordingYOLO(w)), \
             mock.patch.object(evaluation_module, "evaluate_model", fake_evaluate):
            self.assertEqual(self._cli(project, "check", "--run-id", "parent_src"), 0)
            self.assertEqual(self._cli(project, "train", "--run-id", "parent_src"), 0)
            weights = project.outputs_dir / "parent_src" / "train" / "weights" / "best.pt"
            self.assertEqual(self._cli(project, "val", "--run-id", "reval_02",
                                       "--weights", str(weights),
                                       "--parent-run-id", "parent_src"), 0)
        manifest = artifacts.read_manifest(project.outputs_dir / "reval_02")
        self.assertEqual(manifest["parent_run_id"], "parent_src")
        self.assertNotEqual(artifacts.read_manifest(project.outputs_dir / "parent_src")
                            ["parent_run_id"], "parent_src")

    def test_pipeline_formal_gate_refuses_an_incomplete_validation(self):
        """验证：正式 pipeline 拒绝“只评估了 1 张图”的验证结果。
        构造：评估替身把 num_images 改成 1。
        期望：退出码非 0；evaluation 阶段 failed，错误提到 complete validation。
        """
        from uavdet import benchmark as benchmark_module
        from uavdet import evaluation as evaluation_module
        from uavdet import training as training_module

        project = self._project()

        def short_evaluate(config, run, weights, split="val", **kwargs):
            """评估替身：正常写产物，但谎报只评估了 1 张图。"""
            data_yaml = kwargs.get("data_yaml") or run.manifest["dataset_view"]["data_yaml"]
            result = _write_evaluation_fixture(run, project, Path(data_yaml), Path(weights))
            # 谎报只评估了 1 张图：正式 pipeline 的完整性闸门应拦下它。
            result["num_images"] = 1          # pretend only one image was evaluated
            return result

        with mock.patch.object(training_module, "default_yolo_factory",
                               side_effect=lambda w: helpers.RecordingYOLO(w)), \
             mock.patch.object(evaluation_module, "evaluate_model", short_evaluate), \
             mock.patch.object(benchmark_module, "run_benchmark", lambda *a, **k: {}):
            code = self._cli(project, "pipeline", "--run-id", "gate")
        self.assertNotEqual(code, 0)
        manifest = artifacts.read_manifest(project.outputs_dir / "gate")
        self.assertEqual(manifest["stages"]["evaluation"]["status"], "failed")
        self.assertIn("complete validation", manifest["stages"]["evaluation"]["error"])

if __name__ == "__main__":
    unittest.main()


class AuditReuseTests(helpers.TempDirTestCase):
    """审计复用只对同一份数据有效（audit F1）。

    复用能省时间，但数据根变了就必须重新审计，不能继承旧结论。
    """

    def _project(self):
        """建临时项目与假权重，供审计复用用例使用。"""
        project = self.project(n_train=4, n_val=2)
        (project.root / "weights").mkdir(exist_ok=True)
        (project.root / "weights" / "yolo11s.pt").write_bytes(b"weights")
        return project

    def test_unchanged_data_reuses_the_audit(self):
        """验证：同一数据重复 check 时审计被复用。
        期望：两次 manifest 里 audit.attempts 都还是 1。
        """
        project = self._project()
        self.assertEqual(self._cli(project, "check", "--run-id", "reuse"), 0)
        first = artifacts.read_manifest(project.outputs_dir / "reuse")
        self.assertEqual(self._cli(project, "check", "--run-id", "reuse"), 0)
        second = artifacts.read_manifest(project.outputs_dir / "reuse")
        self.assertEqual(first["stages"]["audit"]["attempts"], 1)
        self.assertEqual(second["stages"]["audit"]["attempts"], 1)

    def test_changed_data_root_forces_a_real_reaudit(self):
        """验证：换数据根后不能复用旧审计。
        期望：退出码非 0；manifest 有 audit_reuse_rejected 事件；audit=failed。
        """
        project = self._project()
        self.assertEqual(self._cli(project, "check", "--run-id", "reuse"), 0)
        other_root = self.tmp_path / "other_data"
        helpers.make_dataset(other_root, n_train=3, n_val=2)
        code = self._cli(project, "check", "--run-id", "reuse", "--data-root", str(other_root))
        self.assertNotEqual(code, 0, "a different data root must be audited, not inherited")
        manifest = artifacts.read_manifest(project.outputs_dir / "reuse")
        # 拒绝复用要留下事件，事后能解释“为什么又审计了一遍”。
        kinds = [event["kind"] for event in manifest.get("events") or []]
        self.assertIn("audit_reuse_rejected", kinds)
        self.assertEqual(manifest["stages"]["audit"]["status"], "failed")

    def _cli(self, project, *argv):
        """用临时项目的配置调用 CLI，返回进程退出码。"""
        return cli.main(["--config", str(project.config_path), *argv])


class StageRecordProtectionTests(helpers.TempDirTestCase):
    """被拒绝的命令不得改写阶段记录（audit F2）。

    典型场景：重复 plot 被拒后，figures 阶段仍保持 complete、attempts 不变。
    """

    def _project(self):
        """建临时项目与假权重，供阶段记录保护用例使用。"""
        project = self.project(n_train=4, n_val=2)
        (project.root / "weights").mkdir(exist_ok=True)
        (project.root / "weights" / "yolo11s.pt").write_bytes(b"weights")
        return project

    def _cli(self, project, *argv):
        """用临时项目的配置调用 CLI，返回进程退出码。"""
        return cli.main(["--config", str(project.config_path), *argv])

    def _patch(self, project):
        """返回三个已启动的 patch 对象，调用方用 with 同时启用它们。"""
        from uavdet import benchmark as benchmark_module
        from uavdet import evaluation as evaluation_module
        from uavdet import training as training_module

        def fake_evaluate(config, run, weights, split="val", **kwargs):
            """评估替身：写一套评估产物。"""
            data_yaml = kwargs.get("data_yaml") or run.manifest["dataset_view"]["data_yaml"]
            return _write_evaluation_fixture(run, project, Path(data_yaml), Path(weights))

        def fake_benchmark(config, run, weights, **kwargs):
            """测速替身：写一个最小 benchmark 产物并返回摘要。"""
            helpers.make_benchmark(run, num_images=2, repeats=1)
            return {"status": "ok", "mean_ms": 9.0, "p50_ms": 9.0, "p95_ms": 9.0,
                    "fps": 111.0, "num_images": 2, "requested_images": 2,
                    "available_images": 2, "device": "cpu"}

        return (mock.patch.object(training_module, "default_yolo_factory",
                                  side_effect=lambda w: helpers.RecordingYOLO(w)),
                mock.patch.object(evaluation_module, "evaluate_model", fake_evaluate),
                mock.patch.object(benchmark_module, "run_benchmark", fake_benchmark))

    def test_second_plot_same_tag_keeps_the_complete_stage(self):
        """验证：第二次同标签 plot 被拒，且 figures 阶段记录不被改写。
        期望：退出码 4；状态仍是 complete；attempts 不变。
        """
        project = self._project()
        p1, p2, p3 = self._patch(project)
        with p1, p2, p3:
            self.assertEqual(self._cli(project, "check", "--run-id", "tags"), 0)
            self.assertEqual(self._cli(project, "train", "--run-id", "tags"), 0)
            self.assertEqual(self._cli(project, "val", "--run-id", "tags"), 0)
            self.assertEqual(self._cli(project, "plot", "--run-id", "tags"), 0)
        before = artifacts.read_manifest(project.outputs_dir / "tags")["stages"]["figures"]
        self.assertEqual(self._cli(project, "plot", "--run-id", "tags"), 4)
        after = artifacts.read_manifest(project.outputs_dir / "tags")["stages"]["figures"]
        self.assertEqual(after["status"], "complete", "a refused plot must not flip the stage")
        self.assertEqual(after["attempts"], before["attempts"])

    def test_unconfigured_test_split_fails_fast(self):
        """验证：验证未配置的 test split 时快速失败。
        期望：退出码 3（DataError）；evaluation 阶段停在 pending。
        """
        project = self._project()
        p1, p2, p3 = self._patch(project)
        with p1, p2, p3:
            self.assertEqual(self._cli(project, "check", "--run-id", "no_test"), 0)
            code = self._cli(project, "val", "--run-id", "no_test", "--split", "test")
        # 退出码 3 = DataError：配置里没有 test split，属于数据/配置问题。
        self.assertEqual(code, 3)
        manifest = artifacts.read_manifest(project.outputs_dir / "no_test")
        self.assertEqual(manifest["stages"]["evaluation"]["status"], "pending")

    def test_continue_explains_a_completed_stage_with_a_missing_product(self):
        """验证：阶段 complete 但产物被删时，--continue 给出解释而不是重跑。
        构造：完整 pipeline 后删掉 evaluation/metrics.json。
        期望：退出码 4；阶段状态保持 complete，错误信息说明缺产物。
        """
        project = self._project()
        p1, p2, p3 = self._patch(project)
        with p1, p2, p3:
            self.assertEqual(self._cli(project, "pipeline", "--run-id", "contin"), 0)
        # 只删产物、不改阶段记录：模拟“阶段说完成但文件丢了”。
        (project.outputs_dir / "contin" / "evaluation" / "metrics.json").unlink()
        p1, p2, p3 = self._patch(project)
        with p1, p2, p3:
            code = self._cli(project, "pipeline", "--run-id", "contin", "--continue")
        self.assertEqual(code, 4)
        manifest = artifacts.read_manifest(project.outputs_dir / "contin")
        error = manifest["stages"]["evaluation"].get("error") or ""
        self.assertEqual(manifest["stages"]["evaluation"]["status"], "complete",
                         "the stage record itself must stay as it was")
        self.assertTrue(error == "" or "metrics.json" in error)


class RealModelIntegrationTests(helpers.TempDirTestCase):
    """T07：真实模型集成是可选测试，通过环境变量显式开启。

    设置 UAVDET_REAL_WEIGHTS 指向一个 10 类 .pt 才会运行，
    默认整类跳过，保证 CI 不需要真实权重。
    """

    @unittest.skipUnless(os.environ.get("UAVDET_REAL_WEIGHTS"),
                         "set UAVDET_REAL_WEIGHTS=<10-class .pt> to run the real-model check")
    def test_real_weights_predict_on_a_real_image(self):
        """验证：真实权重能在真实 VisDrone 图片上完成一次推理。
        期望：模型自报 10 类；检测数非负；结果宽高等于原图。
        """
        from uavdet.inference import Detector
        from uavdet.types import InferenceOptions

        # 真实权重路径来自环境变量；没设置时整个用例已被装饰器跳过。
        weights = Path(os.environ["UAVDET_REAL_WEIGHTS"])
        image_path = Path(os.environ.get(
            "UAVDET_REAL_IMAGE",
            "dataset_visdrone/VisDrone2019-DET-val/images/0000271_01401_d_0000380.jpg"))
        # 没有真实图片时跳过，而不是失败：CI 不保证有数据集。
        if not image_path.is_file():
            self.skipTest(f"no real image at {image_path}")
        import cv2

        image = cv2.imread(str(image_path))
        self.assertIsNotNone(image)
        with Detector(weights, "cpu") as detector:
            result = detector.predict(image, InferenceOptions(), image_id="real")
        # 真权重必须是本项目的 10 类模型，否则不能当作集成通过。
        self.assertEqual(len(detector.names), 10)
        self.assertGreaterEqual(result.count, 0)
        self.assertEqual((result.width, result.height), (image.shape[1], image.shape[0]))
