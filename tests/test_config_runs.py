"""配置解析、运行目录与阶段状态机的测试（验收项 A01/A02 与 B08 生命周期）。

覆盖三块内容：
* 配置解析：路径相对配置文件解析、命令行覆盖优先、未知键与非法值被拒、
  类别顺序固定、extends 继承链与成环检测、配置摘要与训练协议指纹的区别；
* run_id 白名单：只允许字母数字与 _-，防止拼路径时越权写到 outputs/ 之外；
* 运行生命周期：manifest 与子目录创建、重开保持身份、已完成阶段拒绝重跑、
  失败/跳过/残留 running 的状态语义、非协议配置变更只记 config_rebase。

依赖 tests.helpers 的临时项目夹具（合成迷你数据集），全部在临时目录里跑，
不接触真实 VisDrone 数据，也不需要 torch。

运行方式（在项目根目录）：
    .venv/bin/python -m unittest tests.test_config_runs -v
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import yaml

from tests import helpers

from uavdet import artifacts
from uavdet.config import (
    ConfigError,
    apply_overrides,
    config_digest,
    load_config,
    protocol_digest,
    training_protocol,
    validate_run_id,
)
from uavdet.types import RunError


class ConfigLoadingTests(helpers.TempDirTestCase):
    """load_config 的解析/校验语义：路径基准、覆盖优先级、非法输入拒绝。"""
    def test_paths_resolve_against_config_file_not_cwd(self):
        """路径一律相对配置文件所在目录解析，与当前工作目录无关。

        输入：临时项目（配置里 project.root=".."、data.root="data"）。
        期望：project.root 解析成临时项目根；data.root 解析成 <root>/data；
        output_root 与 init_weights 相对 root 解析；把 cwd 换到另一个目录后
        重新加载，结果完全相同。

        为什么需要：从任意目录启动 CLI 都必须指向同一份数据，否则同一份配置
        会因为 cwd 不同而读写不同路径。
        """
        # 建一个临时项目（configs/project.yaml + data/）。
        project = self.project()
        # 只传配置文件路径，不传任何命令行覆盖。
        config = load_config(project.config_path)
        # 配置里的 project.root 应已被解析成绝对路径。
        expected_root = Path(config["project"]["root"])
        self.assertEqual(expected_root, project.root.resolve())
        self.assertEqual(Path(config["data"]["root"]), project.data_root.resolve())
        self.assertEqual(Path(config["project"]["output_root"]), project.root.resolve() / "outputs")
        # init_weights 相对 project.root 解析，默认值是 weights/yolo11s.pt。
        self.assertEqual(Path(config["train"]["init_weights"]),
                         project.root.resolve() / "weights" / "yolo11s.pt")

        # Same config from a completely different working directory.
        # 换一个与项目完全无关的 cwd，验证解析结果不受影响。
        with tempfile.TemporaryDirectory() as other:
            # 记下原 cwd，后面在 finally 里恢复，避免污染其他测试。
            previous = os.getcwd()
            try:
                # 在别的目录下重新加载同一份配置。
                os.chdir(other)
                again = load_config(project.config_path)
            finally:
                os.chdir(previous)
        # 两次加载的 data.root / project.root 必须逐字相同。
        self.assertEqual(again["data"]["root"], config["data"]["root"])
        self.assertEqual(again["project"]["root"], config["project"]["root"])

    def test_command_line_override_wins(self):
        """命令行覆盖的优先级高于配置文件。

        输入：覆盖 train.epochs=50 与 data.root="alt_data"。
        期望：epochs 变成 50；data.root 相对 project.root 解析成 <root>/alt_data。
        """
        project = self.project()
        # 第二个参数是 {"section.key": value} 形式的覆盖映射。
        config = load_config(project.config_path, {"train.epochs": 50, "data.root": "alt_data"})
        self.assertEqual(config["train"]["epochs"], 50)
        # 相对路径同样以 project.root 为基准，而不是 cwd。
        self.assertEqual(Path(config["data"]["root"]), project.root.resolve() / "alt_data")

    def test_unknown_keys_are_rejected(self):
        """未知键必须报错，避免拼写错误被静默忽略。

        做法：往配置文件里塞一个 train.epoch_count（拼错的键）再加载；
        覆盖映射里也试 train.nope 与段名不存在的 nope.key。
        期望：三种情况都抛 ConfigError，且报错信息里点名 epoch_count。
        """
        project = self.project()
        # 直接改 YAML 文本：模拟用户手写了一个拼错的键。
        raw = yaml.safe_load(project.config_path.read_text())
        # epoch_count 不在 schema 里，应被判为未知键。
        raw["train"]["epoch_count"] = 10
        project.config_path.write_text(yaml.safe_dump(raw))
        with self.assertRaises(ConfigError) as ctx:
            load_config(project.config_path)
        # 错误信息里要出现拼错的键名，用户才知道改哪里。
        self.assertIn("epoch_count", str(ctx.exception))

        # 覆盖里的未知键、未知段同样拒绝。
        with self.assertRaises(ConfigError):
            load_config(project.config_path, {"train.nope": 1})
        with self.assertRaises(ConfigError):
            load_config(project.config_path, {"nope.key": 1})

    def test_value_validation(self):
        """取值/类型非法时抛 ConfigError，而不是悄悄纠正。

        输入：五种非法覆盖——epochs 传 "five"、imgsz=650（不是 32 的倍数）、
        eval.conf=1.5（超出 [0,1]）、device="gpu0"（不支持的写法）、
        figures.formats 里混入 docx（白名单外格式）。
        期望：每一种都抛 ConfigError。
        """
        project = self.project()
        # 逐个试：每种非法值都必须被拦住。
        for override in ({"train.epochs": "five"}, {"train.imgsz": 650},
                         {"eval.conf": 1.5}, {"train.device": "gpu0"},
                         {"figures.formats": ["png", "docx"]}):
            # msg 带上具体覆盖，失败时能立刻看出是哪一条没被拦。
            with self.assertRaises(ConfigError, msg=str(override)):
                load_config(project.config_path, override)

    def test_class_order_is_fixed(self):
        """类别顺序被钉死：调换前两个类名必须报错。

        为什么需要：class id 的含义一旦变化，历史结果与配置就不可比；
        因此类别表只允许与全局 CLASS_NAMES 完全一致。
        """
        project = self.project()
        # 读回 YAML，准备调换类别顺序。
        raw = yaml.safe_load(project.config_path.read_text())
        # 交换前两项：内容相同但顺序不同，应被拒绝。
        raw["data"]["class_names"][0], raw["data"]["class_names"][1] = (
            raw["data"]["class_names"][1], raw["data"]["class_names"][0])
        # 写回后再加载，由配置校验拦下。
        project.config_path.write_text(yaml.safe_dump(raw))
        with self.assertRaises(ConfigError):
            load_config(project.config_path)

    def test_extends_chain(self):
        """extends 继承链：子配置只覆盖父配置的部分键。

        做法：先把 project.yaml 改成 smoke 档（2 轮），再写一个 smoke.yaml
        （extends: project.yaml），里面只覆盖 train.epochs=3。
        期望：scope 继承自父配置（smoke）、epochs 来自子配置（3）、
        data.root 仍按父配置文件所在目录解析。
        """
        project = self.project()
        # base 是父配置：先把它改成合法的 smoke 参数。
        base = yaml.safe_load(project.config_path.read_text())
        # smoke 必须短跑：epochs<=20、batch<=8、关闭 mosaic。
        base["scope"] = "smoke"
        base["train"]["epochs"] = 2
        base["train"]["batch"] = 2
        base["train"]["close_mosaic"] = 0
        project.config_path.write_text(yaml.safe_dump(base, sort_keys=False))
        # 子配置只写 extends 和要改的那一项。
        (project.config_path.parent / "smoke.yaml").write_text(
            # 相对路径 "project.yaml" 以子配置文件所在目录为基准。
            yaml.safe_dump({"extends": "project.yaml", "train": {"epochs": 3}}, sort_keys=False)
        )
        # 加载子配置：内部会递归合并父配置。
        smoke_config = load_config(project.config_path.parent / "smoke.yaml")
        self.assertEqual(smoke_config["scope"], "smoke")
        self.assertEqual(smoke_config["train"]["epochs"], 3)
        # 路径仍指向临时项目里的 data/，没被配置文件位置带偏。
        self.assertEqual(Path(smoke_config["data"]["root"]), project.data_root.resolve())

    def test_circular_extends_is_rejected(self):
        """extends 成环（a->b->a）必须报错，而不是无限递归。

        做法：写两个只含 extends 的 YAML 互相指向。
        期望：load_config 抛 ConfigError。
        """
        project = self.project()
        # a 与 b 互相 extends，构成环。
        (project.config_path.parent / "a.yaml").write_text("extends: b.yaml\n")
        (project.config_path.parent / "b.yaml").write_text("extends: a.yaml\n")
        # 加载 a 时应在发现环后立即报错。
        with self.assertRaises(ConfigError):
            load_config(project.config_path.parent / "a.yaml")

    def test_digests_are_stable_and_split_paths_from_protocol(self):
        """配置摘要稳定；路径/设备变化不算换实验，训练参数变化才算。

        期望：
        * 同一份配置两次加载的 config_digest 相同（meta 里的时间戳不参与摘要）；
        * 只改 workspace_root/device/workers 时 config_digest 变、protocol_digest 不变；
        * 改 train.batch 时 protocol_digest 也变；training_protocol 里含 train 段。

        为什么需要：续跑判定靠 protocol_digest；如果换机器（device 变化）就被
        判成“换了实验”，那续跑就永远做不成。
        """
        project = self.project()
        config = load_config(project.config_path)
        # 同一份配置文件加载两次，摘要必须一致。
        self.assertEqual(config_digest(config), config_digest(load_config(project.config_path)))
        # 这几个键都在协议指纹的排除列表里（机器相关/输出相关）。
        moved = apply_overrides(config, {"project.workspace_root": "other_ws",
                                         "train.device": "cpu", "train.workers": 0})
        self.assertNotEqual(config_digest(moved), config_digest(config))
        # 协议没变：可以复用同一个 run 目录续跑。
        self.assertEqual(protocol_digest(moved), protocol_digest(config))
        # batch 属于训练协议：变了就必须换新的 run_id。
        changed = apply_overrides(config, {"train.batch": 4})
        self.assertNotEqual(protocol_digest(changed), protocol_digest(config))
        # training_protocol 至少包含 train 段（续跑时不允许改）。
        self.assertIn("train", training_protocol(config))


class RunIdTests(unittest.TestCase):
    """run_id 白名单校验：它会直接被拼成 outputs/<run_id> 目录名。"""
    def test_valid_and_invalid_ids(self):
        """合法 run_id 原样返回；路径分隔符、上跳、空串、超长、空格都拒绝。

        输入：合法样例 "formal_001-x"，以及 7 个非法样例。
        期望：合法值原样返回；非法值逐个抛 ConfigError。
        """
        # 合法样例：字母、数字、下划线、短横线组合。
        self.assertEqual(validate_run_id("formal_001-x"), "formal_001-x")
        # "../escape"、"a/b"、".." 都能让产物写到 outputs/ 之外。
        for bad in ("../escape", "a/b", "..", "", "a" * 65, "run id", "run.id"):
            # 空串、超长（>64）、含空格、含点号同样拒绝。
            with self.assertRaises(ConfigError, msg=bad):
                validate_run_id(bad)


class RunLifecycleTests(helpers.TempDirTestCase):
    """run 目录与阶段状态机：创建、重开、状态迁移与安全护栏。"""
    def _open(self, project, run_id="run_a", extra=None):
        """用项目配置（可叠加覆盖）打开 run_id 对应的 run 目录。"""
        # project.config 每次重新加载 YAML，覆盖不会互相污染。
        return artifacts.open_run(project.config(extra), run_id)

    def test_open_run_creates_manifest_and_directories(self):
        """首次 open_run 建出 manifest、解析后配置与各阶段子目录。

        期望：manifest.json 与 config_resolved.yaml 存在；audit/train/
        evaluation/benchmark/logs 目录都在；manifest.scope=="formal"；
        五个阶段初始状态都是 pending。
        """
        project = self.project()
        run = self._open(project)
        # manifest 记录 run 身份与阶段状态；重开时靠它判断是否同一实验。
        self.assertTrue(run.manifest_path.exists())
        # 解析后的配置是复现该 run 的唯一权威来源。
        self.assertTrue(run.resolved_config_path.exists())
        # 五个阶段的子目录在 open_run 时一次建齐。
        for directory in (run.audit_dir, run.train_dir, run.evaluation_dir,
                          run.benchmark_dir, run.logs_dir):
            self.assertTrue(directory.is_dir(), directory)
        # scope 来自配置，默认是 formal。
        self.assertEqual(run.manifest["scope"], "formal")
        self.assertEqual(set(run.manifest["stages"]), {"audit", "train", "evaluation",
                                                      "benchmark", "figures"})
        # 新 run 的阶段状态一律 pending：还没开始，也没失败。
        for stage in run.manifest["stages"].values():
            self.assertEqual(stage["status"], "pending")

    def test_reopen_keeps_identity(self):
        """重复 open_run 同一个 run_id 不应改变 run 的身份。

        期望：created_at 与 run_dir 保持一致，说明返回的是同一个 run，
        而不是新建了一个。
        """
        project = self.project()
        run = self._open(project)
        # 第一次创建时写入的创建时间。
        created = run.manifest["created_at"]
        again = self._open(project)
        # 身份不变：创建时间相同。
        self.assertEqual(again.manifest["created_at"], created)
        # 目录当然也相同。
        self.assertEqual(again.run_dir, run.run_dir)

    def test_run_id_cannot_escape_output_root(self):
        """run_id 里的上跳路径必须被拦住，不能让产物跑出输出根目录。

        期望：open_run(..., "../escape") 抛 ConfigError，且 <root>/escape
        没有被创建。
        """
        project = self.project()
        with self.assertRaises(ConfigError):
            # 在拼路径之前就校验，所以不会创建任何目录。
            artifacts.open_run(project.config(), "../escape")
        # 断言“确实没写出东西”，而不只是抛了异常。
        self.assertFalse((project.root / "escape").exists())

    def test_incomplete_directory_without_manifest_is_not_adopted(self):
        """已有内容的目录若没有 manifest，拒绝“认领”为 run。

        做法：手工建 outputs/stray/ 并放一个 notes.txt。
        期望：open_run 抛 RunError，且不往这个目录写 manifest。

        为什么需要：否则别人的数据会被当成实验产物，后续阶段还会往里写文件。
        """
        project = self.project()
        # 手工造一个“不是我们建的”目录。
        stray = project.outputs_dir / "stray"
        stray.mkdir(parents=True)
        # 目录非空但没有 manifest.json。
        (stray / "notes.txt").write_text("someone else's data")
        # 拒绝接管：抛 RunError。
        with self.assertRaises(RunError):
            artifacts.open_run(project.config(), "stray")

    def test_completed_stage_refuses_rerun(self):
        """已 complete 的阶段默认拒绝重跑；显式 allow_repeat 才允许。

        期望：完成后再 begin_stage 抛 RunError；allow_repeat=True 时状态回到
        running，attempts 累加到 2。

        为什么需要：正式结果不应被无声覆盖，但也要保留“明确要求重跑”的通道。
        """
        project = self.project()
        run = self._open(project)
        # 先跑一轮并标记完成。
        run.begin_stage("audit")
        run.complete_stage("audit", status="ok")
        # 阶段状态读出来应是 complete。
        self.assertEqual(run.stage_status("audit"), "complete")
        # 第二次 begin 没带 allow_repeat：必须拒绝。
        with self.assertRaises(RunError):
            run.begin_stage("audit")
        # 显式允许重跑：状态回到 running。
        run.begin_stage("audit", allow_repeat=True)
        self.assertEqual(run.stage_status("audit"), "running")
        # attempts 记录试了几次，续跑统计依赖它。
        self.assertEqual(run.stage_block("audit")["attempts"], 2)

    def test_failed_stage_is_not_complete(self):
        """失败阶段的状态是 failed，错误可见，且不能被直接标成 complete。

        期望：fail_stage 后 status=="failed"，error 里含失败原因；再次
        complete_stage 抛 RunError（失败的阶段不可能被读成完成）。
        """
        project = self.project()
        run = self._open(project)
        run.begin_stage("train")
        # 记录失败原因（真实场景里是异常信息）。
        run.fail_stage("train", "synthetic boom")
        # 状态必须是 failed，而不是被吞掉。
        self.assertEqual(run.stage_status("train"), "failed")
        self.assertIn("synthetic boom", run.stage_block("train")["error"])
        # failed 不是 complete 的合法起点。
        with self.assertRaises(RunError):
            run.complete_stage("train")

    def test_skipped_is_not_complete(self):
        """skipped 不算完成：既不进入 running，也不产生“产物齐全”。

        期望：状态为 skipped；stage_products_ok 返回 False。
        """
        project = self.project()
        run = self._open(project)
        run.begin_stage("benchmark")
        # 跳过阶段时也要给出原因，报告里才能解释为什么没有这项。
        artifacts.skip_stage(run, "benchmark", "not part of this run")
        self.assertEqual(run.stage_status("benchmark"), "skipped")
        # 被跳过的阶段不能算“产物齐全”。
        self.assertFalse(artifacts.stage_products_ok(run, "benchmark"))

    def test_stale_running_state_becomes_interrupted(self):
        """进程崩溃留下的 running 状态，下次 begin 时被记成 interrupted。

        做法：手工把 manifest 里 train 的状态写成 running（模拟进程没写收尾就
        退出），然后重新 open_run 并 begin_stage。
        期望：阶段能重新进入 running，同时 manifest 事件里出现 stage_interrupted。
        """
        project = self.project()
        run = self._open(project)
        run.begin_stage("train")
        # Simulate a process that died without writing a transition.
        # 直接改 manifest 里的状态：模拟“上一进程没写状态迁移就死了”。
        run.manifest["stages"]["train"]["status"] = "running"
        # 原子写回，模拟磁盘上的真实状态。
        artifacts.write_json_atomic(run.manifest_path, run.manifest)
        # 重新打开同一个 run：触发残留 running 状态检查。
        reloaded = artifacts.open_run(project.config(), "run_a")
        reloaded.begin_stage("train")
        # 阶段能重新进入 running。
        self.assertEqual(reloaded.stage_status("train"), "running")
        kinds = [event["kind"] for event in reloaded.manifest["events"]]
        # 事件流里要留下“上次被打断”的痕迹。
        self.assertIn("stage_interrupted", kinds)

    def test_protocol_change_forces_a_new_run(self):
        """训练协议变了必须换 run_id；只有路径/设备变化时才允许续跑。

        期望：改 train.batch 后 open_run 抛 RunError；改 device/workers/
        workspace_root 则能打开，且事件里出现 config_rebase（旧配置留备份）。
        """
        project = self.project()
        self._open(project)
        # 协议变化：拒绝覆盖已有实验。
        with self.assertRaises(RunError):
            artifacts.open_run(project.config({"train.batch": 8}), "run_a")
        # Path/device/worker moves are allowed and recorded.
        # 路径/设备/worker 属于“换机器时可以变”的键。
        moved = artifacts.open_run(
            project.config({"train.device": "cpu", "train.workers": 0,
                            "project.workspace_root": "ws2"}), "run_a")
        kinds = [event["kind"] for event in moved.manifest["events"]]
        # 允许续跑，但必须留下“配置被 rebase 过”的事件。
        self.assertIn("config_rebase", kinds)

    def test_atomic_json_refuses_nan(self):
        """原子 JSON 写盘拒绝 NaN：宁可不写，也不写出非法 JSON。

        期望：写 NaN 抛 ValueError，且目标文件不存在（没有留下半截文件）。
        """
        # NaN 不是合法 JSON 值，写盘应直接失败。
        target = self.tmp_path / "bad.json"
        with self.assertRaises(ValueError):
            artifacts.write_json_atomic(target, {"value": float("nan")})
        # 失败时不应该留下文件。
        self.assertFalse(target.exists())

    def test_run_summary_reports_stages(self):
        """run_summary 汇总各阶段状态与 scope，并给出“是否正式完整”的判定。

        期望：audit 状态为 complete、scope=="formal"；只完成 audit 时
        is_formal_complete 为 False（五个阶段全完成才算）。
        """
        project = self.project()
        run = self._open(project)
        run.begin_stage("audit")
        run.complete_stage("audit", status="ok")
        summary = artifacts.run_summary(run)
        # 摘要按固定五阶段组织，GUI 不需要做存在性判断。
        self.assertEqual(summary["stages"]["audit"]["status"], "complete")
        self.assertEqual(summary["scope"], "formal")
        # 只完成 audit，远不到“正式完整”。
        self.assertFalse(summary["is_formal_complete"])

    def test_record_environment_writes_packages(self):
        """record_environment 落盘环境信息：Python、依赖包与请求的设备。

        期望：environment.json 存在；info 里有 python 与 packages 两个键；
        requested_device 记录调用方传进来的 "cpu"。
        """
        project = self.project()
        run = self._open(project)
        # 设备由调用方传入，记录“用户要求用什么设备跑”。
        info = artifacts.record_environment(run, "cpu")
        # 环境信息写到 <run>/environment.json。
        self.assertTrue(run.environment_path.exists())
        # 依赖版本用于事后复现；缺包时值会是 None。
        self.assertIn("python", info)
        self.assertIn("packages", info)
        self.assertEqual(info["requested_device"], "cpu")


class FixtureSmokeTests(helpers.TempDirTestCase):
    """夹具自身也要诚实：夹具写错了，上层测试就会给出假通过。"""

    def test_fake_run_writes_every_schema_file(self):
        """make_fake_run 必须写齐所有 schema 文件，并把四个阶段标成 complete。

        做法：建一个假 run，逐条检查 required 列表里的相对路径。
        期望：全部存在；audit/train/evaluation/benchmark 都是 complete。
        """
        project = self.project()
        # 一次性造出完整 run（train/evaluation/benchmark 全要）。
        run = helpers.make_fake_run(project)
        # 这些相对路径就是下游各阶段真正会读的文件。
        required = [
            "manifest.json", "config_resolved.yaml",
            "audit/data_manifest.json", "audit/dataset_stats.json", "audit/issues.csv",
            "train/results.csv", "train/args.yaml", "train/weights/best.pt",
            "evaluation/metrics.json", "evaluation/per_class.csv",
            "evaluation/curves.npz", "evaluation/curves_meta.json",
            "evaluation/confusion_matrix.npz", "evaluation/confusion_meta.json",
            "evaluation/predictions.jsonl", "evaluation/ground_truth.jsonl",
            "evaluation/cases.json", "benchmark/summary.json", "benchmark/timings.csv",
        ]
        for relative in required:
            # 缺任何一个都说明夹具与真实 schema 脱节。
            self.assertTrue((run.run_dir / relative).exists(), relative)
        # 阶段状态也要对：上层测试常据此判断“产物齐全”。
        for stage in ("audit", "train", "evaluation", "benchmark"):
            self.assertEqual(run.stage_status(stage), "complete")

    def test_project_helper_counts_match_audit(self):
        """make_project 声明的图片数必须与真实审计结果一致。

        期望：audit 状态 ok；train/val 的 num_images 等于 project.dataset 里
        记录的 counts。

        为什么需要：上层测试用 counts 写断言；夹具与审计口径不一致时，
        test_data 里的计数断言就会莫名其妙地失败。
        """
        project = self.project()
        # 本文件只在这里需要 audit_dataset，因此现场动态导入。
        audit = __import__("uavdet.data", fromlist=["audit_dataset"]).audit_dataset(project.config())
        self.assertEqual(audit["status"], "ok")
        # 夹具声明的数量必须与真实审计的口径一致。
        self.assertEqual(audit["splits"]["train"]["num_images"], project.dataset["counts"]["train"])
        self.assertEqual(audit["splits"]["val"]["num_images"], project.dataset["counts"]["val"])


if __name__ == "__main__":
    unittest.main()
