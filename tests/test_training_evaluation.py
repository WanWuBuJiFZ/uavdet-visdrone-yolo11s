"""uavdet 训练与评估的行为契约测试（规划清单 B01-B08）。

覆盖范围：
* B03 起始权重：缺失/空文件/已训练检查点都必须被 WeightError 拦下；
* B01/B04/B08 训练：参数逐项显式传给 Ultralytics、产物搬进 run 目录、
  续训只认本 run 的检查点、epoch 不重复、跑不满目标轮数不得算完成；
* B02 验证调用：val 参数逐项显式传入，record 与 plots 的联动关系；
* B05/B06/B07 导出：每类指标、曲线、混淆矩阵、逐图预测/真值的口径与落盘。

依赖与数据：
* 只用标准库 + numpy；torch 仅用于构造“假检查点”，缺失时相关用例自动跳过；
* Ultralytics 只在 InstalledVersionArgumentsTests 里真实导入，缺失时整类跳过；
* 所有 fixture 都是合成的：临时 run 目录、生成的 PNG、tests.helpers 里的假模型，
  不使用真实权重，也不写测试临时目录以外的位置。

运行方式（项目根目录）：
    .venv/bin/python -m unittest tests.test_training_evaluation -v

真实权重 / GPU：本模块都不需要；设备相关断言要求回退到 cpu。
"""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from tests import helpers
from uavdet import evaluation, training
from uavdet import ultralytics_adapter as adapter
from uavdet.artifacts import (
    begin_stage,
    complete_stage,
    fail_stage,
    open_run,
    read_json,
)
from uavdet.data import audit_dataset, prepare_dataset_view, save_audit, view_split_entries
from uavdet.devices import resolve_device
from uavdet.types import (
    CLASS_NAMES,
    NUM_CLASSES,
    AdapterError,
    EvaluationError,
    RunError,
    WeightError,
)


# ---------------------------------------------------------------------------
# fixture helpers
# ---------------------------------------------------------------------------
def _tensor(values: Any, shape: tuple[int, ...]):
    """构造与原生验证器同形的张量。

    输入：values 原值、shape 目标形状。
    返回：装了 torch 时给 torch.Tensor，否则退化成 numpy 数组——torch 是
    可选依赖，纯 numpy 环境也要能跑 capture_batch 的导出逻辑。
    """
    array = np.asarray(values, dtype=np.float32).reshape(shape)
    try:
        import torch  # noqa: PLC0415 - test-only, optional

        return torch.as_tensor(array)
    except Exception:  # noqa: BLE001 - numpy fallback keeps the test runnable
        return array


def make_init_weights(project: helpers.TempProject, name: str = "yolo11s.pt") -> Path:
    """在临时项目里造一个假的 COCO 起始权重文件。

    check_init_weights 只校验“存在、是文件、非空”和可读的元数据，文件内容
    本身无关紧要，因此写一小段字节即可，不需要真实 .pt。
    """
    path = Path(project.root) / "weights" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic-pretrained-checkpoint")
    return path


def prepare_run(
    project: helpers.TempProject,
    run_id: str = "train_run",
    *,
    config_extra: Mapping[str, Any] | None = None,
    epochs: int = 3,
) -> tuple[dict[str, Any], Any, Path]:
    """复刻 CLI 在 train 之前做的事，得到一份可训练的真实 run 目录。

    顺序与正式流水线一致：open_run → audit 阶段记录 → prepare_dataset_view。
    返回 (config, run, data_yaml)；train_model 依赖 manifest 里记录的数据视图，
    所以这里不能只 mock 配置。
    """
    # 短测必须同时缩短 close_mosaic：配置校验会检查 epochs 与它的关系。
    overrides = {"train.epochs": int(epochs),
                 "train.close_mosaic": 0 if int(epochs) < 10 else 10}
    overrides.update(dict(config_extra or {}))
    # 生成配置后立刻开放 run 目录：后续 audit 阶段与数据视图都依赖它。
    config = project.config(overrides)
    run = open_run(config, run_id)
    begin_stage(run, "audit")
    # 真实审计（不是 mock）：训练用到的 manifest_digest 就来自这里。
    audit = audit_dataset(config)
    save_audit(audit, run)
    complete_stage(
        run,
        "audit",
        status=audit["status"],
        manifest_digest=audit["manifest_digest"],
        num_images=audit["totals"]["num_images"],
    )
    # 把训练/验证图片复制或链接成本次 run 专用的数据视图。
    data_yaml = prepare_dataset_view(audit, run, config)
    return config, run, Path(data_yaml)


class _ShortYOLO(helpers.RecordingYOLO):
    """假训练器：照常记录实参，但只写 produced_epochs 行 results.csv。

    用来模拟“训练提前停了、没跑满配置轮数”的 run，验证 B04 的未完成判定。
    """

    def __init__(self, weights: Any, produced_epochs: int = 2, **kwargs: Any) -> None:
        """记录父类参数，并固定本次要“少产出”的 epoch 数。"""
        super().__init__(weights, **kwargs)
        self.produced_epochs = int(produced_epochs)

    def train(self, **kwargs: Any) -> Any:
        """先照常收到参数，再把 epochs 改小，让父类只写这么多行 results.csv。"""
        patched = dict(kwargs)
        # 把目标轮数改成更小的值，让父类只写这么多行 results.csv。
        patched["epochs"] = self.produced_epochs
        return super().train(**patched)


class _BadCsvYOLO(helpers.RecordingYOLO):
    """假训练器：train() 之后把 results.csv 改成 epoch 重复/倒退。

    模拟合并或中断导致的坏 CSV；train_model 必须拒绝它，而不是按行数猜进度。
    """

    def train(self, **kwargs: Any) -> Any:
        """先让父类正常训练，随后用 epoch 重复的坏 CSV 覆盖 results.csv。"""
        result = super().train(**kwargs)
        # 覆盖成 epoch 2 出现两次的坏 CSV（2,30 这行是倒退）。
        self.save_dir.joinpath("results.csv").write_text(
            "epoch,time\n1,10\n2,20\n2,30\n3,40\n", encoding="utf-8"
        )
        return result


# ---------------------------------------------------------------------------
# B03 - start weights
# ---------------------------------------------------------------------------
class InitWeightsTests(helpers.TempDirTestCase):
    """B03：训练起始权重的准入规则。

    每个用例都把临时配置的 train.init_weights 指向一个构造出来的文件，断言
    WeightError 是否触发，以及返回的 kind / warnings / num_classes 取值。
    目的：正式 run 绝不能悄悄从随机初始化或旧训练检查点开始。
    """
    def setUp(self) -> None:
        """每个用例一份独立的临时项目与配置，互不污染。"""
        super().setUp()
        self.project = helpers.make_project(self.tmp_path / "proj")
        self.config = self.project.config()

    def test_missing_file_is_a_weight_error(self) -> None:
        """验证：配置指向不存在的权重文件时必须报 WeightError。
        期望：错误信息含 not found 和 random initialisation，明确拒绝静默回退。
        """
        missing = Path(self.config["train"]["init_weights"])
        self.assertFalse(missing.exists())
        with self.assertRaises(WeightError) as raised:
            training.check_init_weights(self.config)
        self.assertIn("not found", str(raised.exception))
        self.assertIn("random initialisation", str(raised.exception))

    def test_empty_file_is_a_weight_error(self) -> None:
        """验证：0 字节的权重文件同样不合格。
        为什么：存在但为空的文件会让 ultralytics 抛难懂的内部错误，要在入口拦下。
        """
        path = Path(self.config["train"]["init_weights"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        with self.assertRaises(WeightError):
            training.check_init_weights(self.config)

    def test_coco_named_file_is_accepted_and_recorded(self) -> None:
        """验证：合法的 COCO 起始文件被接受，且路径/sha256 被记录。
        期望：kind=pretrained-coco；假文件读不出元数据 → warnings 非空且
        num_classes 为 None（未验证就是未验证，不去猜）。
        """
        path = make_init_weights(self.project)
        result = training.check_init_weights(self.config)
        self.assertEqual(result["kind"], "pretrained-coco")
        self.assertEqual(Path(result["path"]).resolve(), path.resolve())
        self.assertEqual(result["sha256"], helpers.sha_tree(path.parent)[path.name])
        # 假文件的元数据读不出来：这只算告警，不能猜一个 num_classes 填进去。
        self.assertTrue(result["warnings"])
        self.assertIsNone(result["num_classes"])

    def test_best_pt_without_flag_is_rejected(self) -> None:
        """验证：文件名叫 best.pt（训练检查点证据）且未放行时拒收。
        期望：错误信息点名 best.pt 并提示 allow_trained_init 开关。
        """
        best = Path(self.project.root) / "weights" / "best.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        best.write_bytes(b"synthetic-old-best")
        config = self.project.config({"train.init_weights": str(best)})
        with self.assertRaises(WeightError) as raised:
            training.check_init_weights(config)
        self.assertIn("best.pt", str(raised.exception))
        self.assertIn("allow_trained_init", str(raised.exception))

    def test_best_pt_with_config_flag_is_allowed_and_warned(self) -> None:
        """验证：train.allow_trained_init=True 时放行，但必须留下告警。
        期望：kind=trained，warnings 里有一条带 allow_trained 的说明（放行也留痕）。
        """
        best = Path(self.project.root) / "weights" / "best.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        best.write_bytes(b"synthetic-old-best")
        config = self.project.config(
            {"train.init_weights": str(best), "train.allow_trained_init": True}
        )
        result = training.check_init_weights(config)
        self.assertEqual(result["kind"], "trained")
        self.assertTrue(any("allow_trained" in text for text in result["warnings"]))

    def test_explicit_allow_trained_argument_wins(self) -> None:
        """验证：函数参数 allow_trained=True 覆盖配置里的开关。
        为什么：re-val 路径要独立于配置做判定，不能靠配置文件碰运气。
        """
        best = Path(self.project.root) / "weights" / "last.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        best.write_bytes(b"synthetic-old-last")
        config = self.project.config({"train.init_weights": str(best)})
        self.assertEqual(training.check_init_weights(config, allow_trained=True)["kind"], "trained")

    def test_checkpoint_with_visdrone_class_names_is_rejected(self) -> None:
        """验证：权重元数据里存着本项目的 10 个 VisDrone 类名时视为已训练检查点。
        构造：torch.save 一个带 names=CLASS_NAMES 与 nc=10 的假 checkpoint。
        期望：WeightError，信息含 VisDrone class names。
        """
        try:
            import torch
        except Exception:  # pragma: no cover - torch is a core dependency
            self.skipTest("torch is not importable")
        path = Path(self.project.root) / "weights" / "renamed_coco.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        # 伪造一份带本项 10 个类名的检查点元数据（真实内容不可读时也能判定）。
        model = SimpleNamespace(
            names={index: name for index, name in enumerate(CLASS_NAMES)},
            yaml={"nc": NUM_CLASSES},
        )
        # 存成 torch 能读的 dict：模拟一个训练了 300 轮的旧检查点。
        torch.save({"model": model, "epoch": 299}, str(path))
        config = self.project.config({"train.init_weights": str(path)})
        with self.assertRaises(WeightError) as raised:
            training.check_init_weights(config)
        self.assertIn("VisDrone class names", str(raised.exception))

    def test_ten_class_checkpoint_is_allowed_with_flag(self) -> None:
        """验证：同一份 10 类检查点在 allow_trained_init 放行后可用。
        期望：kind=trained 且 num_classes=10（读出的元数据被如实带出）。
        """
        try:
            import torch
        except Exception:  # pragma: no cover - torch is a core dependency
            self.skipTest("torch is not importable")
        path = Path(self.project.root) / "weights" / "renamed_coco.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        model = SimpleNamespace(names={index: name for index, name in enumerate(CLASS_NAMES)})
        torch.save({"model": model}, str(path))
        config = self.project.config(
            {"train.init_weights": str(path), "train.allow_trained_init": True}
        )
        result = training.check_init_weights(config)
        self.assertEqual(result["kind"], "trained")
        self.assertEqual(result["num_classes"], NUM_CLASSES)


# ---------------------------------------------------------------------------
# B01 / B04 / B08 - train_model
# ---------------------------------------------------------------------------
class TrainModelTests(helpers.TempDirTestCase):
    """B01/B04/B08：train_model 的参数、产物、续训与失败语义。

    setUp 建 4 张 train / 3 张 val 的临时项目、假 COCO 权重，并先生成 run 与
    数据视图（epochs=3）。_factory 注入假 YOLO 并保留创建列表，便于断言
    train() 实际收到的参数。
    """
    def setUp(self) -> None:
        """建临时项目与假 COCO 权重，并先生成一份可训练的 run 与数据视图。"""
        super().setUp()
        self.project = helpers.make_project(self.tmp_path / "proj", n_train=4, n_val=3)
        make_init_weights(self.project)
        self.config, self.run, self.data_yaml = prepare_run(self.project, epochs=3)

    def _factory(self, cls: type = helpers.RecordingYOLO, **kwargs: Any):
        """返回 (factory, created)：factory 建一个 cls 实例并记进 created。
        这样测试既能注入定制假训练器，又能读到它记录的 train_kwargs。
        """
        created: list[helpers.RecordingYOLO] = []

        def factory(weights: Any) -> helpers.RecordingYOLO:
            """每次建模都新建一个假训练器并记进 created，测试随后读它的 train_kwargs。"""
            model = cls(weights, **kwargs)
            created.append(model)
            return model

        return factory, created

    def test_b01_every_configured_parameter_is_passed(self) -> None:
        """验证：训练参数一个都不靠 Ultralytics 默认值，全部来自配置。
        构造：expected 表逐项列出配置值与固定值，与 train_kwargs 对比。
        期望：每个键都存在且相等；禁用增强（erasing 等）不出现；
        multi_scale 用 float(bool) 转成 0.0/1.0 的启停开关。
        """
        factory, created = self._factory()
        result = training.train_model(self.config, self.run, yolo_factory=factory)
        self.assertEqual(len(created), 1)
        kwargs = created[0].train_kwargs
        train = self.config["train"]

        self.assertEqual(Path(created[0].weights), Path(train["init_weights"]))
        # 期望参数表：左边是 Ultralytics 参数名，右边是配置应给出的值。
        expected = {
            "epochs": int(train["epochs"]),
            "imgsz": int(train["imgsz"]),
            "batch": int(train["batch"]),
            "workers": int(train["workers"]),
            "device": str(train["device"]),
            "optimizer": str(train["optimizer"]),
            "lr0": float(train["lr0"]),
            "lrf": float(train["lrf"]),
            "momentum": float(train["momentum"]),
            "weight_decay": float(train["weight_decay"]),
            "warmup_epochs": float(train["warmup_epochs"]),
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.1,
            "cos_lr": bool(train["cos_lr"]),
            "seed": int(train["seed"]),
            "deterministic": bool(train["deterministic"]),
            "amp": bool(train["amp"]),
            "mosaic": float(train["mosaic"]),
            "close_mosaic": int(train["close_mosaic"]),
            "hsv_h": float(train["hsv_h"]),
            "hsv_s": float(train["hsv_s"]),
            "hsv_v": float(train["hsv_v"]),
            "translate": float(train["translate"]),
            "scale": float(train["scale"]),
            "fliplr": float(train["fliplr"]),
            "flipud": float(train["flipud"]),
            "mixup": float(train["mixup"]),
            "copy_paste": float(train["copy_paste"]),
            "patience": int(train["patience"]),
            "save_period": int(train["save_period"]),
            "plots": bool(train["plots"]),
            "project": str(self.run.run_dir),
            "name": "train",
            "exist_ok": True,
            "data": str(self.data_yaml),
            "val": True,
            "iou": float(self.config["eval"]["iou"]),
            "max_det": int(self.config["eval"]["max_det"]),
            "verbose": True,
        }
        for key, value in expected.items():
            self.assertIn(key, kwargs, f"train() did not receive '{key}'")
            self.assertEqual(kwargs[key], value, f"train('{key}') got {kwargs[key]!r}")
        # multi_scale 在配置里是开关，传给 Ultralytics 时要变成 0.0/1.0。
        self.assertEqual(kwargs["multi_scale"], float(bool(train["multi_scale"])))
        # 这几项增强本项目不启用，参数里出现就说明实现混进了教程默认值。
        for forbidden in ("erasing", "auto_augment", "degrees", "shear", "perspective"):
            self.assertNotIn(forbidden, kwargs)

    def test_b01_artefacts_are_copied_into_the_run(self) -> None:
        """验证：训练产物被搬进 <run>/train，返回摘要的路径都是 run 内相对路径。
        期望：args.yaml / results.csv / weights / train.log 齐全；
        epochs_done == epochs_target == 3；resume 为 False；哈希对得上。
        """
        factory, _ = self._factory()
        result = training.train_model(self.config, self.run, yolo_factory=factory)
        for name in ("args.yaml", "results.csv", "weights/best.pt", "weights/last.pt", "train.log"):
            self.assertTrue((self.run.train_dir / name).is_file(), f"{name} missing after training")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["save_dir"], "train")
        self.assertEqual(result["results_csv"], "train/results.csv")
        self.assertEqual(result["args_yaml"], "train/args.yaml")
        self.assertEqual(result["best_weights"], "train/weights/best.pt")
        self.assertEqual(result["last_weights"], "train/weights/last.pt")
        self.assertEqual(result["epochs_done"], result["epochs_target"])
        self.assertEqual(result["epochs_target"], 3)
        self.assertFalse(result["resume"])
        self.assertIsNone(result["resumed_from"])
        self.assertEqual(result["device"]["effective"], "cpu")
        self.assertEqual(result["weights_sha256"]["best"],
                         helpers.sha_tree(self.run.train_dir)["weights/best.pt"])

    def test_b01_actual_trainer_save_dir_is_used(self) -> None:
        """验证：以训练器真正写出的 save_dir 为准，而不是假设 project/name。
        构造：假训练器偷偷把 project 改到 run 外面。
        期望：产物仍被复制回 <run>/train，摘要 save_dir 指向真实位置；
        这保证“训练器往哪写，我们就从哪搬”，不会搬错目录。
        """
        elsewhere = self.tmp_path / "somewhere_else"

        class _ElsewhereYOLO(helpers.RecordingYOLO):
            """假训练器：训练时把 project 改到 run 外面的目录。"""
            def train(self, **kwargs: Any) -> Any:
                """把输出重定向到 elsewhere 后交给父类，模拟“训练器自己决定写哪”。"""
                patched = dict(kwargs)
                # 故意把输出重定向到 run 外面，逼 train_model 以真实 save_dir 为准。
                patched["project"] = str(elsewhere)
                return super().train(**patched)

        factory, created = self._factory(_ElsewhereYOLO)
        result = training.train_model(self.config, self.run, yolo_factory=factory)
        self.assertEqual(Path(result["save_dir"]).resolve(), (elsewhere / "train").resolve())
        self.assertTrue((elsewhere / "train" / "results.csv").is_file())
        for name in ("args.yaml", "results.csv", "train.log", "weights/best.pt", "weights/last.pt"):
            self.assertTrue((self.run.train_dir / name).is_file(), f"{name} was not copied")
        self.assertEqual(training.read_results_epochs(self.run.train_dir / "results.csv"), [1, 2, 3])

    def test_b04_resume_outside_the_run_is_rejected(self) -> None:
        """验证：resume 指向本 run 之外的检查点时直接拒绝（RunError）。
        为什么：跨 run 续训会混进另一套数据/协议，续出来的结果不可比。
        """
        outside = Path(self.project.root) / "weights" / "last.pt"
        outside.parent.mkdir(parents=True, exist_ok=True)
        outside.write_bytes(b"synthetic")
        factory, _ = self._factory()
        with self.assertRaises(RunError) as raised:
            training.train_model(self.config, self.run, resume=outside, yolo_factory=factory)
        self.assertIn("not inside this run", str(raised.exception))

    def test_b04_resume_missing_checkpoint_is_rejected(self) -> None:
        """验证：resume 路径在本 run 内但文件不存在时同样拒绝。
        期望：RunError（不能退回“从头训练”假装续训成功）。
        """
        factory, _ = self._factory()
        with self.assertRaises(RunError):
            training.train_model(
                self.config, self.run,
                resume=self.run.train_dir / "weights" / "last.pt",
                yolo_factory=factory,
            )

    def test_b04_resume_uses_the_same_run_checkpoint_without_adding_epochs(self) -> None:
        """验证：续训加载本 run 的 last.pt，且 epoch 目标不会叠加。
        构造：先正常训练一次得到 last.pt，再带 resume 调一次。
        期望：工厂收到该检查点与 resume=True；epochs 仍是 3（不是 3+3）；
        results.csv 的 epoch 去重后正好 3 个。
        """
        factory, _ = self._factory()
        training.train_model(self.config, self.run, yolo_factory=factory)
        checkpoint = self.run.train_dir / "weights" / "last.pt"
        self.assertTrue(checkpoint.is_file())

        resume_factory, created = self._factory()
        result = training.train_model(
            self.config, self.run, resume=checkpoint, yolo_factory=resume_factory
        )
        self.assertEqual(Path(created[0].weights), checkpoint.resolve())
        # resume 必须是布尔 True（原生语义：从检查点记录的 epoch 继续）。
        self.assertIs(created[0].train_kwargs["resume"], True)
        # 目标轮数不会变成“已完成轮数 + 配置轮数”，这是 B04 的核心断言。
        # 目标轮数仍是配置的 3：不能被“已完成 3 轮”再加一遍变成 6。
        self.assertEqual(created[0].train_kwargs["epochs"], 3)
        self.assertEqual(result["epochs_target"], 3)
        self.assertTrue(result["resume"])
        self.assertEqual(result["resumed_from"], "train/weights/last.pt")
        epochs = training.read_results_epochs(self.run.train_dir / "results.csv")
        self.assertEqual(epochs, sorted(set(epochs)))
        self.assertEqual(len(epochs), 3)

    def test_b04_non_monotonic_results_csv_is_rejected(self) -> None:
        # 注入会写坏 results.csv 的训练器，检查单调性校验。
        """验证：results.csv 的 epoch 重复/倒退时拒绝该次训练。
        期望：RunError，信息含 repeats the epoch——坏 CSV 不能当进度证据。
        """
        factory, _ = self._factory(_BadCsvYOLO)
        with self.assertRaises(RunError) as raised:
            training.train_model(self.config, self.run, yolo_factory=factory)
        self.assertIn("repeats the epoch", str(raised.exception))

    def test_b04_unfinished_training_raises_but_keeps_artefacts(self) -> None:
        # 只产出 2 轮：模拟训练提前结束的 run。
        """验证：只跑了 2 轮（目标 3 轮）时抛错，但已产出的产物保留。
        期望：错误信息含 NOT complete 与 2 of the configured 3；
        results.csv 与 weights/best.pt 仍在，方便续训与排查。
        """
        factory, _ = self._factory(_ShortYOLO, produced_epochs=2)
        with self.assertRaises(RunError) as raised:
            training.train_model(self.config, self.run, yolo_factory=factory)
        message = str(raised.exception)
        self.assertIn("NOT complete", message)
        self.assertIn("2 of the configured 3", message)
        self.assertTrue((self.run.train_dir / "results.csv").is_file())
        self.assertTrue((self.run.train_dir / "weights" / "best.pt").is_file())
        self.assertEqual(training.read_results_epochs(self.run.train_dir / "results.csv"), [1, 2])

    def test_b08_training_failure_raises_and_never_claims_complete(self) -> None:
        """验证：训练器抛异常时，阶段状态被记为 failed 而不是 complete。
        构造：手动 begin_stage，在 except 里 fail_stage（模拟 CLI 的处理）。
        期望：stage_status 为 failed，且没有生成 best.pt。
        """
        factory, _ = self._factory(fail_train=True)
        # 模拟 CLI：先开始阶段，失败时由调用方记 fail_stage。
        begin_stage(self.run, "train")
        with self.assertRaises(RuntimeError):
            try:
                training.train_model(self.config, self.run, yolo_factory=factory)
            except RuntimeError as exc:
                # 关键：异常路径写 failed，不能让 run 看起来“完成”。
                fail_stage(self.run, "train", str(exc))
                raise
        self.assertNotEqual(self.run.stage_status("train"), "complete")
        self.assertEqual(self.run.stage_status("train"), "failed")
        self.assertFalse((self.run.train_dir / "weights" / "best.pt").exists())

    def test_load_failure_becomes_a_weight_error(self) -> None:
        """验证：模型加载阶段抛的异常被归一成 WeightError。
        为什么：加载失败本质是“权重不可用”，要让 CLI 用统一退出码处理。
        """
        factory, _ = self._factory(fail_load=True)
        with self.assertRaises(WeightError):
            training.train_model(self.config, self.run, yolo_factory=factory)


# ---------------------------------------------------------------------------
# B05 / B06 / B07 - exporter unit behaviour
# ---------------------------------------------------------------------------
class AdapterExtractionTests(unittest.TestCase):
    """B05/B06/B07：版本适配层的导出契约，不需要真 Ultralytics。

    直接用 tests.helpers 的 FakeMetrics / FakeConfusionMatrix 构造原生对象，
    检查 extract_* 的类别映射、N/A 语义、形状与元数据。
    """
    def test_b05_per_class_maps_by_class_id(self) -> None:
        # 原生数组里只有这 8 个类有数据；行号与类别 id 的对应关系见 ap_class_index。
        """验证：原生每类数组按 class_id 映射，而不是按行号硬对。
        构造：原生数组只含 0-6、8 共 8 个有效类，ap_class_index 给出映射。
        期望：导出 10 行且顺序固定；缺真值的类为 None；class 8 取到“位置 7”
        的值，class 7 不会误拿 class 8 的数字。
        """
        valid = [0, 1, 2, 3, 4, 5, 6, 8]
        metrics = helpers.FakeMetrics()
        box = metrics.box
        positions = np.arange(len(valid), dtype=float)
        # ap_class_index 是行号→类别 id 的映射：第 7 行对应类别 8。
        box.ap_class_index = np.asarray(valid, dtype=int)
        box.p = 0.50 + 0.01 * positions
        box.r = 0.40 + 0.01 * positions
        box.ap50 = 0.30 + 0.01 * positions
        box.ap = 0.20 + 0.01 * positions
        box.all_ap = np.tile((0.20 + 0.01 * positions).reshape(-1, 1), (1, 10))
        # 每类真值数：只有 8 个类有 GT，其余类应当导出 N/A。
        metrics.nt_per_class = np.array([10 if index in valid else 0 for index in range(NUM_CLASSES)])

        rows = adapter.extract_per_class(metrics)
        by_id = {row["class_id"]: row for row in rows}
        self.assertEqual([row["class_id"] for row in rows], list(range(NUM_CLASSES)))
        # 原生数组的位置 7 属于类别 8（类别 7 没有 GT），不能按行号当成类别 7。
        self.assertAlmostEqual(by_id[8]["precision"], 0.57, places=9)
        self.assertAlmostEqual(by_id[8]["ap50_95"], 0.27, places=9)
        self.assertAlmostEqual(by_id[6]["precision"], 0.56, places=9)
        self.assertIsNone(by_id[7]["precision"])
        self.assertIsNone(by_id[7]["recall"])
        self.assertIsNone(by_id[9]["precision"])
        self.assertEqual(by_id[7]["num_gt"], 0)
        self.assertEqual(by_id[7]["class_name"], CLASS_NAMES[7])

    def test_b06_no_gt_class_is_none_not_zero(self) -> None:
        """验证：没有真值的类别，P/R/AP 必须是 None（N/A），不能写成 0。
        为什么：0 会被下游画成“性能为零”，而事实是“无法计算”。
        """
        metrics = helpers.FakeMetrics(valid=[0, 1, 2])
        rows = adapter.extract_per_class(metrics)
        for index in range(NUM_CLASSES):
            row = rows[index]
            if index < 3:
                self.assertIsNotNone(row["precision"], f"class {index} should have a value")
            else:
                for key in ("precision", "recall", "ap50", "ap50_95"):
                    self.assertIsNone(row[key], f"class {index}.{key} must be N/A, not 0")

    def test_b05_curves_keep_class_order_and_mean_row(self) -> None:
        """验证：曲线导出的键、形状、类别顺序与均值行都符合冻结契约。
        构造：FakeMetrics 给出 50 点曲线。
        期望：四族曲线形状为 (11, 50)；第 0/4/9 类逐点等于原生公式；
        最后一行是前 10 类的均值；meta 记录顺序/平滑说明/版本。
        """
        metrics = helpers.FakeMetrics()
        exported = adapter.extract_curves(metrics)
        self.assertIsNotNone(exported)
        arrays, meta = exported
        for key in ("recall", "conf", "pr_precision", "f1", "p_conf", "r_conf", "valid_classes"):
            self.assertIn(key, arrays)
        points = arrays["recall"].size
        self.assertEqual(points, 50)
        self.assertEqual(arrays["conf"].shape, (points,))
        for key in ("pr_precision", "f1", "p_conf", "r_conf"):
            self.assertEqual(arrays[key].shape, (NUM_CLASSES + 1, points), key)
        self.assertEqual(arrays["valid_classes"].shape, (NUM_CLASSES,))

        # 每个类别行对应原生同类别 id 的曲线（不是数组行号）。
        recall_axis = arrays["recall"]
        for class_id in (0, 4, 9):
            expected = recall_axis * (0.9 - 0.01 * class_id)
            np.testing.assert_allclose(arrays["pr_precision"][class_id], expected, rtol=0, atol=1e-12)
        # 最后一行是前 10 类的逐点均值，供画均值曲线用。
        np.testing.assert_allclose(
            arrays["pr_precision"][NUM_CLASSES],
            arrays["pr_precision"][:NUM_CLASSES].mean(axis=0),
            atol=1e-12,
        )
        self.assertEqual(meta["mean_row_index"], NUM_CLASSES)
        self.assertEqual(meta["class_order"], list(CLASS_NAMES))
        self.assertEqual(meta["valid_classes"], list(range(NUM_CLASSES)))
        self.assertIn("no extra smoothing", meta["smoothing"])
        self.assertTrue(isinstance(meta["source"]["version"], str) and meta["source"]["version"])

    def test_b05_missing_curves_return_none_instead_of_zeros(self) -> None:
        """验证：原生对象没暴露曲线时返回 None，而不是造一组零数组。
        为什么：零曲线会被报告当成真实数据，比缺图更糟。
        """
        bare = SimpleNamespace(names={index: name for index, name in enumerate(CLASS_NAMES)},
                               box=SimpleNamespace())
        self.assertIsNone(adapter.extract_curves(bare))

    def test_b05_confusion_is_exported_true_by_predicted(self) -> None:
        """验证：混淆矩阵导出为 [真值, 预测]，与原生 [预测, 真值] 相反。
        期望：int64、(11, 11)、等于 helpers 原生矩阵的转置；
        meta 写明 true_axis=row / pred_axis=column / background_index=10。
        """
        metrics = helpers.FakeMetrics()
        exported = adapter.extract_confusion(metrics, conf=0.001, iou=0.5, version="8.4.test")
        self.assertIsNotNone(exported)
        matrix, meta = exported
        native = helpers.FakeConfusionMatrix().matrix
        self.assertEqual(matrix.dtype, np.int64)
        self.assertEqual(matrix.shape, (NUM_CLASSES + 1, NUM_CLASSES + 1))
        # 原生矩阵是 [预测, 真值]，冻结契约要 [真值, 预测]，所以导出时转置。
        np.testing.assert_array_equal(matrix, native.T.astype(np.int64))
        self.assertEqual(matrix[1, 0], native[0, 1])
        self.assertEqual(meta["true_axis"], "row")
        self.assertEqual(meta["pred_axis"], "column")
        self.assertEqual(meta["background_index"], NUM_CLASSES)
        self.assertEqual(meta["class_order"], list(CLASS_NAMES))
        self.assertEqual(meta["conf"], 0.001)
        self.assertEqual(meta["iou"], 0.5)
        self.assertIn("raw integer counts", meta["normalization"])
        self.assertEqual(meta["source_version"], "8.4.test")

    def test_b05_missing_confusion_returns_none(self) -> None:
        """验证：没有混淆矩阵时返回 None，而不是把零矩阵当成产物。
        为什么：原生 plots=False 时矩阵是零数组，导出它等于伪造 F08 输入。
        """
        bare = SimpleNamespace(names={index: name for index, name in enumerate(CLASS_NAMES)},
                               box=SimpleNamespace())
        self.assertIsNone(adapter.extract_confusion(bare))

    def test_b05_missing_per_class_arrays_raise_adapter_error(self) -> None:
        """验证：一个每类数组都没有时抛 AdapterError。
        期望：错误信息提到 per_class.csv，说明宁可失败也不凭空造这张表。
        """
        bare = SimpleNamespace(names={index: name for index, name in enumerate(CLASS_NAMES)},
                               box=SimpleNamespace())
        with self.assertRaises(Exception) as raised:
            adapter.extract_per_class(bare)
        self.assertIn("per_class.csv", str(raised.exception))

    def test_to_original_boxes_inverts_the_letterbox(self) -> None:
        """验证：letterbox 逆变换把框还原成原图像素，并把越界框裁进画面。
        构造：原图 64x48、输入 96x64，ratio_pad 给 gain 与 (0, 0) 补边。
        期望：[9,8,27,24] 还原为 [6,6,18,18]；[-5,-5,200,200] 裁到图像边界。
        """
        # 原图 64x48，letterbox 到 96x64：gain=(96/64=1.5, 64/48≈1.3333)。
        ratio_pad = ((64 / 48, 96 / 64), (0, 0))
        # 先减补边再除增益：9/1.5=6、27/1.5=18，得到原图像素框。
        boxes = adapter.to_original_boxes([[9, 8, 27, 24]], (64, 96), (48, 64), ratio_pad)
        np.testing.assert_allclose(boxes[0], [6.0, 6.0, 18.0, 18.0], atol=1e-6)
        clipped = adapter.to_original_boxes([[-5, -5, 200, 200]], (64, 96), (48, 64), ratio_pad)
        np.testing.assert_allclose(clipped[0], [0.0, 0.0, 64.0, 48.0], atol=1e-6)

    def test_b07_capture_batch_records_ids_and_original_pixel_coords(self) -> None:
        """验证：capture_batch 从一次验证批次里导出逐图预测与真值。
        构造：桩验证器实现 _prepare_batch；两张图一张有目标、一张全空。
        期望：image_id 取文件名 stem、source_rel 相对视图根；坐标已还原为原图像素；
        检测数是 NMS 后的 2 个（不是 GT 数）；零目标/零检测也各出一行且无警告。
        """
        ratio_pad = ((64 / 48, 96 / 64), (0, 0))

        class _StubValidator:
            """最小验证器桩：只提供 capture_batch 需要的 names 与 _prepare_batch。"""
            names = {index: name for index, name in enumerate(CLASS_NAMES)}

            def _prepare_batch(self, index: int, batch: Mapping[str, Any]) -> dict[str, Any]:
                """返回单图的 letterbox 参数，等价于原生验证器同一位置的私有钩子。"""
                return {
                    "cls": batch["cls"][index],
                    "bboxes": batch["bboxes"][index],
                    "ori_shape": (48, 64),
                    "imgsz": (64, 96),
                    "ratio_pad": ratio_pad,
                    "im_file": batch["im_file"][index],
                }

        batch = {
            "cls": [_tensor([0], (1,)), _tensor([], (0,))],
            "bboxes": [_tensor([[9, 8, 27, 24]], (1, 4)), _tensor([], (0, 4))],
            "im_file": ["/view/images/val/val_0000.jpg", "/view/images/val/val_0001.jpg"],
        }
        preds = [
            {"bboxes": _tensor([[9, 8, 27, 24], [30, 24, 39, 32]], (2, 4)),
             "conf": _tensor([0.9, 0.4], (2,)),
             "cls": _tensor([0, 1], (2,))},
            {"bboxes": _tensor([], (0, 4)), "conf": _tensor([], (0,)), "cls": _tensor([], (0,))},
        ]
        # capture 是逐批累积容器：预测、真值、警告与已见 id 都放这里。
        capture = {"predictions": [], "ground_truth": [], "warnings": [], "seen_ids": set(),
                   "view_root": Path("/view")}
        # 桩验证器的 _prepare_batch 返回 letterbox 参数，等价于原生私有钩子。
        adapter.capture_batch(_StubValidator(), capture, preds, batch)

        self.assertEqual([row["image_id"] for row in capture["ground_truth"]],
                         ["val_0000", "val_0001"])
        self.assertEqual([row["image_id"] for row in capture["predictions"]],
                         ["val_0000", "val_0001"])
        first_gt = capture["ground_truth"][0]
        self.assertEqual(first_gt["source_rel"], "images/val/val_0000.jpg")
        self.assertEqual((first_gt["width"], first_gt["height"]), (64, 48))
        self.assertEqual(first_gt["num_objects"], 1)
        np.testing.assert_allclose(first_gt["objects"][0]["xyxy"], [6.0, 6.0, 18.0, 18.0], atol=1e-5)
        self.assertEqual(first_gt["objects"][0]["class_name"], CLASS_NAMES[0])
        # 检测数取 NMS 之后的预测条数（2），不是 GT 条数。
        self.assertEqual(capture["predictions"][0]["num_detections"], 2)
        np.testing.assert_allclose(
            capture["predictions"][0]["detections"][1]["xyxy"],
            [20.0, 18.0, 26.0, 24.0], atol=1e-5,
        )
        # 零目标 / 零检测的图也各写一行，JSONL 的行数不能少于图片数。
        self.assertEqual(capture["ground_truth"][1]["num_objects"], 0)
        self.assertEqual(capture["predictions"][1]["num_detections"], 0)
        self.assertEqual(capture["predictions"][1]["detections"], [])
        self.assertEqual(capture["warnings"], [])


# ---------------------------------------------------------------------------
# B02 - what the native validation call actually receives
# ---------------------------------------------------------------------------
class ValidationCallTests(helpers.TempDirTestCase):
    """B02：原生验证调用实际收到的参数。

    setUp 建 run 并在 <run>/train/weights 放一个假 best.pt；_factory 注入假 YOLO，
    用 val_kwargs 核对每一项是否显式传入。
    """
    def setUp(self) -> None:
        """建项目与 run，并在 run 的 train/weights 下放一个假 best.pt。"""
        super().setUp()
        self.project = helpers.make_project(self.tmp_path / "proj", n_train=3, n_val=3)
        make_init_weights(self.project)
        self.config, self.run, self.data_yaml = prepare_run(self.project, epochs=2)
        self.weights = self.run.train_dir / "weights" / "best.pt"
        self.weights.parent.mkdir(parents=True, exist_ok=True)
        self.weights.write_bytes(b"synthetic-best")

    def _factory(self, **kwargs: Any):
        """返回 (factory, created)：每次建模都记进 created，便于读 val_kwargs。"""
        created: list[helpers.RecordingYOLO] = []

        def factory(weights: Any) -> helpers.RecordingYOLO:
            """每次建模都新建假训练器并记进 created，测试随后读它的 val_kwargs。"""
            model = helpers.RecordingYOLO(weights, **kwargs)
            created.append(model)
            return model

        return factory, created

    def test_b02_val_arguments_are_passed_explicitly(self) -> None:
        """验证：val() 的每个参数都来自配置，而不是 Ultralytics 默认值。
        期望：data/split/imgsz/conf/iou/max_det/batch/device/name/project 全部显式；
        record=False 时 image_ids 为空并带一条说明；速度字段为正。
        """
        factory, created = self._factory()
        outcome = adapter.run_native_validation(
            self.config, self.weights, self.data_yaml, "val",
            record=False, yolo_factory=factory,
        )
        self.assertEqual(len(created), 1)
        self.assertEqual(Path(created[0].weights), self.weights.resolve())
        kwargs = created[0].val_kwargs
        evaluation_cfg = self.config["eval"]
        self.assertEqual(kwargs["data"], str(self.data_yaml))
        self.assertEqual(kwargs["split"], "val")
        self.assertEqual(kwargs["imgsz"], int(evaluation_cfg["imgsz"]))
        self.assertEqual(kwargs["conf"], float(evaluation_cfg["conf"]))
        self.assertEqual(kwargs["iou"], float(evaluation_cfg["iou"]))
        self.assertEqual(kwargs["max_det"], int(evaluation_cfg["max_det"]))
        self.assertEqual(kwargs["batch"], int(evaluation_cfg["batch"]))
        self.assertEqual(kwargs["device"], "cpu")
        self.assertEqual(kwargs["name"], "val_best")
        self.assertEqual(Path(kwargs["project"]),
                         Path(self.config["project"]["workspace_root"]) / "val_runs")
        self.assertTrue(kwargs["exist_ok"])
        self.assertFalse(kwargs["verbose"])
        self.assertIsNotNone(outcome.metrics)
        self.assertEqual(outcome.image_ids, [])
        self.assertTrue(any("record=False" in text for text in outcome.warnings))
        self.assertGreater(outcome.speed["inference"], 0)
        self.assertEqual(outcome.evaluator_name, "ultralytics.DetectionValidator")

    def test_b02_plots_are_forced_on_when_the_confusion_matrix_is_needed(self) -> None:
        """验证：eval.plots=False 但需要混淆矩阵时，plots 被强制打开。
        期望：假验证器收到的 plots=True；由于它没有 recording 钩子，
        record=True 会抛 AdapterError——说明“取证”必须真的走原生验证器。
        """
        config = self.project.config({
            "train.epochs": 2, "train.close_mosaic": 0, "eval.plots": False,
        })
        factory, created = self._factory()
        with self.assertRaises(AdapterError):
            adapter.run_native_validation(
                config, self.weights, self.data_yaml, "val",
                record=True, yolo_factory=factory,
            )
        self.assertTrue(created[0].val_kwargs["plots"],
                        "the native confusion matrix is only built with plots=True")

    def test_record_true_without_the_validator_hook_raises(self) -> None:
        """验证：record=True 但没有记录型验证器钩子时抛 AdapterError。
        为什么：没有同一次遍历的证据时，不能假装逐图数据存在。
        """
        factory, _ = self._factory()
        # RecordingYOLO.val() 根本不实例化验证器，因此拿不到同一次遍历的证据。
        with self.assertRaises(AdapterError) as raised:
            adapter.run_native_validation(
                self.config, self.weights, self.data_yaml, "val",
                record=True, yolo_factory=factory,
            )
        self.assertIn("per-image predictions", str(raised.exception))

    def test_missing_weights_are_rejected_before_any_validation(self) -> None:
        """验证：权重不存在时在加载模型前就报 WeightError。
        期望：工厂一次都没被调用（created 为空），不做无谓的模型加载。
        """
        factory, created = self._factory()
        with self.assertRaises(WeightError):
            adapter.run_native_validation(
                self.config, self.tmp_path / "nope.pt", self.data_yaml, "val",
                record=False, yolo_factory=factory,
            )
        # 权重校验在建模之前：工厂一次都不该被调用。
        self.assertEqual(created, [])


# ---------------------------------------------------------------------------
# validation output must stay inside the run directory
# ---------------------------------------------------------------------------
class ValidationOutputLocationTests(helpers.TempDirTestCase):
    """验证：val() 的产物只能落在 <run>/evaluation/ultralytics，不得进 runs/。

    历史 bug：把 project/name 传给 validate() 后输出路径不生效，结果散落到
    无关的 runs/ 树里。这里同时钉住“传了什么参数”和“验证器据此写到哪”。
    """

    def setUp(self) -> None:
        """准备与验证调用相同的环境：run、数据视图与可用权重路径。"""
        super().setUp()
        self.project = helpers.make_project(self.tmp_path / "proj", n_train=3, n_val=3)
        make_init_weights(self.project)
        self.config, self.run, self.data_yaml = prepare_run(self.project, epochs=2)
        self.weights = self.run.train_dir / "weights" / "best.pt"
        self.weights.parent.mkdir(parents=True, exist_ok=True)
        self.weights.write_bytes(b"synthetic-best")

    def test_native_validation_writes_only_inside_the_run(self) -> None:
        """验证：原生验证器按 project/name 写文件时，落点仍在 run 的 evaluation 目录内。
        期望：目标目录的父链包含 evaluation_dir、目录名是 NATIVE_VAL_DIRNAME；
        workspace/val_runs 没有被创建。
        """
        created: list[Path] = []

        class _DirCreatingYOLO(helpers.RecordingYOLO):
            """模拟原生验证器：真的按 project/name 建目录并写一张混淆矩阵图。"""

            def val(self, **kwargs: Any) -> Any:
                """按 project/name 真的建目录并写图，再交给父类记录 val_kwargs。"""
                target = Path(kwargs["project"]) / str(kwargs["name"])
                target.mkdir(parents=True, exist_ok=True)
                (target / "confusion_matrix.png").write_bytes(b"native-plot")
                created.append(target)
                return super().val(**kwargs)

        factory_holder: list[Any] = []

        def factory(weights: Any) -> Any:
            """建一个会按 project/name 写目录的假验证器，并把它记下来供断言。"""
            model = _DirCreatingYOLO(weights)
            factory_holder.append(model)
            return model

        adapter.run_native_validation(
            self.config, self.weights, self.data_yaml, "val",
            record=False, yolo_factory=factory, save_dir=self.run.evaluation_dir,
        )
        self.assertEqual(len(created), 1)
        # 验证器自己报的写入目录；它必须位于 run 的 evaluation 目录之下。
        target = created[0].resolve()
        evaluation_dir = self.run.evaluation_dir.resolve()
        self.assertTrue(
            evaluation_dir in target.parents,
            f"native validation wrote outside the run: {target}",
        )
        self.assertEqual(target.name, adapter.NATIVE_VAL_DIRNAME)
        workspace_val = Path(self.config["project"]["workspace_root"]) / "val_runs"
        self.assertFalse(workspace_val.exists(),
                         "the validation must not create a directory outside the run")

    def test_validation_arguments_point_at_the_run_evaluation_dir(self) -> None:
        """验证：传入 save_dir 时参数里的 project/name 指向 run 内评估目录。
        期望：project == run.evaluation_dir、name == ultralytics、exist_ok=True。
        """
        arguments = adapter.validation_arguments(
            self.config, self.weights, self.data_yaml, "val", "cpu",
            record=True, save_dir=self.run.evaluation_dir,
        )
        self.assertEqual(Path(arguments["project"]), self.run.evaluation_dir)
        self.assertEqual(arguments["name"], adapter.NATIVE_VAL_DIRNAME)
        self.assertTrue(arguments["exist_ok"])

    def test_evaluate_model_hands_the_run_dir_to_the_default_adapter(self) -> None:
        """验证：evaluate_model 把 record=True 与 save_dir=<run>/evaluation 传给默认适配器。
        构造：临时替换 evaluation.default_adapter，记录收到的参数后恢复。
        期望：适配器收到 run 的评估目录，返回 status=ok。
        """
        seen: dict[str, Any] = {}
        original = evaluation.default_adapter

        def fake_default_adapter(config: Any, weights: Any, data_yaml: Any,
                                 split: str = "val", *, record: bool = True,
                                 save_dir: Any = None) -> Any:
            """伪装成默认适配器：记录收到的参数，然后返回一个 schema 正确的 outcome。"""
            seen.update({"split": split, "record": record, "save_dir": save_dir})
            return fake_outcome(data_yaml, self.run)

        # 临时替换默认适配器，只观察 evaluate_model 传了什么参数。
        evaluation.default_adapter = fake_default_adapter
        try:
            result = evaluation.evaluate_model(
                self.config, self.run, self.weights, split="val", data_yaml=self.data_yaml,
            )
        finally:
            evaluation.default_adapter = original
        self.assertTrue(seen["record"])
        self.assertEqual(Path(seen["save_dir"]), self.run.evaluation_dir)
        self.assertEqual(result["status"], "ok")

    def test_replacement_adapter_without_the_save_dir_argument_still_works(self) -> None:
        """验证：只实现旧签名（无 save_dir 参数）的适配器仍能工作。
        为什么：save_dir 是后加的可选参数，不能变成破坏性变更。
        """
        original = evaluation.default_adapter
        calls: list[str] = []

        def five_argument_adapter(config: Any, weights: Any, data_yaml: Any,
                                  split: str = "val", *, record: bool = True) -> Any:
            """只实现旧五参签名的适配器：不接收 save_dir，验证向后兼容。"""
            calls.append(split)
            return fake_outcome(data_yaml, self.run)

        evaluation.default_adapter = five_argument_adapter
        try:
            result = evaluation.evaluate_model(
                self.config, self.run, self.weights, split="val", data_yaml=self.data_yaml,
            )
        finally:
            evaluation.default_adapter = original
        self.assertEqual(calls, ["val"])
        self.assertEqual(result["status"], "ok")


# ---------------------------------------------------------------------------
# B01/B02 cross-check against the INSTALLED Ultralytics cfg
# ---------------------------------------------------------------------------
class InstalledVersionArgumentsTests(helpers.TempDirTestCase):
    """用已安装的 Ultralytics 校验关键字是真实参数、类型也对。

    ultralytics.cfg.get_cfg 会跑 check_dict_alignment + check_cfg，因此拼错参数名、
    用了已删除的参数（例如 half）或类型不对都会在这里失败——这正是照教程抄
    实现最容易藏住的问题。没有安装 ultralytics 时整个类跳过。
    """

    def setUp(self) -> None:
        """先确认 ultralytics 可导入（否则跳过整类），再建项目、run 与假权重。"""
        super().setUp()
        try:
            import ultralytics  # noqa: F401,PLC0415 - optional dependency
            from ultralytics.cfg import get_cfg  # noqa: F401,PLC0415
        except Exception as exc:  # noqa: BLE001 - skip on a machine without Ultralytics
            self.skipTest(f"ultralytics is not importable: {exc}")
        self.project = helpers.make_project(self.tmp_path / "proj", n_train=3, n_val=3)
        make_init_weights(self.project)
        self.config, self.run, self.data_yaml = prepare_run(self.project, epochs=3)
        self.weights = self.run.train_dir / "weights" / "best.pt"
        self.weights.parent.mkdir(parents=True, exist_ok=True)
        self.weights.write_bytes(b"synthetic-best")

    def test_training_arguments_are_real_ultralytics_arguments(self) -> None:
        """验证：training_arguments 返回的字典能被 get_cfg 原样接受。
        期望：epochs/imgsz/batch/name/exist_ok/multi_scale/iou/max_det 对得上；
        patience=0 时 EarlyStopping.patience 为 inf（关闭早停）。
        """
        from ultralytics.cfg import get_cfg

        choice = resolve_device(self.config["train"]["device"])
        arguments = training.training_arguments(self.config, self.run, self.data_yaml, choice)
        namespace = get_cfg(overrides=arguments)
        self.assertEqual(namespace.epochs, arguments["epochs"])
        self.assertEqual(namespace.imgsz, arguments["imgsz"])
        self.assertEqual(namespace.batch, arguments["batch"])
        self.assertEqual(namespace.name, "train")
        self.assertTrue(namespace.exist_ok)
        self.assertEqual(float(namespace.multi_scale), float(arguments["multi_scale"]))
        self.assertEqual(namespace.iou, arguments["iou"])
        self.assertEqual(namespace.max_det, arguments["max_det"])
        # patience=0 must disable early stopping in the installed version.
        from ultralytics.utils.torch_utils import EarlyStopping

        self.assertEqual(EarlyStopping(patience=int(namespace.patience)).patience, float("inf"))

    def test_validation_arguments_are_real_ultralytics_arguments(self) -> None:
        """验证：validation_arguments 的关键字同样是已安装版本的真实参数。
        期望：split/data/conf/max_det 与配置一致，record=True 时 plots=True。
        """
        from ultralytics.cfg import get_cfg

        arguments = adapter.validation_arguments(
            self.config, self.weights, self.data_yaml, "val", "cpu", record=True
        )
        namespace = get_cfg(overrides=arguments)
        self.assertEqual(namespace.split, "val")
        self.assertEqual(namespace.data, str(self.data_yaml))
        self.assertEqual(namespace.conf, float(self.config["eval"]["conf"]))
        self.assertEqual(namespace.max_det, int(self.config["eval"]["max_det"]))
        self.assertTrue(namespace.plots)

    def test_recording_validator_is_a_detection_validator_subclass(self) -> None:
        """验证：make_recording_validator 返回 DetectionValidator 的真子类。
        为什么：只有子类才能挂进 model.val(validator=...)，拿到同一次遍历的数据。
        """
        from ultralytics.models.yolo.detect import DetectionValidator

        capture = {"predictions": [], "ground_truth": [], "warnings": [], "seen_ids": set()}
        recorder = adapter.make_recording_validator(capture)
        self.assertTrue(issubclass(recorder, DetectionValidator))
        # 必须是子类而不是原类，否则没法挂 recording 钩子。
        self.assertIsNot(recorder, DetectionValidator)


# ---------------------------------------------------------------------------
# fixed-threshold matching
# ---------------------------------------------------------------------------
def _row(image_id: str, detections: Sequence[Mapping[str, Any]], width: int = 64,
         height: int = 48) -> dict[str, Any]:
    """构造契约形状的“逐图预测行”（含 detections 与 num_detections）。
    默认 64x48，与 helpers.write_png 生成的测试图一致，便于坐标断言。
    """
    return {
        "image_id": image_id, "source": f"/x/{image_id}.jpg", "source_rel": f"images/val/{image_id}.jpg",
        "width": width, "height": height, "num_detections": len(detections),
        "detections": [dict(item) for item in detections], "timing": {},
    }


def _gt_row(image_id: str, objects: Sequence[Mapping[str, Any]], width: int = 64,
            height: int = 48) -> dict[str, Any]:
    """构造契约形状的“逐图真值行”（含 objects 与 num_objects），与 _row 配套。"""
    return {
        "image_id": image_id, "source": f"/x/{image_id}.jpg", "source_rel": f"images/val/{image_id}.jpg",
        "width": width, "height": height, "num_objects": len(objects),
        "objects": [dict(item) for item in objects],
    }


def _det(class_id: int, confidence: float, xyxy: Sequence[float]) -> dict[str, Any]:
    """构造一个检测框字典（class_id/class_name/confidence/xyxy），坐标转成 float。"""
    return {"class_id": class_id, "class_name": CLASS_NAMES[class_id],
            "confidence": confidence, "xyxy": [float(v) for v in xyxy]}


def _obj(class_id: int, xyxy: Sequence[float]) -> dict[str, Any]:
    """构造一个真值框字典（class_id/class_name/xyxy），与 _det 的区别是没有置信度。"""
    return {"class_id": class_id, "class_name": CLASS_NAMES[class_id],
            "xyxy": [float(v) for v in xyxy]}


class MatchTests(unittest.TestCase):
    """固定阈值下的贪心一对一、同类匹配（案例分析口径，不是 mAP）。

    用 _row/_gt_row/_det/_obj 手工构造小场景，断言 TP/FP/FN 与样例挑选。
    """
    def test_greedy_one_to_one_class_aware(self) -> None:
        """验证：贪心匹配的一对一与同类约束。
        构造：同一张图 4 个候选——命中、同框重复、错类、低于 conf。
        期望：TP=1、FP=2、FN=1，precision=1/3、recall=0.5；
        definition 里明确写“这不是 mAP”。
        """
        predictions = [
            _row("a", [
                _det(0, 0.90, [0, 0, 10, 10]),      # matches GT 0
                _det(0, 0.80, [0, 0, 10, 10]),      # duplicate box: no GT left -> FP
                _det(3, 0.70, [20, 20, 30, 30]),    # right box, wrong class -> FP
                _det(1, 0.20, [40, 0, 50, 10]),     # below conf -> ignored
            ]),
            _row("b", []),
        ]
        ground_truth = [
            _gt_row("a", [_obj(0, [0, 0, 10, 10]), _obj(1, [40, 0, 50, 10])]),
            _gt_row("b", []),
        ]
        match = evaluation.match_detections(predictions, ground_truth, conf=0.25, iou=0.5)
        # 固定阈值（conf=0.25、IoU=0.5，远高于原生 mAP 的 0.001）下的逐图结果。
        image_a = match["images"][0]
        self.assertEqual(image_a["image_id"], "a")
        self.assertEqual((image_a["tp"], image_a["fp"], image_a["fn"]), (1, 2, 1))
        self.assertEqual(image_a["num_candidates"], 3)
        self.assertEqual(image_a["false_negative_indices"], [1])
        self.assertEqual(match["totals"]["tp"], 1)
        self.assertEqual(match["totals"]["fp"], 2)
        self.assertEqual(match["totals"]["fn"], 1)
        self.assertAlmostEqual(match["totals"]["precision"], 1 / 3)
        self.assertAlmostEqual(match["totals"]["recall"], 0.5)
        self.assertIn("not", match["definition"].lower())

    def test_mismatched_image_sets_are_rejected(self) -> None:
        """验证：预测与真值的图片集合不一致时抛 EvaluationError。
        为什么：静默丢图会让准确率看起来更好，必须直接报错。
        """
        with self.assertRaises(EvaluationError):
            evaluation.match_detections([_row("a", [])], [_gt_row("b", [])])

    def test_select_cases_is_deterministic_and_capped(self) -> None:
        """验证：成功/失败样例的挑选确定、可复现，且受 max_cases 限制。
        期望：两次调用除 created_at 外完全一致；成功挑中有命中的图、失败挑中漏检图；
        cases 里记录本次 conf/iou。
        """
        predictions = [
            _row("img_c", [_det(0, 0.9, [0, 0, 10, 10]), _det(0, 0.8, [0, 0, 10, 10])]),
            _row("img_a", [_det(0, 0.95, [0, 0, 10, 10])]),
            _row("img_b", []),
        ]
        ground_truth = [
            _gt_row("img_c", [_obj(0, [0, 0, 10, 10])]),
            _gt_row("img_a", [_obj(0, [0, 0, 10, 10])]),
            _gt_row("img_b", [_obj(2, [5, 5, 15, 15])]),
        ]
        match = evaluation.match_detections(predictions, ground_truth, conf=0.25, iou=0.5)
        cases = evaluation.select_cases(match, max_cases=1)
        self.assertEqual([item["image_id"] for item in cases["successful"]], ["img_a"])
        self.assertEqual([item["image_id"] for item in cases["failure"]], ["img_b"])
        self.assertEqual(cases["successful"][0]["num_gt"], 1)
        self.assertIn("false_negative", cases["failure"][0]["failure_kinds"])
        self.assertEqual(cases["conf"], 0.25)
        self.assertEqual(cases["iou"], 0.5)
        again = evaluation.select_cases(match, max_cases=1)
        for key in ("successful", "failure"):
            for left, right in zip(cases[key], again[key]):
                left.pop("created_at", None)
                self.assertEqual(left, right)


# ---------------------------------------------------------------------------
# evaluate_model (B05 / B06 / B07 + the full artefact set)
# ---------------------------------------------------------------------------
def fake_outcome(
    data_yaml: Path,
    run: Any,
    *,
    metrics: Any = None,
    valid_classes: Sequence[int] | None = None,
) -> adapter.ValidationOutcome:
    """构造与原生 ValidationOutcome 同形的对象，供 evaluate_model 测试使用。

    图片 id 与尺寸取自真实数据视图（像原生 pass 一样）；三张图依次是
    “两个目标全命中”“空图”“一个误检”，覆盖成功与失败两条路径。
    """
    # 图片 id/尺寸取自真实数据视图，与原生验证那次遍历保持一致。
    # 图片 id 与尺寸取自真实数据视图，保证与原生 pass 的口径一致。
    entries = view_split_entries(data_yaml, "val")
    predictions = []
    ground_truth = []
    for index, entry in enumerate(entries):
        width, height = int(entry["width"]), int(entry["height"])
        # 第 0 张：两个 GT 都命中（其中第二个框故意偏 1 像素）。
        if index == 0:
            ground_truth.append(_gt_row(entry["image_id"], [_obj(0, [6, 6, 18, 18]),
                                                           _obj(3, [28, 20, 46, 36])],
                                        width=width, height=height))
            predictions.append(_row(entry["image_id"], [_det(0, 0.93, [6, 6, 18, 18]),
                                                        _det(3, 0.81, [29, 21, 47, 37])],
                                    width=width, height=height))
        # 第 1 张：空图，验证“零检测也要落一行”。
        elif index == 1:
            ground_truth.append(_gt_row(entry["image_id"], [], width=width, height=height))
            predictions.append(_row(entry["image_id"], [], width=width, height=height))
        else:
            ground_truth.append(_gt_row(entry["image_id"], [], width=width, height=height))
            # 其余图只有预测没有 GT：用来制造误检（FP）样例。
            predictions.append(_row(entry["image_id"], [_det(5, 0.66, [4, 4, 20, 20])],
                                    width=width, height=height))
    return adapter.ValidationOutcome(
        metrics=metrics if metrics is not None else helpers.FakeMetrics(),
        predictions=predictions,
        ground_truth=ground_truth,
        image_ids=[row["image_id"] for row in ground_truth],
        speed={"preprocess": 1.2, "inference": 8.5, "postprocess": 0.7, "loss": 0.0},
        evaluator_name="ultralytics.DetectionValidator",
        evaluator_version="8.4.test",
        warnings=[],
        details={"confusion_conf": 0.001, "confusion_iou": 0.5, "iou_nms": 0.7},
    )


class _Adapter:
    """可调用的假适配器：记录每次调用的参数，返回预设 outcome。
    不跑真验证，只用来验证 evaluate_model 的调用约定与产物落盘。
    """
    def __init__(self, outcome: Any) -> None:
        """保存预设的 outcome，并准备调用参数记录列表。"""
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def __call__(self, config: Any, weights: Any, data_yaml: Any, split: str = "val", *,
                 record: bool = True) -> Any:
        """记录本次调用参数后直接返回 outcome，不执行任何真实验证。"""
        self.calls.append({"config": config, "weights": str(weights),
                           "data_yaml": str(data_yaml), "split": split, "record": record})
        return self.outcome


class EvaluateModelTests(helpers.TempDirTestCase):
    """B05/B06/B07：evaluate_model 的完整产物契约。

    setUp 在 run 里放一个假 best.pt；_evaluate 用 _Adapter 注入 fake_outcome，
    因此用例只关心“写出了什么、内容对不对”，不关心原生验证怎么跑。
    """
    def setUp(self) -> None:
        """建项目与 run，并在 weights 目录写入假 best.pt 供评估使用。"""
        super().setUp()
        self.project = helpers.make_project(self.tmp_path / "proj", n_train=4, n_val=3)
        make_init_weights(self.project)
        self.config, self.run, self.data_yaml = prepare_run(self.project, epochs=2)
        (self.run.train_dir / "weights").mkdir(parents=True, exist_ok=True)
        self.weights = self.run.train_dir / "weights" / "best.pt"
        self.weights.write_bytes(b"synthetic-best")

    def _evaluate(self, outcome: Any = None) -> tuple[dict[str, Any], _Adapter]:
        """用假适配器跑一次 evaluate_model；不给 outcome 时用默认 fake_outcome。
        返回 (摘要, 适配器)——适配器里能看到调用参数。
        """
        fake = _Adapter(outcome if outcome is not None else fake_outcome(self.data_yaml, self.run))
        result = evaluation.evaluate_model(
            self.config, self.run, self.weights, split="val",
            data_yaml=self.data_yaml, adapter=fake,
        )
        return result, fake

    def test_b05_b07_all_contract_files_are_written(self) -> None:
        """验证：评估目录下契约文件齐全，metrics.json 的内容与口径正确。
        期望：EVALUATION_FILES + curves/confusion 都在；run_id/scope/split/图片数/
        实例数/mAP/权重哈希/评估器版本/cases 计数/速度都对得上。
        """
        result, fake = self._evaluate()
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0]["split"], "val")
        self.assertTrue(fake.calls[0]["record"])
        directory = self.run.evaluation_dir
        for name in (*evaluation.EVALUATION_FILES, "curves.npz", "curves_meta.json",
                     "confusion_matrix.npz", "confusion_meta.json"):
            self.assertTrue((directory / name).is_file(), f"{name} missing")

        metrics = read_json(directory / "metrics.json")
        self.assertEqual(metrics["run_id"], self.run.run_id)
        self.assertEqual(metrics["scope"], "formal")
        self.assertEqual(metrics["split"], "val")
        self.assertEqual(metrics["num_images"], 3)
        self.assertEqual(metrics["num_instances"], 2)
        self.assertEqual(metrics["status"], "ok")
        self.assertAlmostEqual(metrics["map50"], 0.6)
        self.assertAlmostEqual(metrics["map50_95"], 0.4)
        self.assertAlmostEqual(metrics["precision"], 0.8)
        self.assertAlmostEqual(metrics["recall"], 0.7)
        self.assertEqual(metrics["weights_sha256"], helpers.sha_tree(self.weights.parent)["best.pt"])
        self.assertEqual(metrics["evaluator_version"], "8.4.test")
        self.assertEqual(metrics["evaluator_name"], "ultralytics.DetectionValidator")
        self.assertEqual(metrics["cases"]["conf"], 0.25)
        self.assertEqual(metrics["cases"]["iou"], 0.5)
        self.assertEqual(metrics["cases"]["tp"], 2)
        self.assertEqual(metrics["cases"]["fp"], 1)
        self.assertEqual(metrics["cases"]["fn"], 0)
        self.assertGreater(metrics["speed_ms"]["total"], 0)
        self.assertIn("not", metrics["pr_definition"].lower())
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["num_images"], 3)
        self.assertEqual(result["weights_sha256"], metrics["weights_sha256"])

    def test_b07_jsonl_ids_are_stable_and_coordinates_are_original_pixels(self) -> None:
        """验证：predictions/ground_truth 每图一行、顺序稳定、坐标是原图像素。
        期望：image_id 顺序与数据视图一致；零检测图仍有一行；所有框在画面内；
        class_name 与 class_id 对应。
        """
        self._evaluate()
        directory = self.run.evaluation_dir
        predictions = helpers.assert_jsonl_parses(self, directory / "predictions.jsonl")
        ground_truth = helpers.assert_jsonl_parses(self, directory / "ground_truth.jsonl")
        entries = view_split_entries(self.data_yaml, "val")
        expected_ids = [str(entry["image_id"]) for entry in entries]
        self.assertEqual([row["image_id"] for row in predictions], expected_ids)
        self.assertEqual([row["image_id"] for row in ground_truth], expected_ids)
        # 每张图一行，包括那张零检测的图。
        self.assertEqual(len(predictions), len(entries))
        zero = [row for row in predictions if row["num_detections"] == 0]
        self.assertEqual(len(zero), 1)
        self.assertEqual(zero[0]["detections"], [])
        first = predictions[0]
        self.assertEqual((first["width"], first["height"]), (64, 48))
        self.assertEqual([det["xyxy"] for det in first["detections"]],
                         [[6.0, 6.0, 18.0, 18.0], [29.0, 21.0, 47.0, 37.0]])
        for row in predictions:
            for det in row["detections"]:
                x1, y1, x2, y2 = det["xyxy"]
                self.assertTrue(0 <= x1 <= x2 <= row["width"])
                self.assertTrue(0 <= y1 <= y2 <= row["height"])
                self.assertEqual(det["class_name"], CLASS_NAMES[det["class_id"]])
        self.assertEqual(ground_truth[0]["num_objects"], 2)
        self.assertEqual(ground_truth[0]["objects"][1]["xyxy"], [28.0, 20.0, 46.0, 36.0])

    def test_b06_per_class_uses_na_for_classes_without_gt(self) -> None:
        """验证：per_class.csv 对没有真值的类别写 N/A。
        期望：10 行且顺序固定；有真值的类有数值；无真值的类四个指标都是 N/A。
        """
        self._evaluate()
        rows = helpers.read_csv_rows(self.run.evaluation_dir / "per_class.csv")
        self.assertEqual(len(rows), NUM_CLASSES)
        by_id = {int(row["class_id"]): row for row in rows}
        self.assertEqual(by_id[0]["num_gt"], "1")
        self.assertEqual(by_id[3]["num_gt"], "1")
        self.assertNotEqual(by_id[0]["precision"], "N/A")
        for class_id in (2, 5, 7, 9):
            self.assertEqual(by_id[class_id]["num_gt"], "0")
            for column in ("precision", "recall", "ap50", "ap50_95"):
                self.assertEqual(by_id[class_id][column], "N/A",
                                 f"class {class_id}.{column} must be N/A, not 0")
        self.assertEqual([row["class_name"] for row in rows], list(CLASS_NAMES))

    def test_b05_curves_and_confusion_are_written_from_the_same_metrics(self) -> None:
        """验证：曲线与混淆矩阵由同一份原生指标导出并落盘。
        期望：curves.npz 键/形状/dtype 正确；meta 记录均值行与类别顺序；
        混淆矩阵等于原生矩阵转置，meta 记录轴向与阈值。
        """
        self._evaluate()
        directory = self.run.evaluation_dir
        with np.load(directory / "curves.npz") as data:
            for key in ("recall", "conf", "pr_precision", "f1", "p_conf", "r_conf", "valid_classes"):
                self.assertIn(key, data.files)
            self.assertEqual(data["pr_precision"].shape[0], NUM_CLASSES + 1)
            self.assertEqual(data["pr_precision"].dtype, np.float64)
        curves_meta = read_json(directory / "curves_meta.json")
        self.assertEqual(curves_meta["mean_row_index"], NUM_CLASSES)
        self.assertEqual(curves_meta["class_order"], list(CLASS_NAMES))
        self.assertEqual(curves_meta["source"]["version"], "8.4.test")
        with np.load(directory / "confusion_matrix.npz") as data:
            matrix = data["matrix"]
        self.assertEqual(matrix.dtype, np.int64)
        self.assertEqual(matrix.shape, (NUM_CLASSES + 1, NUM_CLASSES + 1))
        np.testing.assert_array_equal(matrix, helpers.FakeConfusionMatrix().matrix.T)
        confusion_meta = read_json(directory / "confusion_meta.json")
        self.assertEqual(confusion_meta["true_axis"], "row")
        self.assertEqual(confusion_meta["pred_axis"], "column")
        self.assertEqual(confusion_meta["conf"], 0.001)
        self.assertEqual(confusion_meta["iou"], 0.5)
        self.assertEqual(confusion_meta["background_index"], NUM_CLASSES)

    def test_cases_json_separates_the_fixed_threshold_analysis(self) -> None:
        """验证：cases.json 明确是固定阈值（conf=0.25、IoU=0.5）的分析。
        期望：成功/失败样例正确；selection_rules 说明它与原生 mAP 分开；
        evaluation.log 里出现 NOT mAP，避免读者混用两个口径。
        """
        self._evaluate()
        cases = read_json(self.run.evaluation_dir / "cases.json")
        self.assertEqual(cases["conf"], 0.25)
        self.assertEqual(cases["iou"], 0.5)
        self.assertEqual([item["image_id"] for item in cases["successful"]],
                         [view_split_entries(self.data_yaml, "val")[0]["image_id"]])
        self.assertEqual(len(cases["failure"]), 1)
        self.assertIn("false_positive", cases["failure"][0]["failure_kinds"])
        self.assertIn("separate from the native mAP", cases["selection_rules"]["threshold_note"])
        log = (self.run.evaluation_dir / "evaluation.log").read_text(encoding="utf-8")
        self.assertIn("NOT mAP", log)

    def test_rerun_replaces_the_jsonl_instead_of_appending(self) -> None:
        """验证：同一 run 重跑评估时覆盖 JSONL 而不是追加。
        期望：第二次评估后 predictions.jsonl 仍是 3 行（不是 6 行）。
        """
        self._evaluate()
        self._evaluate()
        lines = (self.run.evaluation_dir / "predictions.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 3)

    def test_image_set_mismatch_is_rejected(self) -> None:
        """验证：适配器只返回 2 张图（数据视图有 3 张）时拒绝评估。
        期望：EvaluationError 提到 lists 3；metrics.json 被写成 failed，
        失败的评估不能留下“成功”的声明。
        """
        outcome = fake_outcome(self.data_yaml, self.run)
        outcome.predictions = outcome.predictions[:2]
        outcome.ground_truth = outcome.ground_truth[:2]
        # 只留 2 张：让 image_ids 与数据视图的 3 张不一致。
        outcome.image_ids = outcome.image_ids[:2]
        with self.assertRaises(EvaluationError) as raised:
            self._evaluate(outcome)
        self.assertIn("lists 3", str(raised.exception))
        # 评估失败后 metrics.json 必须写 failed，不能留下“成功”的声明。
        metrics = read_json(self.run.evaluation_dir / "metrics.json")
        self.assertEqual(metrics["status"], "failed")

    def test_eight_class_metrics_are_rejected(self) -> None:
        # 造一个 8 类指标对象：类别数与项目固定的 10 类冲突。
        """验证：8 类指标对象被拒（本项目固定 10 类）。
        期望：WeightError 含 do not describe 10 classes。
        """
        metrics = helpers.FakeMetrics(num_classes=8)
        metrics.names = {index: CLASS_NAMES[index] for index in range(8)}
        outcome = fake_outcome(self.data_yaml, self.run, metrics=metrics)
        with self.assertRaises(WeightError) as raised:
            self._evaluate(outcome)
        self.assertIn("do not describe 10 classes", str(raised.exception))

    def test_wrong_class_order_is_rejected(self) -> None:
        """验证：类名顺序与 CLASS_NAMES 不符时拒绝。
        期望：WeightError 提到 class order——类别错序会让所有指标张冠李戴。
        """
        metrics = helpers.FakeMetrics()
        metrics.names = {index: name for index, name in enumerate(reversed(CLASS_NAMES))}
        outcome = fake_outcome(self.data_yaml, self.run, metrics=metrics)
        with self.assertRaises(WeightError) as raised:
            self._evaluate(outcome)
        self.assertIn("class order", str(raised.exception))

    def test_adapter_failure_is_wrapped_and_logged(self) -> None:
        """验证：适配器抛异常时被包装成 EvaluationError 并写日志。
        期望：错误信息保留原始消息；evaluation.log 记录 FAILED。
        """
        class _Broken:
            """只会抛异常的适配器，用来验证错误被包装并写进日志。"""
            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                """无条件抛 RuntimeError，模拟原生验证器内部崩溃。"""
                raise RuntimeError("native validator exploded")

        with self.assertRaises(EvaluationError) as raised:
            evaluation.evaluate_model(
                self.config, self.run, self.weights, split="val",
                data_yaml=self.data_yaml, adapter=_Broken(),
            )
        self.assertIn("native validator exploded", str(raised.exception))
        log = (self.run.evaluation_dir / "evaluation.log").read_text(encoding="utf-8")
        self.assertIn("FAILED", log)

    def test_missing_weights_are_rejected(self) -> None:
        """验证：评估权重不存在时在调用适配器前就报 WeightError。"""
        with self.assertRaises(WeightError):
            evaluation.evaluate_model(
                self.config, self.run, self.run.train_dir / "weights" / "nope.pt",
                data_yaml=self.data_yaml, adapter=_Adapter(fake_outcome(self.data_yaml, self.run)),
            )


# 直接执行本文件时在这里就启动 unittest，因此本行之后定义的类不会被收集；
# 日常请用 .venv/bin/python -m unittest tests.test_training_evaluation 运行整个模块。
if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class CaseFallbackTests(unittest.TestCase):
    """验证：严格口径挑不出成功样例时的宽松降级必须被记录，不能静默。

    宽松档要求 tp>=3、precision>=0.8、tp/num_gt>=0.4，且 reason 与 criterion
    里都写明用了哪一档，报告图注才能说清楚。
    """

    def _match(self, images):
        """拼一个 match_detections 返回值的最小替身（只含 cases 挑选用到的字段）。"""
        return {"conf": 0.25, "iou": 0.5, "images": images}

    def test_strict_cases_win_and_are_labelled(self):
        """验证：存在严格成功样例时，criterion 记为 strict_no_fn_no_fp。
        期望：只挑“零漏检零误检”的那张，并给每条记录打上同一 criterion。
        """
        from uavdet import evaluation

        match = self._match([
            {"image_id": "perfect", "num_gt": 2, "tp": 2, "fp": 0, "fn": 0,
             "max_conf": 0.9, "num_candidates": 2},
            {"image_id": "dense", "num_gt": 10, "tp": 9, "fp": 0, "fn": 1,
             "max_conf": 0.9, "num_candidates": 9},
        ])
        cases = evaluation.select_cases(match, max_cases=2)
        self.assertEqual(cases["successful_criterion"], "strict_no_fn_no_fp")
        self.assertEqual([c["image_id"] for c in cases["successful"]], ["perfect"])
        self.assertEqual(cases["successful"][0]["criterion"], "strict_no_fn_no_fp")

    def test_relaxed_tier_requires_high_precision_and_is_labelled(self):
        """验证：没有严格样例时退到宽松档，并明确标注。
        期望：criterion=relaxed_high_precision_partial_recall；只挑高精度那张；
        reason 含 relaxed success、selection_rules 含 successful_relaxed。
        """
        from uavdet import evaluation

        match = self._match([
            {"image_id": "good", "num_gt": 10, "tp": 6, "fp": 1, "fn": 4,
             "max_conf": 0.8, "num_candidates": 7},
            {"image_id": "sloppy", "num_gt": 10, "tp": 5, "fp": 5, "fn": 5,
             "max_conf": 0.7, "num_candidates": 10},
        ])
        cases = evaluation.select_cases(match, max_cases=2)
        self.assertEqual(cases["successful_criterion"], "relaxed_high_precision_partial_recall")
        self.assertEqual([c["image_id"] for c in cases["successful"]], ["good"])
        self.assertIn("relaxed success", cases["successful"][0]["reason"])
        self.assertIn("successful_relaxed", cases["selection_rules"])

    def test_no_candidate_stays_empty(self):
        """验证：宽松档也不达标时，成功列表保持为空。
        期望：successful=[]，criterion 仍报严格档（没有假装降级成功）。
        """
        from uavdet import evaluation

        match = self._match([
            {"image_id": "bad", "num_gt": 10, "tp": 1, "fp": 4, "fn": 9,
             "max_conf": 0.4, "num_candidates": 5},
        ])
        cases = evaluation.select_cases(match, max_cases=2)
        self.assertEqual(cases["successful"], [])
        self.assertEqual(cases["successful_criterion"], "strict_no_fn_no_fp")


class CompletenessExpectationTests(unittest.TestCase):
    """验证：冒烟 run 不能拿正式协议的 548 张期望去判“不完整”。

    期望图片数由 scope 决定：formal 用 expected_*，smoke 用 smoke_*。
    """

    def _config(self, scope):
        """造一份只含 scope 与 data 计数的最小配置，formal/smoke 共用。"""
        return {
            "scope": scope,
            "data": {
                "val_split": "val", "train_split": "train",
                "expected_val_images": 548, "expected_train_images": 6471,
                "smoke_val_images": 10, "smoke_train_images": 20,
            },
        }

    def test_scope_aware_expected_counts(self):
        """验证：_expected_images_for_split 按 scope 返回对应期望值。
        期望：formal 是 548/6471，smoke 是 10/20；未建模的 split 返回 None。
        """
        from uavdet.evaluation import _expected_images_for_split

        formal = self._config("formal")
        smoke = self._config("smoke")
        self.assertEqual(_expected_images_for_split(formal, "val"), 548)
        self.assertEqual(_expected_images_for_split(formal, "train"), 6471)
        self.assertEqual(_expected_images_for_split(smoke, "val"), 10)
        self.assertEqual(_expected_images_for_split(smoke, "train"), 20)
        self.assertIsNone(_expected_images_for_split(formal, "test"))


class MaxDetWarningTests(unittest.TestCase):
    """验证：检测数触到 max_det 的图片必须被报出来，不能静默截断。

    密场景下 conf=0.001 时候选框很容易超过上限，从而悄悄压低召回。
    """

    def test_hit_ids_are_detected(self):
        """验证：_max_det_hit_ids 找出 num_detections >= max_det 的图片。
        期望：max_det=300 时返回 a、c；max_det<=0 视为不限制，返回空列表。
        """
        from uavdet.evaluation import _max_det_hit_ids

        predictions = [
            {"image_id": "a", "num_detections": 300},
            {"image_id": "b", "num_detections": 299},
            {"image_id": "c", "num_detections": 500},
            {"image_id": "d", "num_detections": 0},
            {"image_id": "e"},
        ]
        self.assertEqual(_max_det_hit_ids(predictions, 300), ["a", "c"])
        self.assertEqual(_max_det_hit_ids(predictions, 1000), [])
        self.assertEqual(_max_det_hit_ids(predictions, 0), [])


class ValidationArgumentRegressionTests(unittest.TestCase):
    """B02 回归：验证器必须收到配置值，而不是 Ultralytics 的默认值。

    直接读真实的 configs/project.yaml，再用 apply_overrides 改成非默认值。
    """

    def test_non_default_max_det_conf_and_iou_reach_the_validator(self):
        """验证：非默认的 max_det/conf/iou/batch/imgsz 原样进入验证参数。
        为什么：这些值一旦被默认值顶掉，评估协议就与训练配置不一致。
        """
        from uavdet import ultralytics_adapter as adapter
        from uavdet.config import apply_overrides, load_config

        base = load_config("configs/project.yaml")
        config = apply_overrides(base, {"eval.max_det": 777, "eval.conf": 0.02,
                                        "eval.iou": 0.6, "eval.batch": 3, "eval.imgsz": 512})
        args = adapter.validation_arguments(config, __import__("pathlib").Path("w.pt"),
                                            __import__("pathlib").Path("d.yaml"), "val", "cpu")
        self.assertEqual(args["max_det"], 777)
        self.assertAlmostEqual(args["conf"], 0.02)
        self.assertAlmostEqual(args["iou"], 0.6)
        self.assertEqual(args["batch"], 3)
        self.assertEqual(args["imgsz"], 512)

    def test_split_and_output_location_reach_the_validator(self):
        """验证：split=train、device、save_dir 与 plots(record=True) 都传到位。
        期望：project 指向给定 save_dir；record 时 plots=True。
        """
        from pathlib import Path

        from uavdet import ultralytics_adapter as adapter
        from uavdet.config import load_config

        config = load_config("configs/project.yaml")
        args = adapter.validation_arguments(config, Path("w.pt"), Path("d.yaml"), "train", "cpu",
                                            record=True, save_dir=Path("/tmp/run/evaluation"))
        self.assertEqual(args["split"], "train")
        self.assertEqual(args["device"], "cpu")
        self.assertEqual(Path(str(args["project"])), Path("/tmp/run/evaluation"))
        self.assertTrue(args["plots"], "confusion matrix needs plots enabled when recording")


class CaseSelectionArtifactTests(unittest.TestCase):
    """计划 02 §2：cases 产物记录每图特征与显式指定的 image id。

    点名图片优先且标 user_selected；不存在的 id 记进 ignored_case_images。
    """

    def _images(self):
        """两张已匹配好的图：a 全命中、b 有误检与漏检，带类别与相对面积特征。"""
        return [
            {"image_id": "a", "num_gt": 3, "num_detections": 3, "num_candidates": 3,
             "classes": ["car", "pedestrian"], "gt_median_rel_area": 0.0012,
             "tp": 3, "fp": 0, "fn": 0, "max_conf": 0.9},
            {"image_id": "b", "num_gt": 5, "num_detections": 4, "num_candidates": 4,
             "classes": ["truck"], "gt_median_rel_area": 0.004,
             "tp": 3, "fp": 1, "fn": 2, "max_conf": 0.7},
        ]

    def test_features_and_explicit_ids_are_recorded(self):
        """验证：显式 image id 与每图特征都被写进 cases。
        期望：b 排第一且 criterion=user_selected，带 classes 与 gt_median_rel_area；
        missing 进 ignored；自动档仍挑到 a。
        """
        from uavdet import evaluation

        match = {"conf": 0.25, "iou": 0.5, "images": self._images()}
        cases = evaluation.select_cases(match, max_cases=3, explicit_ids=["b", "missing"])
        self.assertEqual(cases["explicit_case_images"], ["b"])
        self.assertEqual(cases["ignored_case_images"], ["missing"])
        self.assertEqual(cases["successful"][0]["image_id"], "b")
        self.assertEqual(cases["successful"][0]["criterion"], "user_selected")
        self.assertEqual(cases["successful"][0]["classes"], ["truck"])
        self.assertAlmostEqual(cases["successful"][0]["gt_median_rel_area"], 0.004)
        self.assertIn("explicitly requested", cases["successful"][0]["reason"].lower())
        automatic = [item for item in cases["successful"] if item["criterion"] != "user_selected"]
        self.assertTrue(automatic and automatic[0]["image_id"] == "a")
        self.assertEqual(automatic[0]["classes"], ["car", "pedestrian"])
        self.assertTrue(cases["failure"][0]["classes"])


class ZeroAreaAccountingTests(unittest.TestCase):
    """验证：被裁成零面积的框要计数上报，而不是从统计里消失。

    这类框永远匹配不上任何 GT，但导出必须如实反映验证器的输出。
    """
    def test_zero_area_detections_are_counted_not_hidden(self):
        """验证：_zero_area_count 统计宽或高 <= 0 的检测框。
        期望：3 张图里共 2 个零面积框（[5,5,5,9] 与 [3,3,9,3]）。
        """
        from uavdet.evaluation import _zero_area_count

        predictions = [
            {"detections": [{"xyxy": [0, 0, 10, 10]}, {"xyxy": [5, 5, 5, 9]}]},
            {"detections": [{"xyxy": [3, 3, 9, 3]}]},
            {"detections": []},
        ]
        self.assertEqual(_zero_area_count(predictions), 2)
