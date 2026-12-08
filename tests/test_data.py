"""数据集审计与数据视图的测试（验收项 A03-A08）。

覆盖四块：
* 审计的通过路径：干净数据集必过、每类计数与总数自洽、清单摘要基于内容、
  审计只读不写、空标签（背景帧）合法、面积直方图与逐图目标数可核对；
* 审计的失败路径：坏图、负宽高框、越界类别、孤儿标签、图片数不符、
  跨划分重复（error）与划分内重复（warning）、重复标注行；
* 坐标换算：标签 (cx,cy,w,h) → 像素 xyxy 的验收样例，以及零面积框被拒；
* 数据视图：复制而不软链、源目录零改动、命中缓存时复用、smoke 只取子集、
  退化框修复只在视图副本里生效。

依赖 tests.helpers 合成的“VisDrone 形状”迷你数据集（临时目录），
不需要 torch，也不会碰真实数据集。

运行方式（在项目根目录）：
    .venv/bin/python -m unittest tests.test_data -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

from tests import helpers

from uavdet.artifacts import open_run
from uavdet.data import (
    audit_dataset,
    dataset_stats,
    label_row_to_xyxy,
    load_view_manifest,
    normalized_box_to_pixels,
    prepare_dataset_view,
    save_audit,
    split_dir_paths,
    view_split_entries,
)
from uavdet.types import CLASS_NAMES, DataError


class AuditHappyPathTests(helpers.TempDirTestCase):
    """审计的通过路径：干净数据集必须稳定通过，且各计数互相自洽。"""
    def test_clean_dataset_passes_and_counts_add_up(self):
        """A07：干净数据集通过；固定 0-9 类别顺序，总数等于真值框数量。

        输入：train=5 张、val=3 张，每张 2 个框的合成数据集。
        期望：status=="ok"、failures 为空；每 split 图片数正确；per_class 的
        键顺序等于 CLASS_NAMES；每类计数之和等于该 split 的 num_instances；
        总图片数 8；清单里每张图恰好出现一次。
        """
        # 5+3 张图：数量小，审计几毫秒就能跑完。
        project = self.project(n_train=5, n_val=3)
        # 审计只读：传配置进去，返回 JSON 安全的统计 dict。
        audit = audit_dataset(project.config())
        # status 由“没有任何 error 级 issue”决定。
        self.assertEqual(audit["status"], "ok")
        self.assertEqual(audit["failures"], [])
        self.assertEqual(audit["splits"]["train"]["num_images"], 5)
        self.assertEqual(audit["splits"]["val"]["num_images"], 3)
        # per_class 是 类名 -> 数量 的 dict，键顺序必须与全局类别表一致。
        per_class = audit["splits"]["train"]["per_class"]
        self.assertEqual(list(per_class), list(CLASS_NAMES))
        # 每类之和必须等于该 split 的真值框总数。
        self.assertEqual(sum(per_class.values()), audit["splits"]["train"]["num_instances"])
        self.assertEqual(audit["totals"]["num_images"], 8)
        # 两个 split 的 num_instances 之和等于总量。
        self.assertEqual(sum(audit["totals"]["num_instances"] for _ in range(1)),
                         audit["splits"]["train"]["num_instances"]
                         + audit["splits"]["val"]["num_instances"])
        # the manifest lists every image once
        # 清单里每张图恰好列一次：(split, image_id) 组合唯一。
        self.assertEqual(len(audit["images"]), 8)
        self.assertEqual(len({(e["split"], e["image_id"]) for e in audit["images"]}), 8)

    def test_manifest_digest_is_content_based(self):
        """清单摘要基于内容：同一份数据摘要相同，改一个像素就变。

        期望：连续两次审计摘要相同；把一张 train 图重写成不同颜色后摘要变化。
        """
        project = self.project()
        # 第一次审计的基准摘要。
        first = audit_dataset(project.config())
        # 什么都没改：摘要必须一致（不依赖时间戳或遍历顺序）。
        second = audit_dataset(project.config())
        self.assertEqual(first["manifest_digest"], second["manifest_digest"])
        # 换掉一张 train 图的像素内容（尺寸不变）。
        image = next(project.dataset["images"]["train"].glob("*.jpg"))
        helpers.write_png(image, project.dataset["width"], project.dataset["height"],
                          colour=(9, 9, 9))
        # 内容变了，摘要必须跟着变，否则缓存复用会把旧数据当新数据。
        third = audit_dataset(project.config())
        self.assertNotEqual(first["manifest_digest"], third["manifest_digest"])

    def test_audit_never_writes_into_the_data_root(self):
        """审计必须只读：跑完后源数据目录逐字节不变。

        做法：先对整个 data/ 做 sha256 清单，审计并生成聚合统计，再算一次。
        期望：两次清单完全相同。
        """
        project = self.project()
        # 轻量：只算哈希，不读整图。
        before = helpers.sha_tree(project.data_root)
        audit = audit_dataset(project.config())
        # dataset_stats 是纯函数，也不应该产生副作用。
        stats = dataset_stats(audit)
        self.assertEqual(stats["status"], "ok")
        # 再算一次：任何字节变化（包括写入缓存文件）都会被发现。
        after = helpers.sha_tree(project.data_root)
        self.assertEqual(before, after, "the source dataset must stay byte-identical")

    def test_empty_label_is_legal_and_counted(self):
        """A05：空标签（背景帧）合法，只计数、不判失败。

        做法：用 missing_label 注入“有图无标签”。
        期望：status 仍是 ok；issues 里有 missing_label_file；
        空标签图片数 >=1；标签文件数比图片数少 1。
        """
        # 注入“有图片、没有标签文件”的情况。
        project = self.project(anomalies=("missing_label",))
        audit = audit_dataset(project.config())
        self.assertEqual(audit["status"], "ok")
        # 只是 warning 级别的问题，不应让审计失败。
        kinds = {issue["kind"] for issue in audit["issues"]}
        # 问题清单里仍要留痕：事后能知道哪几张图缺标签。
        self.assertIn("missing_label_file", kinds)
        self.assertGreaterEqual(audit["splits"]["train"]["empty_label_images"], 1)
        # 标签文件数 = 图片数 - 1。
        self.assertEqual(audit["splits"]["train"]["num_label_files"],
                         audit["splits"]["train"]["num_images"] - 1)

    def test_area_histogram_matches_instance_count(self):
        """面积直方图自洽：每个框恰好落进一个 bin，统计总量等于真值框数。

        期望（每个 split）：edges 比 bins 多 1；counts 之和等于 num_instances；
        首个+末个 bin 的数量不超过总数；面积分位数单调（min<=p50<=max）。
        """
        project = self.project()
        audit = audit_dataset(project.config())
        # 两个 split 用同一套断言。
        for split in ("train", "val"):
            # 取该 split 的统计块。
            block = audit["splits"][split]
            histogram = block["area_histogram"]
            # n 个 bin 需要 n+1 个边界。
            self.assertEqual(len(histogram["edges"]), histogram["bin_count"] + 1)
            self.assertEqual(len(histogram["counts"]), histogram["bin_count"])
            # 所有框必然落在某个 bin 里，因此总和等于实例数。
            self.assertEqual(sum(histogram["counts"]), block["num_instances"])
            # 首尾两个极端 bin 最多等于总数（不会重复计数）。
            self.assertLessEqual(histogram["counts"][0] + histogram["counts"][-1],
                                 block["num_instances"])
            # 面积分位数必须单调。
            quantiles = block["area_quantiles"]
            self.assertGreaterEqual(quantiles["max"], quantiles["p50"])
            self.assertGreaterEqual(quantiles["p50"], quantiles["min"])

    def test_per_image_objects_length_matches_images(self):
        """逐图目标数数组与图片清单同长，且总和等于真值框数。

        期望（每个 split）：per_image_objects / per_image_ids 长度等于
        num_images；per_image_objects 之和等于 num_instances。
        """
        # 3+2 张图：数量不同，顺带验证“长度跟图片数走”。
        project = self.project(n_train=3, n_val=2)
        audit = audit_dataset(project.config())
        # 两个 split 都检查。
        for split in ("train", "val"):
            block = audit["splits"][split]
            # 两个数组必须与图片清单一一对应。
            self.assertEqual(len(block["per_image_objects"]), block["num_images"])
            self.assertEqual(len(block["per_image_ids"]), block["num_images"])
            # 逐图计数之和等于实例总数。
            self.assertEqual(sum(block["per_image_objects"]), block["num_instances"])


class AuditFailureTests(helpers.TempDirTestCase):
    """审计的失败路径：每类数据缺陷都要被明确判失败并留下可定位的记录。"""
    def test_corrupt_image_fails_the_audit(self):
        """A04：解不开的图片让审计失败，并指出具体位置。

        做法：val 里放一个内容不是 JPEG 的 val_broken.jpg。
        期望：status=="failed"；issues 里有 corrupt_image；failures 里能定位到
        "val_broken"。
        """
        # 注入坏图。
        project = self.project(anomalies=("corrupt_image",))
        audit = audit_dataset(project.config())
        self.assertEqual(audit["status"], "failed")
        # 问题类别要能区分“图片坏了”，而不是笼统的失败。
        kinds = {issue["kind"] for issue in audit["issues"]}
        self.assertIn("corrupt_image", kinds)
        # 失败信息里要能定位到具体文件。
        self.assertTrue(any("val_broken" in failure for failure in audit["failures"]))

    def test_negative_box_is_rejected(self):
        """A04：负的框宽高是错误，不能被悄悄截断。

        期望：status=="failed"，issues 里有 invalid_label。
        """
        # 注入宽度为 -0.2 的框。
        project = self.project(anomalies=("bad_box",))
        audit = audit_dataset(project.config())
        self.assertEqual(audit["status"], "failed")
        # 标签语义错误单独归类，便于统计与修复流程。
        kinds = {issue["kind"] for issue in audit["issues"]}
        self.assertIn("invalid_label", kinds)

    def test_out_of_range_class_is_rejected(self):
        """A04：类别 id 超出 0-9 让审计失败，并报出具体 id。

        期望：status=="failed"；invalid_label 的 detail 里出现 "class id 14"。
        """
        # 注入类别 id 14。
        project = self.project(anomalies=("out_of_range_cls",))
        audit = audit_dataset(project.config())
        self.assertEqual(audit["status"], "failed")
        # 只拼 invalid_label 的详细说明，检查里面写没写具体 id。
        details = " ".join(issue["detail"] for issue in audit["issues"]
                           if issue["kind"] == "invalid_label")
        self.assertIn("class id 14", details)

    def test_orphan_label_is_rejected(self):
        """A04：有标签、没有图片是错误，而不是“隐形的空图”。

        期望：status=="failed"，issues 里有 orphan_label。
        """
        # 注入“有标签无图片”。
        project = self.project(anomalies=("orphan_label",))
        audit = audit_dataset(project.config())
        self.assertEqual(audit["status"], "failed")
        self.assertIn("orphan_label", {issue["kind"] for issue in audit["issues"]})

    def test_image_count_mismatch_is_rejected(self):
        """图片数量与配置期望不符时审计失败。

        做法：把 data.expected_train_images 改成 999，制造数量不符。
        期望：status=="failed"，issues 里有 image_count_mismatch。

        为什么需要：数量不符说明数据集被换过或漏拷，统计口径已不可信。
        """
        project = self.project()
        # 覆盖期望值：实际 4 张，期望 999 张。
        config = project.config({"data.expected_train_images": 999})
        audit = audit_dataset(config)
        # 数量不符直接把 status 变成 failed。
        self.assertEqual(audit["status"], "failed")
        self.assertIn("image_count_mismatch", {issue["kind"] for issue in audit["issues"]})

    def test_cross_split_duplicate_fails_and_same_split_duplicate_warns(self):
        """跨划分重复是 error，划分内重复只是 warning。

        做法：① duplicate_across_splits=True，让 train 与 val 出现字节相同的图；
        ② 另建项目，把 train 里两张图改成相同内容（图片数量不变）。
        期望：① status=="failed" 且出现 cross_split_duplicate_image；
        ② status 仍是 "ok"，但 issues 里出现 duplicate_image（warning 级）。
        """
        # 场景 ①：跨 split 复制（数据泄漏）。
        project = self.project(duplicate_across_splits=True)
        audit = audit_dataset(project.config())
        # 泄漏必须判失败：否则指标会虚高。
        self.assertEqual(audit["status"], "failed")
        kinds = {issue["kind"] for issue in audit["issues"]}
        self.assertIn("cross_split_duplicate_image", kinds)

        # 场景 ②：同一 split 内重复，图片数量不变。
        same = self.project(name="same_split", n_train=4, n_val=2)
        images = sorted(same.dataset["images"]["train"].glob("*.jpg"))
        # 局部导入：只有这里需要复制文件。
        import shutil

        # Same count, identical content: a duplicate inside one split.
        # 排序后取前两张，把第二张覆盖成第一张的内容。
        shutil.copy2(images[0], images[1])
        audit2 = audit_dataset(same.config())
        # 同划分内的重复只是 warning，不改变 status。
        self.assertEqual(audit2["status"], "ok")
        # 但要留下记录，提示可能存在冗余样本。
        self.assertIn("duplicate_image", {issue["kind"] for issue in audit2["issues"]})

    def test_duplicate_annotation_lines_are_reported(self):
        """同一张图里出现完全相同的标注行，要被记录下来。

        做法：把 train 第一张图的标签写成两条一模一样的 (0, .5, .5, .2, .2)。
        期望：issues 里有 duplicate_annotation。
        """
        project = self.project()
        # 取第一张 train 图的 stem，覆盖它的标签文件。
        stembase = project.dataset["stems"]["train"][0]
        # 两行完全相同。
        helpers.write_label(
            project.dataset["labels"]["train"] / f"{stembase}.txt",
            [(0, 0.5, 0.5, 0.2, 0.2), (0, 0.5, 0.5, 0.2, 0.2)],
        )
        audit = audit_dataset(project.config())
        # 重复标注不判失败，但必须被报告。
        self.assertIn("duplicate_annotation", {issue["kind"] for issue in audit["issues"]})


class CoordinateConversionTests(helpers.TempDirTestCase):
    """标签归一化坐标 ↔ 像素 xyxy 的换算（含验收清单里的参考样例）。"""
    def test_reference_case_from_acceptance_list(self):
        """A06：验收清单参考样例——100x80 图 + 标签 "0 .5 .5 .2 .25"。

        期望：label_row_to_xyxy 与 normalized_box_to_pixels 都得到
        (40, 30, 60, 50)。
        """
        # A06: 100x80 image, label `0 .5 .5 .2 .25` -> xyxy [40, 30, 60, 50]
        # 中心 (50,40)、宽 20 高 20 → x 40..60、y 30..50。
        box = label_row_to_xyxy(0.5, 0.5, 0.2, 0.25, 100, 80)
        self.assertEqual(box, (40.0, 30.0, 60.0, 50.0))
        # 另一条路径：先给归一化 xyxy 再换算像素，结果必须一致。
        self.assertEqual(normalized_box_to_pixels((0.4, 0.375, 0.6, 0.625), 100, 80),
                         (40.0, 30.0, 60.0, 50.0))

    def test_zero_size_label_is_rejected(self):
        """零面积的标签框是错误：审计失败并说明尺寸非正。

        做法：把 val 第一张图的标签改成 (0, .5, .5, 0.0, .2)。
        期望：status=="failed"；invalid_label 的 detail 含 "non-positive"。
        """
        project = self.project()
        # 取第一张 val 图。
        stem = project.dataset["stems"]["val"][0]
        # 宽度为 0：零面积框。
        helpers.write_label(project.dataset["labels"]["val"] / f"{stem}.txt",
                            [(0, 0.5, 0.5, 0.0, 0.2)])
        audit = audit_dataset(project.config())
        # 失败，且原因里明确指出“尺寸非正”。
        self.assertEqual(audit["status"], "failed")
        details = " ".join(i["detail"] for i in audit["issues"] if i["kind"] == "invalid_label")
        self.assertIn("non-positive", details)


class DatasetViewTests(helpers.TempDirTestCase):
    """数据视图：把审计通过的图片复制进 workspace，源数据保持只读。

    视图存在的理由：训练库会在标签目录旁写缓存文件，若用软链，这些写入会
    落到原始数据集上；独立副本换来“源数据始终可复核”。
    """
    def test_view_is_a_copy_and_source_is_untouched(self):
        """建视图 = 复制，且源数据集逐字节不变。

        输入：train=5、val=3 的干净数据集。
        期望：视图目录与 data.root 不同；images/train 有 5 张、images/val 有
        3 张；data.yaml 里 train/val 是相对路径、nc=10、path 是视图绝对路径、
        names[0]=="pedestrian"；manifest.scope=="formal"、bytes_copied>0；
        跑完后源目录哈希不变。
        """
        project = self.project(n_train=5, n_val=3)
        config = project.config()
        # 视图信息会写进这个 run 的 manifest。
        run = open_run(config, "view_run")
        # 先审计，再把结果落盘：建视图要求审计已通过。
        audit = audit_dataset(config)
        save_audit(audit, run)
        # 记录源数据哈希，最后用来断言“一个字节都没动”。
        before = helpers.sha_tree(project.data_root)

        # 真正执行复制，返回视图里的 data.yaml 路径。
        data_yaml = prepare_dataset_view(audit, run, config)
        self.assertTrue(data_yaml.exists())
        # 视图根 = data.yaml 所在目录。
        view_root = data_yaml.parent
        # 视图必须与源数据目录不同，否则等于就地改源。
        self.assertNotEqual(view_root.resolve(), project.data_root.resolve())
        self.assertTrue((view_root / "images" / "train").is_dir())
        # 两个 split 的图片都复制齐全。
        self.assertEqual(len(list((view_root / "images" / "train").glob("*.jpg"))), 5)
        self.assertEqual(len(list((view_root / "images" / "val").glob("*.jpg"))), 3)

        # 局部导入 PyYAML：本文件只在需要解析 data.yaml 时才用它。
        import yaml as pyyaml

        payload = pyyaml.safe_load(data_yaml.read_text())
        # 视图里的划分是相对视图根的路径。
        self.assertEqual(payload["train"], "images/train")
        self.assertEqual(payload["val"], "images/val")
        # 类别数固定 10。
        self.assertEqual(payload["nc"], 10)
        # path 指向视图绝对路径：训练库靠它定位数据。
        self.assertEqual(Path(payload["path"]), view_root.resolve())
        # 类别顺序固定，第 0 类是 pedestrian。
        self.assertEqual(payload["names"][0], "pedestrian")

        # 视图自带清单，记录 scope、复制字节数与每个条目。
        manifest = load_view_manifest(data_yaml)
        self.assertEqual(manifest["scope"], "formal")
        # 确实复制了内容，而不是建了个空目录。
        self.assertGreater(manifest["bytes_copied"], 0)
        self.assertEqual(len(view_split_entries(data_yaml, "train")), 5)

        # 关键断言：准备视图没有改动源数据集。
        self.assertEqual(helpers.sha_tree(project.data_root), before,
                         "preparing a view must not modify the source dataset")

    def test_identical_view_is_reused_not_recopied(self):
        """同样的输入第二次建视图时命中缓存，不重新复制。

        期望：两次返回同一个 data.yaml 路径；manifest 的 created_at 不变；
        run.manifest["dataset_view"]["reused"] 为 True。
        """
        project = self.project(n_train=4, n_val=2)
        config = project.config()
        run = open_run(config, "reuse_run")
        audit = audit_dataset(config)
        save_audit(audit, run)
        # 第一次：真正复制。
        first = prepare_dataset_view(audit, run, config)
        # 记下创建时间，用于判断第二次是否重建。
        manifest_first = load_view_manifest(first)
        # 第二次：输入完全相同 → 应命中已有视图。
        second = prepare_dataset_view(audit, run, config)
        # 返回同一个路径，说明没有新建目录。
        self.assertEqual(first, second)
        # 创建时间不变：文件没有被重写。
        self.assertEqual(load_view_manifest(second)["created_at"], manifest_first["created_at"])
        # manifest 里显式记录“这次是复用”。
        self.assertTrue(run.manifest["dataset_view"]["reused"])

    def test_smoke_view_selects_the_configured_subset(self):
        """smoke 视图只取配置指定数量的子集（20 张 train、10 张 val）。

        输入：train=24、val=12，scope="smoke"。
        期望：视图目录名含 "_smoke"；train 条目 20 条、val 条目 10 条；
        manifest.scope=="smoke"。
        """
        # 数据量比 smoke 配额多，才能看出“只取子集”。
        project = self.project(n_train=24, n_val=12, scope="smoke")
        config = project.config()
        run = open_run(config, "smoke_view")
        # 审计仍针对全量数据集。
        audit = audit_dataset(config)
        self.assertEqual(audit["status"], "ok")
        save_audit(audit, run)
        data_yaml = prepare_dataset_view(audit, run, config)
        manifest = load_view_manifest(data_yaml)
        self.assertEqual(manifest["scope"], "smoke")
        # 子集规模来自 data.smoke_train_images / smoke_val_images。
        self.assertEqual(len(view_split_entries(data_yaml, "train")), 20)
        self.assertEqual(len(view_split_entries(data_yaml, "val")), 10)
        # 目录名带 scope，避免 smoke 与 formal 共用同一目录。
        self.assertIn("_smoke", data_yaml.parent.name)

    def test_failed_audit_blocks_view_creation(self):
        """审计没通过时拒绝建视图。

        做法：注入坏图让审计失败，然后直接调用 prepare_dataset_view。
        期望：抛 DataError；workspace/data_views 目录根本没被创建。
        """
        # 坏图会让 audit status 变成 failed。
        project = self.project(anomalies=("corrupt_image",))
        config = project.config()
        run = open_run(config, "bad_run")
        audit = audit_dataset(config)
        # 在坏数据上建视图没有意义：必须先修数据。
        with self.assertRaises(DataError):
            prepare_dataset_view(audit, run, config)
        # 连目录都不该出现：避免留下半成品视图。
        self.assertFalse((project.workspace_dir / "data_views").exists())

    def test_split_paths_follow_data_yaml(self):
        """split_dir_paths 按 data.yaml 的约定定位 images/labels 目录。

        期望：images_dir 名为 "images"、labels_dir 名为 "labels"，且 images
        目录真的存在。
        """
        project = self.project()
        # 传入数据集根与 split 名，拿到该 split 的目录对。
        paths = split_dir_paths(project.data_root, "val")
        self.assertEqual(paths.images_dir.name, "images")
        self.assertEqual(paths.labels_dir.name, "labels")
        # 目录必须真的存在（否则审计会把它当成空 split）。
        self.assertTrue(paths.images_dir.is_dir())


class DegenerateBoxRepairTests(helpers.TempDirTestCase):
    """`data.label_repair` 是唯一被允许的修复，且每一步都要留痕。

    退化框（宽或高为 0）会让 AP 计算失去意义；这里确认三点：
    * strict 策略下直接判失败、不修复；
    * drop_degenerate_boxes 只在视图副本里删掉那一行，并逐行记录；
    * 修复不能顺手掩盖别的错误（例如类别越界）。
    """

    def _project_with_zero_height_box(self):
        """造一个“train 第一张图含零高度框”的项目。

        标签共 3 行：正常框、h=0 的退化框（第 2 行）、正常框。
        返回：TempProject。
        """
        project = self.project(n_train=4, n_val=2)
        # 取第一张 train 图的 stem。
        stem = project.dataset["stems"]["train"][0]
        # 第 2 行是零高度框：宽 0.002857、高 0.0。
        helpers.write_label(project.dataset["labels"]["train"] / f"{stem}.txt", [
            (0, 0.5, 0.5, 0.2, 0.2),
            (3, 0.4378, 0.1504, 0.002857, 0.0),
            (1, 0.2, 0.3, 0.05, 0.06),
        ])
        # 返回项目句柄；具体策略由各测试通过覆盖决定。
        return project

    def test_strict_policy_rejects_zero_area_boxes(self):
        """strict 策略：零面积框直接判失败，且不做任何修复。

        期望：status=="failed"；label_repair.policy=="strict"；repairs 为空；
        issues 里有 invalid_label。
        """
        project = self._project_with_zero_height_box()
        # 默认策略就是 strict。
        audit = audit_dataset(project.config())
        # 失败而不是“修一下继续”。
        self.assertEqual(audit["status"], "failed")
        self.assertEqual(audit["label_repair"]["policy"], "strict")
        # 没有修复记录：strict 不会删任何行。
        self.assertEqual(audit["repairs"], [])
        self.assertIn("invalid_label", {i["kind"] for i in audit["issues"]})

    def test_drop_policy_records_every_dropped_line(self):
        """drop 策略：删掉退化框，并逐行记录修复明细。

        期望：status=="ok"；dropped_boxes==1、repaired_label_files==1；
        repairs[0] 的 line_no==2、reason 含 "non-positive box size"；
        issues 里有 dropped_degenerate_box；被删的行不再计入实例数。
        """
        project = self._project_with_zero_height_box()
        # 覆盖成 drop 策略。
        config = project.config({"data.label_repair": "drop_degenerate_boxes"})
        audit = audit_dataset(config)
        # 去掉退化框后剩下的数据是干净的。
        self.assertEqual(audit["status"], "ok", audit["failures"])
        # 修复统计：删了 1 个框、涉及 1 个标签文件。
        self.assertEqual(audit["label_repair"]["dropped_boxes"], 1)
        self.assertEqual(audit["label_repair"]["repaired_label_files"], 1)
        repair = audit["repairs"][0]
        # 行号从 1 开始，第 2 行就是那条退化框。
        self.assertEqual(repair["line_no"], 2)
        # 原因写清楚是“尺寸非正”，便于事后审计。
        self.assertIn("non-positive box size", repair["reason"])
        kinds = {i["kind"] for i in audit["issues"]}
        # 问题清单里也要有这条记录（warning 级）。
        self.assertIn("dropped_degenerate_box", kinds)
        # the dropped line no longer counts as an instance
        split = audit["splits"]["train"]
        # 被删的行不再计数：3 张未改图各 2 框，改过的图剩 2 框。
        self.assertEqual(split["num_instances"], 2 * (4 - 1) + 2)

    def test_drop_policy_does_not_hide_other_label_errors(self):
        """drop 策略不会顺手掩盖别的错误：类别越界仍然判失败。

        做法：val 第一张图写一条零宽度框 + 一条类别 14 的框。
        期望：status=="failed"，failures 拼接文本里出现 "class id 14"。
        """
        project = self._project_with_zero_height_box()
        # 取 val 第一张图。
        stem = project.dataset["stems"]["val"][0]
        # 第 1 行可被修复，第 2 行是不可修复的类别越界。
        helpers.write_label(project.dataset["labels"]["val"] / f"{stem}.txt", [
            (3, 0.5, 0.5, 0.0, 0.2),
            (14, 0.5, 0.5, 0.2, 0.2),      # class out of range: never repaired
        ])
        config = project.config({"data.label_repair": "drop_degenerate_boxes"})
        audit = audit_dataset(config)
        # 类别越界不属于“退化框”，不能被删掉，因此仍然失败。
        self.assertEqual(audit["status"], "failed")
        # 失败原因里要能读到具体越界 id。
        self.assertIn("class id 14", " ".join(audit["failures"]))

    def test_view_copy_contains_the_repair_and_source_is_untouched(self):
        """修复只写进视图副本：视图标签少一行，源标签保持 3 行。

        期望：run/audit/label_repairs.csv 存在；视图清单里恰好 1 个条目带
        dropped_label_lines；该条目的视图标签 2 行、源标签 3 行；源数据哈希不变。
        """
        # 局部导入 PyYAML：只有后面读 data.yaml 时才需要。
        import yaml as pyyaml

        # 用含退化框的项目。
        project = self._project_with_zero_height_box()
        # 打开修复策略。
        config = project.config({"data.label_repair": "drop_degenerate_boxes"})
        # 视图与修复记录都写进这个 run。
        run = open_run(config, "repair_view")
        # 记录源数据哈希，最后再比一次。
        before = helpers.sha_tree(project.data_root)
        audit = audit_dataset(config)
        save_audit(audit, run)
        data_yaml = prepare_dataset_view(audit, run, config)
        # 修复明细必须落盘成 audit/label_repairs.csv，供人工复核。
        self.assertTrue((run.audit_dir / "label_repairs.csv").exists())
        manifest = load_view_manifest(data_yaml)
        # 视图清单里每个条目都记录是否删过标签行。
        repaired = [entry for split in manifest["splits"].values()
                    for entry in split["entries"] if entry.get("dropped_label_lines")]
        # 应当恰好 1 个条目带 dropped_label_lines。
        self.assertEqual(len(repaired), 1)
        # 该条目在视图里的标签路径。
        view_label = data_yaml.parent / repaired[0]["label_rel"]
        # 视图副本只剩 2 行（退化框已删）。
        self.assertEqual(len(view_label.read_text().splitlines()), 2)
        source_rel = repaired[0]["image_id"]
        # 去源数据里找同名标签文件作对照。
        original_label = next(project.dataset["labels"]["train"].glob(f"{source_rel}.txt"))
        # 源标签仍是 3 行：修复绝不回写源数据。
        self.assertEqual(len(original_label.read_text().splitlines()), 3,
                         "the source label file must keep all three lines")
        # 源数据哈希不变，再次确认全程只读。
        self.assertEqual(helpers.sha_tree(project.data_root), before)
        payload = pyyaml.safe_load(data_yaml.read_text())
        self.assertEqual(payload["nc"], 10)


if __name__ == "__main__":
    unittest.main()
