#!/usr/bin/env python3
"""独立微调脚本（单文件演示版）。

用途：
    用官方 COCO 预训练的 YOLO11s 在 VisDrone2019-DET 上做微调（fine-tune）。
    只依赖 ``ultralytics``，不导入本项目的 ``uavdet`` 包，便于单独阅读或交给别人运行。

与项目正式训练的区别（重要）：
    本脚本**只做训练本身**，不包含项目里的数据审计、数据视图复制、run 目录/阶段状态、
    初始权重白名单、失败留痕等约束。正式实验仍然请用：

        python -m uavdet --config configs/project.yaml train --run-id formal_001

常用命令：
    # 看参数，不训练
    python finetune.py --dry-run

    # CPU 上小规模试跑（先用很小的 epochs 确认能跑通）
    python finetune.py --epochs 2 --batch 2 --workers 0 --device cpu --name finetune_try

    # 正式微调（Linux + CUDA）
    python finetune.py --epochs 300 --batch 16 --device 0 --name formal_001

参数默认值与 ``configs/project.yaml`` 的 ``train`` 段一致（除了输出目录名）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# 默认值集中放在这里，便于和 configs/project.yaml 对照
DEFAULTS = {
    "data": "dataset_visdrone/data.yaml",  # 数据集清单（YOLO 格式）
    "weights": "weights/yolo11s.pt",       # COCO 预训练起点（官方权重）
    "epochs": 300,                          # 正式协议 300 轮
    "imgsz": 640,                           # 输入边长（letterbox 后）
    "batch": 16,                            # 每批图片数
    "workers": 4,                           # DataLoader 进程数
    "device": "cpu",                        # "cpu" / "0" / "0,1" / "mps"
    "project": "outputs",                   # 训练输出根目录
    "name": "finetune_demo",                # 本次训练的子目录名
}


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数。

    所有训练超参数都显式暴露，默认值见 :data:`DEFAULTS` 与 ``configs/project.yaml``。
    """
    p = argparse.ArgumentParser(
        prog="finetune.py",
        description="用 COCO 预训练 YOLO11s 在 VisDrone 上微调（单文件版）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ---- 数据与起点 ----
    p.add_argument("--data", default=DEFAULTS["data"], help="data.yaml 路径")
    p.add_argument("--weights", default=DEFAULTS["weights"], help="预训练权重 .pt 路径")
    p.add_argument("--resume", default=None, help="续训：本 run 的 last.pt 路径")

    # ---- 训练规模 ----
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    p.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    p.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    p.add_argument("--device", default=DEFAULTS["device"], help="cpu / 0 / 0,1 / mps")

    # ---- 优化器与学习率（与项目协议一致）----
    p.add_argument("--optimizer", default="SGD")
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.937)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    p.add_argument("--cos-lr", action="store_true", help="启用余弦学习率（默认关闭）")

    # ---- 复现与精度 ----
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-deterministic", action="store_false", dest="deterministic",
                   help="关闭确定性算法（默认开启）")
    p.add_argument("--no-amp", action="store_true", help="关闭 AMP 混合精度")

    # ---- 数据增强（与项目协议一致）----
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--close-mosaic", type=int, default=10,
                   help="最后 N 轮关闭 mosaic")
    p.add_argument("--hsv-h", type=float, default=0.015)
    p.add_argument("--hsv-s", type=float, default=0.7)
    p.add_argument("--hsv-v", type=float, default=0.4)
    p.add_argument("--translate", type=float, default=0.1)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--fliplr", type=float, default=0.5)
    p.add_argument("--flipud", type=float, default=0.0)
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--copy-paste", type=float, default=0.0)
    p.add_argument("--multi-scale", action="store_true", help="启用多尺度训练（默认关闭）")

    # ---- 验证与输出 ----
    p.add_argument("--patience", type=int, default=0, help="早停耐心；0 = 关闭")
    p.add_argument("--iou", type=float, default=0.70, help="验证/推理 NMS IoU")
    p.add_argument("--max-det", type=int, default=3000, help="每图最多检测框数")
    p.add_argument("--project", default=DEFAULTS["project"])
    p.add_argument("--name", default=DEFAULTS["name"])
    p.add_argument("--dry-run", action="store_true", help="只打印将使用的参数，不训练")
    return p


def check_inputs(data: Path, weights: Path, resume: str | None) -> None:
    """检查数据清单与权重是否存在；缺失时给出明确提示并退出。

    参数:
        data: data.yaml 的绝对路径。
        weights: 预训练权重路径。
        resume: 续训检查点（可为 None）。
    """
    if not data.is_file():
        sys.exit(f"[错误] 找不到数据清单：{data}\n"
                 f"       请确认 dataset_visdrone/ 已按 README 放好，或传 --data 指定。")
    if resume:
        if not Path(resume).is_file():
            sys.exit(f"[错误] 找不到续训检查点：{resume}")
        return
    if not weights.is_file():
        sys.exit(f"[错误] 找不到预训练权重：{weights}\n"
                 f"       下载方式：python -m uavdet --config configs/project.yaml fetch-weights\n"
                 f"       或手动放到 weights/yolo11s.pt。")


def train_arguments(args: argparse.Namespace, data: Path) -> dict:
    """把命令行参数组装成 ``model.train(**kwargs)`` 的字典。

    这里逐项显式传入，避免依赖 Ultralytics 的默认值——默认值随版本可能变化。
    """
    return {
        # 数据与输出位置
        "data": str(data),
        "project": str(Path(args.project).expanduser().resolve()),
        "name": args.name,
        "exist_ok": True,          # 同名目录已存在时复用，不另起 name2/
        # 训练规模
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        # 优化器
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "cos_lr": args.cos_lr,
        # 复现与精度
        "seed": args.seed,
        "deterministic": args.deterministic,
        "amp": not args.no_amp,
        # 数据增强
        "mosaic": args.mosaic,
        "close_mosaic": args.close_mosaic,
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "translate": args.translate,
        "scale": args.scale,
        "fliplr": args.fliplr,
        "flipud": args.flipud,
        "mixup": args.mixup,
        "copy_paste": args.copy_paste,
        "multi_scale": float(args.multi_scale),
        # 每轮验证与早停
        "val": True,
        "iou": args.iou,
        "max_det": args.max_det,
        "patience": args.patience,
        "plots": True,
        "verbose": True,
    }


def main(argv: list[str] | None = None) -> int:
    """脚本入口：解析参数 → 检查输入 → 加载权重 → 微调 → 打印产物位置。

    参数:
        argv: 命令行参数；None 表示使用 ``sys.argv``。

    返回:
        0 成功；非 0 表示输入或训练失败（由 ``sys.exit`` 抛出）。
    """
    args = build_parser().parse_args(argv)
    data = Path(args.data).expanduser().resolve()
    weights = Path(args.weights).expanduser().resolve()
    check_inputs(data, weights, args.resume)

    # 延迟导入：--help / --dry-run 在没有 ultralytics 的机器上也能用
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        sys.exit(f"[错误] 未安装 ultralytics：{exc}\n"
                 f"       pip install -r requirements-core.txt")

    kwargs = train_arguments(args, data)
    if args.dry_run:
        # 只打印计划，不创建模型、不训练
        print(json.dumps({"weights": str(weights), "resume": args.resume,
                          "train": kwargs}, ensure_ascii=False, indent=2))
        return 0

    started = time.time()
    print(f"[finetune] 数据: {data}")
    print(f"[finetune] 起点: {args.resume or weights}")
    print(f"[finetune] 输出: {kwargs['project']}/{kwargs['name']}")
    print(f"[finetune] {args.epochs} epochs · imgsz={args.imgsz} · batch={args.batch} "
          f"· device={args.device}")

    # 续训：Ultralytics 的语义是从检查点继续到它记录的 epoch 目标
    model = YOLO(str(args.resume) if args.resume else str(weights))
    if args.resume:
        kwargs["resume"] = True

    try:
        results = model.train(**kwargs)
    except KeyboardInterrupt:
        print("\n[finetune] 已中断：last.pt 会保留，可用 --resume 继续", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - 把原始错误打印出来再退出
        print(f"[finetune] 训练失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    # Ultralytics 把结果写在 trainer.save_dir；不同版本字段名略有差异，做兜底
    trainer = getattr(model, "trainer", None)
    save_dir = Path(getattr(trainer, "save_dir", None)
                    or getattr(results, "save_dir", kwargs["project"]))
    best = Path(save_dir) / "weights" / "best.pt"
    last = Path(save_dir) / "weights" / "last.pt"
    elapsed = time.time() - started
    print(f"[finetune] 完成，用时 {elapsed / 3600:.2f} h")
    print(f"[finetune] best: {best if best.exists() else '（未找到 best.pt）'}")
    print(f"[finetune] last: {last if last.exists() else '（未找到 last.pt）'}")
    print(f"[finetune] 逐轮指标: {Path(save_dir) / 'results.csv'}")
    return 0


if __name__ == "__main__":
    # 把 main() 的返回值作为进程退出码，便于脚本/CI 判断
    sys.exit(main())
