"""训练入口共用的参数和执行逻辑。"""

import math
from datetime import datetime
from pathlib import Path

from .project import ROOT
from transformers import TrainingArguments


def add_training_options(parser, *, epochs, accum, max_length, lr, check=False):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="用自编样例更新一步")
    if check:
        mode.add_argument("--check", action="store_true", help="只检查数据")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="新输出目录，不覆盖已有目录")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--accum", type=int, default=accum)
    parser.add_argument("--max-length", type=int, default=max_length)
    parser.add_argument("--lr", type=float, default=lr)


def run_path(output, parent):
    return output or parent / datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def training_settings(args, run, count, *, batch=1, warmup, metric, logging_steps, **model_options):
    strategy = "no" if args.smoke else "epoch"
    steps = math.ceil(count / (batch * args.accum)) * args.epochs
    return TrainingArguments(
        output_dir=str(run),
        seed=42,
        report_to="none",
        num_train_epochs=args.epochs,
        max_steps=1 if args.smoke else -1,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        gradient_accumulation_steps=1 if args.smoke else args.accum,
        learning_rate=args.lr,
        warmup_steps=0 if args.smoke else int(steps * warmup),
        eval_strategy=strategy,
        save_strategy=strategy,
        load_best_model_at_end=not args.smoke,
        metric_for_best_model=metric,
        logging_steps=1 if args.smoke else logging_steps,
        logging_nan_inf_filter=False,
        dataloader_num_workers=0,
        **model_options,
    )


def fit(trainer, checkpoint=None):
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    if not math.isfinite(result.training_loss):
        raise RuntimeError("损失异常，停止导出")
    return result
