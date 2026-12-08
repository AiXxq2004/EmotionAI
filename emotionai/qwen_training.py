"""复用同一套 QLoRA 训练流程，按模式选择数据、缺省值和保存位置。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import models, project, qwen_data, training
import torch
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    set_seed,
)

# 当前这版把实现拆成模块。旧检查点的数据和其他参数仍须逐项一致。
COMPATIBLE_FINGERPRINTS = {
    "3ca2268d7121d7cda6a64cf1e5f3f4d2f8ca16d052b66f007ffc6f83ff3cddc6",
    "453988308b6495cd9f5de100e3d3799f68e4912f5472cfb7fbf3d7757cd37026",
    "ce745cd2e5dba8d63ad978417d0f96ccf6e2641326a8a57f90e920b857f7a36b",
}
CHECKPOINT_FILES = (
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "adapter_model.safetensors",
    "adapter_config.json",
)


class PeriodicSave(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 100 == 0:
            control.should_save = True
        return control


def resume_path(parent, option):
    if not option:
        return None
    if option == "latest":
        runs = sorted(parent.glob("*/mix_config.json"), reverse=True)
        if not runs or (runs[0].parent / "adapter/adapter_model.safetensors").exists():
            raise SystemExit("未找到可续训的未完成任务，请直接运行新任务。")
        candidates = sorted(
            runs[0].parent.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]),
            reverse=True,
        )
    else:
        candidates = [Path(option).resolve()]
    for path in candidates:
        if (path.parent / "mix_config.json").is_file() and all(
            (path / f).is_file() for f in CHECKPOINT_FILES
        ):
            return path
    raise SystemExit("没有完整检查点，无法恢复。请检查 --resume 的路径。")


def same_training(previous, current):
    saved_signature = previous.get("script_sha256")
    current_signature = current["script_sha256"]
    if saved_signature not in COMPATIBLE_FINGERPRINTS | {current_signature}:
        return False
    return {**previous, "script_sha256": current_signature} == current


def parse_args(task):
    parser = argparse.ArgumentParser(
        description={
            "mixed": "幽默问答和笑话联合训练。--check 只检查数据。",
            "context": "普通对话适配器训练。--check 只检查数据。",
        }[task]
    )
    training.add_training_options(
        parser,
        epochs=3 if task == "context" else 1,
        accum=2 if task == "context" else 8,
        max_length=256,
        lr=5e-5 if task == "context" else 1e-4,
        check=True,
    )
    parser.add_argument("--resume", nargs="?", const="latest", help="恢复最近任务或指定检查点")
    args = parser.parse_args()
    if min(args.accum, args.epochs, args.lr) <= 0 or not 48 <= args.max_length <= 2048:
        parser.error("累积步数、轮数和学习率须为正，长度范围 48～2048")
    if args.resume and (args.output or args.smoke or args.check):
        parser.error("--resume 不能和 --output、--smoke、--check 同用")
    return args


def prepare_data(task, args, tokenizer):
    config = {"length": args.max_length, "accum": args.accum, "epochs": args.epochs, "lr": args.lr}
    if task == "context":
        config["task"] = "context"
    if args.smoke:
        if task == "context":
            user, answer = "下午要汇报，开场怎么练？", "先写下开场的两三句话，在桌前读一遍。"
        else:
            user, answer = "闹钟为什么想辞职？", "它一开口就被按掉。"
        item = qwen_data.encode(
            [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
            tokenizer,
            args.max_length,
        )
        if item is None:
            raise SystemExit("试跑样例超长，请使用默认 --max-length")
        return [item], None, config
    train_paths = qwen_data.split_paths(args.root, task, "train")
    valid_paths = qwen_data.split_paths(args.root, task, "validation")
    train, tg, config["train"] = qwen_data.load_split(train_paths, task, tokenizer, args.max_length)
    valid, vg, config["validation"] = qwen_data.load_split(
        valid_paths, task, tokenizer, args.max_length
    )
    if tg & vg:
        raise ValueError("训练集与验证集存在相同组")
    files = [path for pair in zip(train_paths, valid_paths) for _, path in pair]
    config["data_sha256"] = hashlib.sha256(
        b"".join(path.read_bytes() for path in files)
    ).hexdigest()
    sources = (__file__, qwen_data.__file__, models.__file__, project.__file__, training.__file__)
    config["script_sha256"] = hashlib.sha256(
        b"".join(Path(f).read_bytes() for f in sources)
    ).hexdigest()
    print(
        f"训练 {len(train)} 条，验证 {len(valid)} 条，每轮约 {math.ceil(len(train) / args.accum)} 次更新。"
    )
    if task == "context":
        print("对话适配器的小样本实验，独立评估集不参与训练。")
    return train, valid, config


def load_training_model(base):
    if not torch.cuda.is_available():
        raise SystemExit("Qwen 4-bit 训练需要 NVIDIA CUDA。请检查解释器或改用云 GPU。")
    try:
        import bitsandbytes
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise SystemExit("请检查 qwen_deps 内的 peft 和 bitsandbytes 依赖。") from exc
    free = torch.cuda.mem_get_info()[0] / 1024**3
    print(f"可用独立显存 {free:.2f} GiB，bitsandbytes {bitsandbytes.__version__}")
    dtype = models.gpu_compute_dtype()
    model = models.load_qwen(base, cuda=True, attn_implementation="sdpa")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # 输入嵌入与输出头共享大词表，冻结后恢复半精度以节省显存。
    model.get_input_embeddings().to(dtype=dtype)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "v_proj"],
        ),
    )
    model.print_trainable_parameters()
    return model, dtype


def main(task):
    args = parse_args(task)
    base = args.root / project.QWEN_BASE
    parent = args.root / ("runs/qwen_context" if task == "context" else "runs/qwen")
    checkpoint = resume_path(parent, args.resume)
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="right")
    train, valid, config = prepare_data(task, args, tokenizer)
    if args.check:
        print("检查完成，未开始训练。")
        return

    if checkpoint:
        run = checkpoint.parent
        previous = json.loads((run / "mix_config.json").read_text(encoding="utf-8"))
        if not same_training(previous, config):
            raise SystemExit("数据、脚本或参数与存档不一致，请使用原配置。")
        print("恢复检查点", checkpoint)
    else:
        run = training.run_path(args.output, parent)

    model, dtype = load_training_model(base)
    if not checkpoint:
        run.mkdir(parents=True, exist_ok=False)
        if not args.smoke:
            (run / "mix_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("本轮保存位置", run, flush=True)
    settings = training.training_settings(
        args,
        run,
        len(train),
        warmup=0.03,
        metric="eval_loss",
        logging_steps=10,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        label_names=["labels"],
        prediction_loss_only=True,
        save_total_limit=3,
        greater_is_better=False,
        save_only_model=False,
    )
    trainer = Trainer(
        model=model,
        args=settings,
        train_dataset=train,
        eval_dataset=valid,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, label_pad_token_id=-100),
    )
    if not args.smoke:
        trainer.add_callback(PeriodicSave())
    result = training.fit(trainer, checkpoint)
    if args.smoke:
        print("Qwen 单步检查完成，未导出适配器。")
        return
    model.save_pretrained(run / "adapter", save_embedding_layers=False)
    tokenizer.save_pretrained(run / "adapter")
    trainer.save_metrics("train", result.metrics)
    best = trainer.state.best_global_step
    record = next(
        (
            r
            for r in reversed(trainer.state.log_history)
            if r.get("step") == best and "eval_loss" in r
        ),
        None,
    )
    trainer.save_metrics("validation", record if record is not None else trainer.evaluate())
    trainer.save_state()
    print("最佳 LoRA 适配器", run / "adapter")


def run(task):
    try:
        main(task)
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(
            "显存不足。关闭其他占显存程序，尝试 --max-length 96 或改用云 GPU。"
        ) from None
