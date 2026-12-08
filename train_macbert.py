"""MacBERT 中文六分类。直接运行则训练；--smoke 试跑一步；--train 正式微调。"""

import argparse
import json
from collections import Counter

from emotionai.project import MACBERT_BASE, MACBERT_DATA, read_classification_split
from emotionai.training import add_training_options, fit, run_path, training_settings

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    set_seed,
)


def read_split(path, mapping, tokenizer, limit):
    texts, labels, groups = read_classification_split(path, mapping)
    # 只保存未填充的序列，训练时按批次动态填充。
    rows = []
    for start in range(0, len(texts), 256):
        batch = tokenizer(texts[start : start + 256], truncation=True, max_length=limit)
        for j in range(len(batch["input_ids"])):
            rows.append({**{k: v[j] for k, v in batch.items()}, "labels": labels[start + j]})
    print(path.name, len(rows), dict(Counter(mapping[y] for y in labels)))
    return rows, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_training_options(p, epochs=3, accum=8, max_length=128, lr=2e-5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if min(a.batch_size, a.accum, a.epochs, a.lr) <= 0 or not 8 <= a.max_length <= 512:
        p.error("批量、累积步数、轮数和学习率须为正，长度范围 8～512")
    base = a.root / MACBERT_BASE
    data = a.root / MACBERT_DATA
    mapping = {
        int(k): v
        for k, v in json.loads((data / "labels.json").read_text(encoding="utf-8"))[
            "id2label"
        ].items()
    }
    if set(mapping) != set(range(6)) or len(set(mapping.values())) != 6:
        raise ValueError("labels.json 必须含 0 到 5 的六个不同标签")
    reverse = {v: k for k, v in mapping.items()}
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if a.smoke:
        train = [{**tok("今天心情很好！"), "labels": reverse["happy"]}]
        valid = None
    else:
        train, tg = read_split(data / "train.jsonl", mapping, tok, a.max_length)
        valid, vg = read_split(data / "test.jsonl", mapping, tok, a.max_length)
        if tg & vg:
            raise ValueError("训练集与验证集存在相同组")
    cpu = a.cpu or not torch.cuda.is_available()
    print("设备", "CPU" if cpu else torch.cuda.get_device_name(0))
    model = AutoModelForSequenceClassification.from_pretrained(
        base, local_files_only=True, num_labels=6, id2label=mapping, label2id=reverse
    )

    # 预训练基座没有六分类头，首次加载时提示初始化 classifier 属正常情况。
    def metrics(pred):
        y, guess = pred.label_ids, pred.predictions.argmax(-1)
        _, recall, f1, _ = precision_recall_fscore_support(
            y, guess, labels=list(range(6)), zero_division=0
        )
        return {
            "accuracy": accuracy_score(y, guess),
            "macro_f1": float(f1.mean()),
            **{f"recall_{mapping[i]}": float(v) for i, v in enumerate(recall)},
        }

    run = run_path(a.output, a.root / "runs/macbert")
    run.mkdir(parents=True, exist_ok=False)
    args = training_settings(
        a,
        run,
        len(train),
        batch=a.batch_size,
        warmup=0.1,
        metric="macro_f1",
        logging_steps=25,
        use_cpu=cpu,
        fp16=not cpu,
        weight_decay=0.01,
        save_total_limit=2,
        greater_is_better=True,
        save_only_model=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train,
        eval_dataset=valid,
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics,
    )
    result = fit(trainer)
    if a.smoke:
        print("MacBERT 单步检查完成，未导出模型。")
        return
    trainer.save_model(str(run / "best"))
    trainer.save_metrics("train", result.metrics)
    trainer.save_metrics("validation", trainer.evaluate())
    trainer.save_state()
    print("最佳六分类模型", run / "best")


if __name__ == "__main__":
    main()
