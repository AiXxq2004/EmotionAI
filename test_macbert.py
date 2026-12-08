"""直接运行可输入中文句子，输入 /test 评估测试集。也支持 --eval 或 --text "今天很开心"。"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from emotionai.project import (
    ROOT,
    MACBERT_DATA,
    console_inputs,
    latest_classifier,
    read_classification_split,
    read_jsonl,
)
from emotionai.models import CLASSIFIER_LENGTH, ZH, load_classifier, predict_scores
import torch
from sklearn.metrics import classification_report, confusion_matrix

DATA = ROOT / MACBERT_DATA


def show(text, tokenizer, model):
    if not text.strip():
        raise ValueError("请输入非空文本")
    if len(tokenizer(text, truncation=False, verbose=False)["input_ids"]) > CLASSIFIER_LENGTH:
        print(f"提示：输入较长，模型只读取截断后的前 {CLASSIFIER_LENGTH} 个 token（含特殊符号）。")
    scores = predict_scores([text], tokenizer, model)[0]
    if not torch.isfinite(scores).all():
        raise RuntimeError("模型输出出现异常数值")
    order = scores.argsort(descending=True).tolist()
    names = model.config.id2label
    print("预测情绪：", ZH[names[order[0]]], f"（{names[order[0]]}）")
    print("模型得分：", "  ".join(f"{ZH[names[i]]} {scores[i].item():.2%}" for i in order))
    print("得分反映模型对文本的判断，不代表真实心理状态。\n")


def evaluate(tokenizer, model, folder, batch_size):
    names = [model.config.id2label[i] for i in range(6)]
    test_path = DATA / "test.jsonl"
    seen = {row["group_id"] for _, row in read_jsonl(DATA / "train.jsonl")}
    texts, actual, groups = read_classification_split(test_path, model.config.id2label)
    if groups & seen:
        raise ValueError(f"{test_path} 与训练集存在重复分组")
    predicted = []
    for start in range(0, len(texts), batch_size):
        scores = predict_scores(texts[start : start + batch_size], tokenizer, model)
        if not torch.isfinite(scores).all():
            raise RuntimeError("模型输出出现异常数值")
        predicted.extend(scores.argmax(dim=1).tolist())
        if start % (50 * batch_size) == 0 or len(predicted) == len(texts):
            print(f"测试进度 {len(predicted)}/{len(texts)}", flush=True)
    report = classification_report(
        actual,
        predicted,
        labels=list(range(6)),
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=list(range(6))).tolist()
    correct = sum(a == b for a, b in zip(actual, predicted))
    print(
        f"\n预测正确 {correct}/{len(actual)}，准确率 {report['accuracy']:.2%}，"
        f"Macro-F1 {report['macro avg']['f1-score']:.4f}"
    )
    print("类别    精确率   召回率      F1    样本数")
    for name in names:
        x = report[name]
        print(
            f"{ZH[name]}  {x['precision']:8.2%} {x['recall']:8.2%} "
            f"{x['f1-score']:8.2%} {int(x['support']):7d}"
        )
    result = {
        "model": str(folder.resolve()),
        "test_file": str(test_path),
        "count": len(actual),
        "correct": correct,
        "max_length": CLASSIFIER_LENGTH,
        "label_order": names,
        "classification_report": report,
        "confusion_matrix_rows_true_columns_predicted": matrix,
    }
    output = folder.parent / (
        "test_results_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"
    )
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("测试报告：", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="指定训练好的 best 文件夹")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--eval", action="store_true", help="评估全部测试集并保存报告")
    parser.add_argument("--text", help="单句预测，完成后退出")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须大于 0")
    folder = args.model or latest_classifier()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print("加载模型：", folder, "\n设备：", device, flush=True)
    tokenizer, model = load_classifier(folder, device)
    if args.eval:
        evaluate(tokenizer, model, folder, args.batch_size)
    if args.text is not None:
        show(args.text, tokenizer, model)
    if args.eval or args.text is not None:
        return
    print("输入中文句子按回车预测。输入 /test 测试全部样本，输入 /quit 或 退出 结束。")
    for text in console_inputs("请输入："):
        if text == "/test":
            evaluate(tokenizer, model, folder, args.batch_size)
        else:
            show(text, tokenizer, model)


if __name__ == "__main__":
    main()
