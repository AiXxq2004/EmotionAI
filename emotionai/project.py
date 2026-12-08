"""统一定位项目文件，并让模型读写始终使用本地文件。"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MACBERT_BASE = Path("models/chinese-macbert-base")
MACBERT_DATA = Path("data/macbert")
QWEN_BASE = Path("models/Qwen2.5-1.5B-Instruct")
QWEN_MERGED = Path("models/Qwen2.5-1.5B-EmotionAI")
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
deps = ROOT / "qwen_deps"
if deps.is_dir() and str(deps) not in sys.path:
    sys.path.insert(0, str(deps))


def model_complete(folder):
    return all((folder / name).is_file() and (folder / name).stat().st_size for name in MODEL_FILES)


def latest_classifier(root=None):
    runs = (ROOT if root is None else root) / "runs/macbert"
    for folder in sorted(runs.glob("*/best"), reverse=True):
        if model_complete(folder):
            return folder
    raise FileNotFoundError(f"在 {runs} 下未找到完整的 best 模型。")


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} JSON 无法解析") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} 每行应是一个 JSON 对象")
            yield line_number, row


def read_classification_split(path, labels):
    """一次检查并提取训练和评估共用的文本、标签与分组。"""
    texts, ids, groups = [], [], set()
    for line, row in read_jsonl(path):
        index = row.get("label_id")
        text = row.get("text")
        if (
            not isinstance(text, str)
            or not text.strip()
            or not isinstance(index, int)
            or index not in labels
            or labels[index] != row.get("label")
        ):
            raise ValueError(f"{path}:{line} 文本为空或情绪标签不一致")
        texts.append(text)
        ids.append(index)
        groups.add(row["group_id"])
    if set(ids) != set(labels):
        raise ValueError(f"{path} 未覆盖全部情绪类别")
    return texts, ids, groups


def console_inputs(prompt, *, exits=("/quit", "退出")):
    while True:
        try:
            text = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text.lower() in exits:
            return
        if text:
            yield text
