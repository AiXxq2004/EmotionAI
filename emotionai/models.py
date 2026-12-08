"""公共的 MacBERT 推理与 Qwen 加载代码。"""

from . import project  # noqa: F401  # 在 Transformers 导入前配置离线环境。

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

ZH = {
    "angry": "愤怒",
    "sad": "悲伤",
    "fear": "恐惧",
    "neutral": "中性",
    "happy": "开心",
    "surprise": "惊讶",
}
CLASSIFIER_LENGTH = 128


def load_classifier(folder, device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, output_loading_info=True
    )
    mapping = model.config.id2label
    if (
        info["missing_keys"]
        or info["mismatched_keys"]
        or set(mapping.values()) != set(ZH)
        or set(mapping) != set(range(len(ZH)))
    ):
        raise ValueError("请加载训练完整的六分类 MacBERT 模型。")
    return tokenizer, model.to(device).eval()


@torch.inference_mode()
def predict_scores(texts, tokenizer, model):
    batch = tokenizer(
        texts, padding=True, truncation=True, max_length=CLASSIFIER_LENGTH, return_tensors="pt"
    ).to(model.device)
    return model(**batch).logits.float().softmax(-1).cpu()


def gpu_compute_dtype():
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_qwen(folder, *, cuda, **kwargs):
    if cuda:
        dtype = gpu_compute_dtype()
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        opts = {"dtype": dtype, "device_map": {"": 0}, "quantization_config": quant}
    else:
        opts = {"dtype": "auto", "device_map": {"": "cpu"}}
    return AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, **opts, **kwargs)
