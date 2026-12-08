# Emotion AI

在 PyCharm 打开 D:\python\aaa，使用 D:\Aicbl\minimind\python.exe。运行 emotion_ai.py 进入聊天。普通回复和笑话共用 models/Qwen2.5-1.5B-EmotionAI 下的一套权重，MacBERT 负责情绪分类。

## PyCharm 入口

| 文件 | 直接运行 | 常用参数 |
|---|---|---|
| emotion_ai.py | 开始本地聊天 | --text "讲个关于雨伞的笑话" |
| test_macbert.py | 输入中文查看情绪分类 | --eval 批量评估，--cpu 使用 CPU |
| train_macbert.py | 训练六分类模型 | --smoke 单步检查 |
| train_qwen_all.py | 联合训练问答和笑话 | --check、--smoke、--resume |
| train_qwen_context.py | 训练普通对话实验适配器 | --check、--smoke、--resume |

新训练得到的适配器会另存到 runs。当前聊天使用已合并的 Qwen，之后再训练出的适配器需要合并到新的权重后才会用于聊天。幽默训练沿用当前项目的验证文件。普通对话的 independent_eval.jsonl 仍只用于独立评估。

## 修改代码时从哪里找

| 模块 | 用途 |
|---|---|
| emotionai/project.py | 项目路径、离线配置、模型定位和 MacBERT 数据读取 |
| emotionai/models.py | MacBERT 加载与预测、Qwen 4-bit 加载 |
| emotionai/rules.py | 情境判断、笑话意愿、回复筛查和备用文案 |
| emotionai/assistant.py | 对话状态、提示构建和双模型调用 |
| emotionai/qwen_data.py | 训练数据路径、筛选和问答编码 |
| emotionai/training.py | MacBERT 与 Qwen 共用的命令行参数、训练配置和执行检查 |
| emotionai/qwen_training.py | 两个 Qwen 入口共享的训练、验证、保存与恢复 |

在项目根目录用现有 Python 运行 python -m unittest discover -s tests，可检查规则、数据入口和解析错误，无需加载模型。
