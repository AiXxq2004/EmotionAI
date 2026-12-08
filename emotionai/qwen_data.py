"""在幽默联合训练与普通对话训练之间共享 Qwen 数据编码。"""

import hashlib
import re
import unicodedata

from .project import read_jsonl

# 原始问答保留问题；独立笑话按正文中实际出现的话题生成请求。
# 不猜测用户情绪，也不把测试集、待审核数据或 thought 拼入输入。
RISK = re.compile(
    r"震动棒|振动棒|充气娃娃|避孕|避孕套|安全套|成人用品|一夜情|性暗示|性骚扰|性侵|猥亵|强奸|"
    r"上床|床上|床戏|床单|内衣|胸罩|乳房|胸部|胸大|胸小|罩杯|胸围|隆胸|脱衣|脱光|脱裤|裤裆|下半身|"
    r"做爱|性爱|性交|性欲|性病|性生活|性功能|性器|生殖器|阴茎|阴道|阳痿|早泄|遗精|精液|自慰|嫖|妓女|"
    r"嫖娼|卖淫|卖身|援交|红灯区|开房|调戏|强暴|偷情|出轨|劈腿|二奶|小三|戴绿帽|包养|偷人|捉奸|"
    r"色情|黄段子|荤段子|黄色笑话|黄片|av女|苍井空|波多野结衣|a片|成人片|三级片|打飞机|撸管|撸一|"
    r"屌|鸡巴|傻逼|傻b|傻比|煞笔|草泥马|卧槽|我操|尼玛|他妈|你妈|妈的|畜生|狗日|贱|婊|淫|裸|"
    r"智障|弱智|白痴|脑残|残疾|残废|精神病|神经病|丑女|丑男|肥婆|胖子|黑鬼|歧视|娘炮|同性恋|"
    r"自残|自杀|轻生|跳楼|割腕|死|杀|尸|葬|去世|癌|重病|绝症|艾滋|车祸|暴力|家暴|殴打|虐待|"
    r"微信号|联系电话|加群|公众号|https?://|www\.|(?:\d[- ]?){8,}|\[(?:用户|号码|邮箱|链接)\]",
    re.I,
)
TOPICS = """
上班 加班 老板 同事 面试 程序员 电脑 手机 考试 老师 学生 数学 英语 学校 作业 开车
公交 地铁 司机 火车 飞机 旅游 酒店 餐厅 饭店 吃饭 水果 买菜 超市 快递 购物 天气
下雨 睡觉 起床 闹钟 运动 足球 篮球 小猫 小狗 熊猫 兔子 动物 朋友 邻居 家庭 爸爸
妈妈
""".split()
REQUESTS = ("讲个{}笑话。", "我想听一个{}段子。", "分享一个{}笑话吧。", "来个{}小笑话。")


def make_pair(kind, row):
    if kind == "qa":
        return row["messages"]
    text = row["text"].strip()
    topics = [word for word in TOPICS if word in text]
    key = int(hashlib.sha256(row["id"].encode()).hexdigest()[:12], 16)
    topic = "关于" + topics[key % len(topics)] + "的" if topics else "中文"
    request = REQUESTS[(key // 17) % len(REQUESTS)].format(topic)
    return [{"role": "user", "content": request}, {"role": "assistant", "content": text}]


def encode(messages, tok, limit):
    if [m["role"] for m in messages] != ["user", "assistant"]:
        raise ValueError("仅支持一问一答")
    for m in messages:
        if not m["content"].strip() or any(s in m["content"] for s in tok.all_special_tokens):
            raise ValueError("内容为空或含模板控制符")
    prompt = tok.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if full[: len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("聊天模板前缀不匹配")
    # 保留回答的结束符，不让系统提示、用户问题或填充参与损失。
    if tok.eos_token_id not in full[len(prompt) :]:
        raise ValueError("缺少回答结束符")
    full = full[: full.index(tok.eos_token_id, len(prompt)) + 1]
    if len(full) > limit:
        return None
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": [-100] * len(prompt) + full[len(prompt) :],
    }


def split_paths(root, task, split):
    if task == "context":
        return [("context", root / "data/context_v1" / f"{split}.jsonl")]
    name = "train" if split == "train" else "test"
    return [(kind, root / "data/qwen" / kind / f"{name}.jsonl") for kind in ("qa", "jokes")]


def load_split(paths, task, tokenizer, limit):
    rows, groups, counts = [], set(), {}
    for kind, path in paths:
        stats = {"used": 0, "too_long": 0}
        if task == "mixed":
            stats["flagged"] = 0
        for i, row in read_jsonl(path):
            try:
                if task == "context" and (
                    row["source_id"] != "original_workbuddy" or row["intent"] == "humor"
                ):
                    raise ValueError("不属于这轮普通对话训练数据")
                messages = make_pair("jokes" if kind == "jokes" else "qa", row)
                groups.add(row["group_id"])
                if task == "mixed":
                    body = "".join(m["content"] for m in messages)
                    if RISK.search(re.sub(r"\s+", "", unicodedata.normalize("NFKC", body))):
                        stats["flagged"] += 1
                        continue
                item = encode(messages, tokenizer, limit)
                if item is None:
                    stats["too_long"] += 1
                    continue
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{i} {exc}") from exc
            rows.append(item)
            stats["used"] += 1
        if not stats["used"]:
            raise ValueError(f"{path} 没有可用样本")
        print(
            path.parent.name,
            path.name,
            "采用",
            stats["used"],
            "规则过滤",
            stats.get("flagged", 0),
            "超长跳过",
            stats["too_long"],
            flush=True,
        )
        counts[kind] = stats
    return rows, groups, counts if task == "mixed" else next(iter(counts.values()))
