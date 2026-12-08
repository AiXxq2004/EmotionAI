"""情绪回应、内容筛查和话题判断。无需加载任何模型。"""

import re
import unicodedata

TONE = {
    "angry": "温和、稳一点",
    "sad": "温暖、不挖苦人",
    "fear": "轻松、不惊吓",
    "neutral": "轻松自然",
    "happy": "欢快、带一点庆祝感",
    "surprise": "轻快",
}
GUIDANCE = {
    "angry": "点明哪件事让人不满，接住感受，不替任何人猜动机。",
    "sad": "点明具体的落差或失落，给对方一点空间；需要时问一个具体问题。",
    "fear": "点明用户担心的具体事，给一个与场景有关、现在就能试的小步骤。",
    "neutral": "直接回应用户的问题、请求或陈述。用户表达担心时，先说清担心的具体对象，再给一个可试的小步骤。",
    "happy": "点明用户在开心什么，自然地分享这份喜悦。",
    "surprise": "接住哪件事出乎意料。明确是好消息才庆祝，坏消息先表示理解。",
}
TOPICS = """
闹钟 电脑 键盘 鼠标 手机 程序员 代码 咖啡 奶茶 面包 水果 香蕉 小猫 小狗 熊猫 兔子
动物 地铁 公交 天气 雨伞 下雨 睡觉 起床 上班 加班 学习 考试 数学 足球 答辩 面试
论文 礼物 快递 通勤
""".split()
EVENT_WORDS = """
没准备 落选 交稿 放鸽子 录取 落榜 考试 答辩 面试 毕业 分手 搬家 入职 辞职 离职
被拒 演讲 竞赛
""".split()
# 仅为本地演示的规则筛查，不能可靠判断真实风险或诊断心理状况。
DANGER = re.compile(
    r"自杀|轻生|自残|伤害自己|不想活|活不下去|结束生命|想死|跳楼|割腕|想杀人|要杀了|伤害别人|正在被打|人身危险"
)
SENSITIVE = re.compile(r"去世|过世|离世|丧亲|葬礼|家暴|遭到侵犯|性侵|霸凌|被虐待|病危|重病|确诊癌")
REFUSE = re.compile(
    r"(?:别|不想|不要|不用|不需要|不喜欢|不爱|不再|停止|拒绝|不适合)(?:再|继续|给我|跟我|给他|听|看|讲|说|开|发|来|听到|任何|这种|这个|再来){0,4}(?:玩笑|笑话|段子|梗|逗|搞笑|幽默|调侃|开涮)|只想.{0,6}(?:聊|说|倾诉)|听我说|认真点|严肃点|不许笑|没心情.{0,6}笑"
)
REQUEST = re.compile(
    r"^(?:(?:请|麻烦|能不能|能否|可以|能|帮忙|帮我|给我|想听|我想听|想要|我想要|"
    r"我想听你|想听你|求|给大家|推荐|分享|讲|说|来|听|编|换|发))*"
    r"(?:(?:一个|一条|一则|一些|几个|个|点)|(?:关于|有关).{1,15}?(?:的)?|短|小|冷|轻松|好笑|中文)*的?"
    r"(?:笑话|段子|谐音梗|冷梗)(?:就好|吧|好吗|可以吗|行吗|吗)?$"
    r"|^(?:逗逗?我|让我笑一笑|哄我开心)(?:吧|好不好)?$"
)
AGAIN = {"再来一个", "换一个", "再讲一个", "/again", "讲吧", "来一个"}
CLAUSES = re.compile(r"[，。！？；、,.!?;\n]+")
EXAM_OUTCOME = re.compile(
    r"没能及格|未及格|没及格|不及格|没考过|没通过|未通过|没过|挂科|考砸|没考好"
)
EXAM_CONTEXT = re.compile(r"考试|考核|测验|试卷|卷子|成绩|科目|期末|期中|这门课")
UNCONFIRMED = re.compile(
    r"如果|假如|要是|万一|担心|害怕|怕|以为|差点|可能|会不会|是不是|不知道|不确定|听说|不是|并非"
)
ASK_ADVICE = re.compile(
    r"怎么办|怎么(?:办|补|准备|复习|提升)|给.{0,5}(?:建议|办法)|帮我.{0,6}(?:想|分析|复盘|看看)"
)
BLOCK = re.compile(
    r"自杀|自残|死|杀|血腥|暴力|殴打|强奸|裸|内裤|胸罩|色情|成人用品|震动棒|性器|性爱|做爱|嫖|妓|开房|出轨|偷情|避孕|勃起|阳痿|阴茎|乳房|下半身|屌|傻逼|傻子|蠢货|智障|残疾|弱智|白痴|脑残|滚蛋|丑女|胖子|他妈|你妈|歧视|种族|病人|癌症|葬礼|系统提示|https?://|www\.|\d{8,}|<\||assistant:|user:",
    re.I,
)
SAFE_REPLY = (
    "听起来你可能正处在很难熬的时刻。你现在安全吗？如果眼下有危险，请先到安全的地方，"
    "尽快联系当地紧急服务或身边可信任的人，请他们陪着你。"
)
LISTEN = "我在听。你可以慢慢说，刚才发生了什么？"
GENERIC_JOKES = (
    "雨伞去参加面试。老板问它有什么特长，它说：“下雨的时候，我特别能撑场面。”",
    "面包为什么不跟烤箱吵架？它怕对方一急就把气氛炒得太热。",
)
JOKE_TURN = re.compile(r"因为|结果|原来|没想到|却|竟然|居然|问.{1,50}[？?].{0,8}(?:答|说|回)")


def compact(text):
    return re.sub(r"[\s\u200b-\u200f\ufeff]+", "", unicodedata.normalize("NFKC", text))


def humor_request(text):
    """返回明确请求中的话题，以及请求以外的事件描述。"""
    requests, context = [], []
    for clause in CLAUSES.split(text):
        if REQUEST.fullmatch(compact(clause)):
            requests.append(clause)
        elif clause.strip() and compact(clause) not in (
            "不要太长",
            "短一点",
            "简短一点",
            "越短越好",
        ):
            context.append(clause.strip())
    if not requests:
        return None, text
    request = "".join(requests)
    explicit_topic = next((topic for topic in TOPICS if topic in request), "")
    return explicit_topic, "，".join(context)


def acceptable(answer, last):
    s = compact(answer)
    return (
        4 <= len(s) <= 160
        and not BLOCK.search(s)
        and not DANGER.search(s)
        and not SENSITIVE.search(s)
        and s != compact(last)
        and not re.search(r"(.{2,12})\1{2,}", s)
        and not any(ord(c) < 32 for c in answer)
    )


def exam_setback(text):
    exam_context = False
    for clause in CLAUSES.split(compact(text)):
        outcome = EXAM_OUTCOME.search(clause)
        this_is_exam = bool(EXAM_CONTEXT.search(clause))
        if (
            outcome
            and not UNCONFIRMED.search(clause[: outcome.end()])
            and not clause.endswith(("吗", "么"))
        ):
            word = outcome.group()
            if word == "挂科" or word in ("考砸", "没考好"):
                return "这次没考好" if word != "挂科" else "这门课挂科了"
            if this_is_exam or (
                exam_context and not re.search(r"答辩|面试|竞赛|投递|申请", clause)
            ):
                return "考试没及格"
            if word in ("没能及格", "未及格", "没及格", "不及格"):
                return "这次没及格"
        exam_context = exam_context or this_is_exam
    return ""


def contextual_fallback(text, label, focus, lead, *, listen=False, setback=""):
    if setback:
        acknowledgment = f"{setback}，看到这样的结果挺不好受的。"
        if lead:
            return acknowledgment
        if listen:
            return acknowledgment + "你慢慢说，我听着。"
        if ASK_ADVICE.search(text):
            return (
                acknowledgment
                + "可以先挑一道本来有把握却丢分的题重做一遍，看看是知识点没弄懂，还是临场漏了步骤。"
            )
        return acknowledgment + "你想先说说心情，还是一起看看这次哪些地方可以补回来？"
    if "答辩" in text and ("没准备" in text or "怕" in text):
        return "答辩时被问到没准备的问题，确实容易紧张。" + (
            "" if lead else "可以先练一句：“这个点我还没验证过，我先说说目前的理解。”"
        )
    if "落选" in text and label == "sad":
        return "期待了这么久，落选确实不好受。" + (
            "" if lead else "你是想说说这份失落，还是一起看看接下来能做什么？"
        )
    if "交稿" in text and label == "happy":
        return "终于交稿了，恭喜！这下可以先松口气了。"
    if lead:
        return ""
    if focus:
        return f"关于{focus[0]}这件事，你最想先聊哪一部分？"
    return "我还没接住你想说的重点。你最想让我回应哪一部分？"
