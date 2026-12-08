"""Emotion AI 离线双模型助手。PyCharm 直接运行，或传 --text "给我讲个电脑笑话"。"""

import argparse
from emotionai.assistant import EmotionAI
from emotionai.project import console_inputs
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="单次输入，回复后退出")
    # 兼容已有 PyCharm 配置，合并模型现在默认处理普通对话。
    parser.add_argument("--context", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    bot = EmotionAI()
    if args.text is not None:
        print(bot.reply(args.text))
        return
    print("\nEmotion AI 已就绪。情绪推测可能有误。输入中文消息后回车。")
    print("试试“今天终于交稿了，讲个关于电脑的笑话！”")
    print("可输入：再来一个 / 听我说 / 清空 / 退出。输入内容只在本机处理。\n")
    for text in console_inputs("你 > ", exits=("/quit", "退出", "exit")):
        if text in ("清空", "/clear"):
            bot.clear()
            print("已清除本轮话题。\n")
        else:
            print("助手 >", bot.reply(text), "\n")


if __name__ == "__main__":
    main()
