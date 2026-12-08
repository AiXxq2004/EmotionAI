"""不加载权重的回归测试，检查回复规则与训练数据路由。"""

import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

from emotionai.project import console_inputs, read_classification_split, read_jsonl
from emotionai.qwen_data import split_paths
from emotionai.rules import contextual_fallback, exam_setback, humor_request


class ReuseTests(unittest.TestCase):
    def test_exam_result_and_hypothesis(self):
        text = "我今天考试没及格"
        setback = exam_setback(text)
        self.assertEqual(setback, "考试没及格")
        self.assertIn(setback, contextual_fallback(text, "sad", [], False, setback=setback))
        self.assertEqual(exam_setback("我怕明天考试没及格"), "")

    def test_explicit_humor(self):
        self.assertEqual(
            humor_request("今天没考好，给我讲个关于雨伞的笑话。"), ("雨伞", "今天没考好")
        )
        self.assertEqual(humor_request("他昨天讲了个笑话。")[0], None)

    def test_training_modes_keep_their_own_splits(self):
        root = Path("project")
        self.assertEqual(
            split_paths(root, "mixed", "validation"),
            [
                ("qa", root / "data/qwen/qa/test.jsonl"),
                ("jokes", root / "data/qwen/jokes/test.jsonl"),
            ],
        )
        self.assertEqual(
            split_paths(root, "mixed", "train"),
            [
                ("qa", root / "data/qwen/qa/train.jsonl"),
                ("jokes", root / "data/qwen/jokes/train.jsonl"),
            ],
        )
        self.assertEqual(
            split_paths(root, "context", "validation"),
            [("context", root / "data/context_v1/validation.jsonl")],
        )

    def test_invalid_json_reports_file_and_line(self):
        with patch.object(Path, "open", mock_open(read_data='{"text":"中文"}\nnot-json\n')):
            result = read_jsonl(Path("sample.jsonl"))
            self.assertEqual(next(result), (1, {"text": "中文"}))
            with self.assertRaisesRegex(ValueError, "sample.jsonl:2"):
                next(result)

    def test_classification_split_uses_the_same_label_validation(self):
        path = Path("labels.jsonl")
        labels = {4: "happy"}
        sample = '{"text":"好开心","label":"happy","label_id":4,"group_id":"g1"}\n'
        with patch.object(Path, "open", mock_open(read_data=sample)):
            self.assertEqual(read_classification_split(path, labels), (["好开心"], [4], {"g1"}))
        with patch.object(Path, "open", mock_open(read_data=sample.replace("happy", "sad"))):
            with self.assertRaisesRegex(ValueError, "labels.jsonl:1"):
                read_classification_split(path, labels)

    def test_console_input_ignores_empty_lines_and_stops_on_quit(self):
        with patch("builtins.input", side_effect=["  ", " 你好  ", "/QUIT", AssertionError]):
            self.assertEqual(list(console_inputs("> ")), ["你好"])


if __name__ == "__main__":
    unittest.main()
