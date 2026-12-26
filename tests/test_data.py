import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from types import SimpleNamespace

from main import prepare
from module.data_processing import (
    PaddedDataCollator, check_overlap, encode_pair, read_jsonl,
)
from module.eval_metric import compute_metrics_fn


class Codes:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class DataTests(unittest.TestCase):
    def test_alignment(self):
        row = encode_pair({"prompt": "AB", "answer": "CD"}, Codes(), 5)
        self.assertEqual(row["input_ids"], [65, 66, 67, 68, 99])
        self.assertEqual(row["labels"], [-100, -100, 67, 68, 99])
        self.assertEqual(row["attention_mask"], [1] * 5)

    def test_trim_only_prompt_when_requested(self):
        pair = {"prompt": "ABC", "answer": "D"}
        with self.assertRaisesRegex(ValueError, "max-length"):
            encode_pair(pair, Codes(), 3)
        self.assertEqual(encode_pair(pair, Codes(), 3, True)["input_ids"], [67, 68, 99])
        with self.assertRaisesRegex(ValueError, "leave no room"):
            encode_pair(pair, Codes(), 2, True)

    def test_padding_does_not_mask_real_eos(self):
        pairs = [{"prompt": "A", "answer": "B"}, {"prompt": "DE", "answer": "FG"}]
        result = PaddedDataCollator(99)([encode_pair(p, Codes(), 10) for p in pairs])
        self.assertEqual(result["input_ids"][0].tolist(), [65, 66, 99, 99, 99])
        self.assertEqual(result["attention_mask"][0].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(result["labels"][0].tolist(), [-100, 66, 99, -100, -100])

    def test_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_overlap([{"prompt": "input "}], [{"prompt": " input"}])

    def test_truncation_cannot_leak_train_prompts_into_validation(self):
        args = SimpleNamespace(max_length=3, truncate_prompt=True)
        seen = set()
        prepare([{"prompt": "AB", "answer": "C"}], Codes(), args, "train", seen)
        with self.assertRaisesRegex(ValueError, "overlap after"):
            prepare([{"prompt": "DB", "answer": "E"}], Codes(), args, "validation", seen)

    def test_line_number_and_whitespace(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "rows.jsonl"
            row = {"prompt": " 你好\n", "answer": " hello"}
            file.write_text(json.dumps(row), encoding="utf-8-sig")
            self.assertEqual(read_jsonl(file), [row])
            for bad in ["", "[]", "{}", '{"prompt":"a","answer":null}', "not JSON"]:
                file.write_text(json.dumps(row) + "\n" + bad + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, r"rows.jsonl:2:"):
                    read_jsonl(file)

    def test_one_decoded_example(self):
        self.assertEqual(compute_metrics_fn(["Hello world"], ["hello world"]),
                         {"em": 1, "f1": 1, "cer": 0, "wer": 0})
        with self.assertRaises(ValueError):
            compute_metrics_fn([], ["one"])
