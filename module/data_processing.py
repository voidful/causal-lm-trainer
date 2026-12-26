"""Load prompt/answer pairs without importing a training framework."""

import json
from pathlib import Path


def check_row(row, location):
    if not isinstance(row, dict):
        raise ValueError(f"{location}: expected one JSON object")
    for field in ("prompt", "answer"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"{location}: {field} must be a non-empty string")
    return {"prompt": row["prompt"], "answer": row["answer"]}


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON ({exc.msg})") from exc
            rows.append(check_row(row, location))
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def load_squad():
    from datasets import load_dataset

    data = load_dataset("rajpurkar/squad")

    def pairs(split):
        for i, row in enumerate(data[split], 1):
            prompt = f"Context: {row['context']}\nQuestion: {row['question']}\nAnswer:"
            yield check_row({"prompt": prompt, "answer": row["answers"]["text"][0]},
                            f"{split}:{i}")

    return list(pairs("train")), list(pairs("validation"))


def check_overlap(train, validation):
    seen = {row["prompt"].strip() for row in train}
    for i, row in enumerate(validation, 1):
        if row["prompt"].strip() in seen:
            raise ValueError(f"validation row {i}: prompt overlap with training data")


def encode_pair(row, tokenizer, max_length, truncate_prompt=False):
    """Keep labels aligned. The causal model performs the one-token shift."""
    prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
    answer = tokenizer.encode(row["answer"], add_special_tokens=False)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("set an EOS token before encoding")
    if not prompt or not answer:
        raise ValueError("prompt and answer must each produce at least one token")
    if answer[-1] != eos:
        answer.append(eos)
    room = max_length - len(answer)
    if room < 1:
        raise ValueError("answer and EOS leave no room for the prompt")
    if len(prompt) > room:
        if not truncate_prompt:
            raise ValueError(f"row exceeds --max-length {max_length} (use --truncate-prompt to drop its start)")
        prompt = prompt[-room:]
    tokens = prompt + answer
    return {"input_ids": tokens, "attention_mask": [1] * len(tokens),
            "labels": [-100] * len(prompt) + answer}


class EncodedPairs:
    """A map-style dataset. Tokenize on CPU and leave placement to Trainer."""

    def __init__(self, rows, tokenizer, max_length, truncate_prompt=False):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncate_prompt = truncate_prompt

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        try:
            return encode_pair(self.rows[index], self.tokenizer, self.max_length,
                               self.truncate_prompt)
        except ValueError as error:
            raise ValueError(f"row {index + 1}: {error}") from error


class PaddedDataCollator:
    def __init__(self, pad_id):
        if pad_id is None:
            raise ValueError("a padding token ID is required")
        self.pad_id = pad_id

    def __call__(self, features):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        def pad(key, value):
            rows = [torch.as_tensor(row[key], dtype=torch.long) for row in features]
            return pad_sequence(rows, batch_first=True, padding_value=value)

        return {"input_ids": pad("input_ids", self.pad_id),
                "attention_mask": pad("attention_mask", 0),
                "labels": pad("labels", -100)}


def get_train_valid_dataset(training_args, tokenizer, model_config):
    """Original helper, now using the two distinct SQuAD splits."""
    train, validation = load_squad()
    limit = getattr(model_config, "max_position_embeddings", 512)
    return (EncodedPairs(train, tokenizer, limit, True),
            EncodedPairs(validation, tokenizer, limit, True))
