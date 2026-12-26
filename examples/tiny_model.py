"""Create a random, local GPT-2 fixture for a CPU smoke test (no downloads)."""

import argparse
from pathlib import Path


def create_model(folder):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, set_seed

    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError("choose a new or empty model directory")
    words = ["[UNK]", "[EOS]", "[PAD]", "Translate", "to", "French", ":", "Answer",
             "cat", "dog", "good", "morning", "chat", "bonjour", "chien"]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                         eos_token="[EOS]", pad_token="[PAD]")
    set_seed(42)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tokenizer), n_positions=64, n_embd=32, n_layer=1, n_head=2,
        bos_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    ))
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        create_model(args.folder)
    except (OSError, ValueError) as error:
        parser.error(str(error))
