# causal-lm-trainer

Fine-tune a causal language model with LoRA on your own prompt/answer pairs. Start with a local file check, then inspect the token counts or train an adapter. The default path does not require CUDA, a gated checkpoint, or a metrics server.

[Examples](examples) · [Dependencies](requirements.txt) · [Tests](tests)

## 1. Check your data with Python alone

Run from the repository root with Python 3.10 or newer. Save one JSON object per line in UTF-8. The two required fields are non-empty strings. Include any separator or leading space your model expects.

```jsonl
{"prompt":"Translate to French: cat\nAnswer:","answer":" chat"}
{"prompt":"Translate to French: good morning\nAnswer:","answer":" bonjour"}
```

```sh
python main.py --train-file examples/train.jsonl --validation-file examples/validation.jsonl --check-data
```

Expect `{"train_rows": 2, "validation_rows": 1}`. The check reads every row, reports malformed lines by file and line number, and rejects prompts shared across splits. It does not load a tokenizer or model. Omit `--validation-file` to train without evaluation.

## 2. Try one CPU step without downloading weights

Use an isolated environment. Install the PyTorch build appropriate for your device first if needed.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python examples/tiny_model.py tiny_model
python main.py --model tiny_model --local-files-only --max-length 64 \
  --train-file examples/train.jsonl --validation-file examples/validation.jsonl --preview
python main.py --model tiny_model --local-files-only --max-length 64 \
  --train-file examples/train.jsonl --validation-file examples/validation.jsonl \
  --cpu --max-steps 1 --output-dir training_output
```

The fixture creates a random GPT-2 with a 15-token vocabulary. Use it only to check the pipeline on the included examples. The preview reads the model configuration and tokenizer, reports masked prompt tokens, supervised tokens and sequence lengths, then exits before loading weights or creating checkpoints.

Look for `adapter_model.safetensors`, `adapter_config.json`, the tokenizer, and `train_results.json` under `training_output/`. A validation file also produces `eval_results.json` with the held-out loss and its exponential when finite. A second run needs a new or empty output directory.

## 3. Train on your own examples

Replace both files and the model directory. Omit `--local-files-only` if you want to fetch an accessible model from the Hugging Face Hub. Use `--tokenizer` if its matching tokenizer is stored separately. Run with `--preview` first, especially when prompts are long.

```sh
python main.py --model ./my-causal-model --local-files-only \
  --train-file train.jsonl --validation-file valid.jsonl \
  --max-length 512 --batch-size 2 --gradient-accumulation-steps 4 \
  --epochs 1 --learning-rate 0.0005 --output-dir runs/first
```

- The [encoder and collator](module/data_processing.py) tokenize prompt and answer separately without inserting a chat template. Format chat prompts yourself. An answer receives EOS unless it already ends with EOS.
- For prompt IDs `[11, 12]`, answer `[13]` and EOS `2`, the input is `[11, 12, 13, 2]`. Labels are `[-100, -100, 13, 2]`. The [causal model shifts labels internally](https://huggingface.co/docs/transformers/en/model_doc/gpt2). Padding uses the tokenizer's pad ID, attention mask zero and label `-100`. A real EOS is still supervised if it doubles as padding.
- `--max-length` includes the prompt, answer and EOS. Oversized rows fail unless you allow `--truncate-prompt` to drop tokens from the **start** of the prompt. The full answer and at least one prompt token must fit. Tokenized prompts are checked again for overlap between splits.
- With `--squad` in place of local files the trainer downloads [SQuAD](https://huggingface.co/datasets/rajpurkar/squad), uses separate train and validation splits, puts the context and question in the prompt and takes the first answer. Allow room for long contexts.
- For [4-bit QLoRA](https://huggingface.co/docs/peft/en/developer_guides/quantization), install a compatible `bitsandbytes` build on CUDA and add `--int4`. The included `ds_zero3_cpu.yaml` sets `distributed_type: NO` and does not enable DeepSpeed ZeRO.

The adapter requires the same base model for inference.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("./my-causal-model")
model = PeftModel.from_pretrained(base, "runs/first").eval()
tokenizer = AutoTokenizer.from_pretrained("runs/first")
```

The trainer evaluates teacher-forced answer loss. For separately generated strings, [compute_metrics_fn](module/eval_metric.py) supports exact match, token F1, CER and WER. Optional BLEU and ROUGE require a separate NLGEval installation and `include_nlgeval=True`. These text metrics use English normalization and whitespace word boundaries.

Run `python -m unittest -v` for the offline data, padding, split and CPU adapter tests.

## License

MIT
