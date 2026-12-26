import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.tiny_model import create_model
from main import options, run


class OfflineTraining(unittest.TestCase):
    def test_preview_then_train(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            model, out = root / "base", root / "adapter"
            create_model(model)
            argv = ["--train-file", "examples/train.jsonl", "--validation-file", "examples/validation.jsonl",
                    "--model", str(model), "--cpu", "--local-files-only", "--max-length", "64",
                    "--max-steps", "1", "--output-dir", str(out)]
            run(options().parse_args(argv + ["--preview"]))
            self.assertFalse(out.exists())
            run(options().parse_args(argv))
            self.assertTrue((out / "adapter_model.safetensors").is_file())
            metrics = json.loads((out / "eval_results.json").read_text())
            self.assertTrue(math.isfinite(metrics["eval_loss"]))
            with self.assertRaisesRegex(ValueError, "new or empty"):
                run(options().parse_args(argv))
