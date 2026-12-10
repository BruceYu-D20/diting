import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


SCRIPT_PATH = Path(__file__).resolve().parent / "diagnose_whisper_generation.py"
SPEC = importlib.util.spec_from_file_location("diagnose_whisper_generation_test", SCRIPT_PATH)
diagnose = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnose)


class FakeTokenizer:
    eos_token_id = 50257

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join({100: "x"}.get(token_id, "") for token_id in token_ids)

    def get_decoder_prompt_ids(self, language, task, no_timestamps):
        return [(1, 50360), (2, 50259), (3, 50363)]


class FakeProcessor:
    tokenizer = FakeTokenizer()


class FakeModel:
    def __init__(self):
        self.generate_kwargs = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return SimpleNamespace(
            sequences=torch.tensor([[50258, 50360, 50259, 50363, 100, 100, 50257]])
        )


class WhisperGenerationOutputTest(unittest.TestCase):
    def test_full_sequences_drive_eos_length_and_token_statistics(self):
        model = FakeModel()
        dataset = {"train": [{"input_features": [[0.0]], "labels": [100, -100]}]}

        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(diagnose, "load_model_and_processor", return_value=(model, FakeProcessor())), \
                patch.object(diagnose, "load_from_disk", return_value=dataset), \
                patch.object(sys, "argv", [
                    "diagnose_whisper_generation.py",
                    "--base-model", "base",
                    "--checkpoint", "checkpoint",
                    "--dataset", "dataset",
                    "--output-dir", temp_dir,
                    "--split", "train",
                    "--sample-count", "1",
                    "--dtype", "fp32",
                    "--device", "cpu",
                    "--max-length", "7",
                ]):
            diagnose.main()

            record = json.loads(
                (Path(temp_dir) / "predictions.jsonl").read_text(encoding="utf-8").strip()
            )
            summary = json.loads((Path(temp_dir) / "summary.json").read_text(encoding="utf-8"))

        self.assertTrue(model.generate_kwargs["return_dict_in_generate"])
        self.assertEqual(record["prediction"], "xx")
        self.assertEqual(record["generated_token_count"], 3)
        self.assertTrue(record["ends_with_eos"])
        self.assertTrue(record["hit_max_length"])
        self.assertEqual(summary["eos_finished_ratio"], 1.0)
        self.assertEqual(summary["max_length_hit_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
