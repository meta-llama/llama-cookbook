# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


class OCRVQAProcessorTests(unittest.TestCase):
    def setUp(self):
        datasets = ModuleType("datasets")
        self.load_dataset = datasets.load_dataset = Mock()
        repo_root = Path(__file__).resolve().parents[3]
        recipe = repo_root / "getting-started/finetuning/datasets/ocrvqa_dataset.py"
        with patch.dict(sys.modules, {"datasets": datasets, "torch": ModuleType("torch")}):
            self.recipe = runpy.run_path(str(recipe))

    def test_text_tokenizer_is_rejected_before_dataset_load(self):
        tokenizer = SimpleNamespace(pad_token_id=0)
        with self.assertRaisesRegex(ValueError, "OCRVQA requires a vision processor"):
            self.recipe["get_custom_dataset"](None, tokenizer, "train")
        self.load_dataset.assert_not_called()

    def test_vision_processor_can_load_dataset(self):
        processor = SimpleNamespace(image_processor=object())
        dataset = Mock()
        dataset.select.return_value.train_test_split.return_value = {"train": ["sample"]}
        self.load_dataset.return_value = {"train": dataset}

        self.assertEqual(self.recipe["get_custom_dataset"](None, processor, "train"), ["sample"])
        self.load_dataset.assert_called_once_with("HuggingFaceM4/the_cauldron", name="ocrvqa")


if __name__ == "__main__":
    unittest.main()
