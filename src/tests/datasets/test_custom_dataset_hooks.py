# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


class CustomDatasetHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the hooks without importing the training stack or downloading a tokenizer.
        source = Path(__file__).resolve().parents[2]
        cls.hooks = runpy.run_path(
            str(source / "llama_cookbook" / "datasets" / "custom_dataset.py")
        )

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.plugin = Path(directory.name) / "custom.py"
        self.plugin.write_text(
            'def load_examples(config, tokenizer, split):\n'
            '    return [split]\n',
            encoding="utf-8",
        )

    def test_named_dataset_uses_separate_collator(self):
        with self.plugin.open("a", encoding="utf-8") as file:
            file.write(
                '\ndef get_data_collator(processor):\n'
                '    return lambda examples: (processor, tuple(examples))\n'
            )
        config = SimpleNamespace(file=f"{self.plugin}:load_examples")

        self.assertEqual(self.hooks["get_custom_dataset"](config, None, "train"), ["train"])
        collate = self.hooks["get_data_collator"]("processor", config)
        self.assertEqual(collate([1, 2]), ("processor", (1, 2)))

    def test_missing_collator_uses_default_with_named_dataset(self):
        config = SimpleNamespace(file=f"{self.plugin}:load_examples")
        self.assertIsNone(self.hooks["get_data_collator"](None, config))


if __name__ == "__main__":
    unittest.main()
