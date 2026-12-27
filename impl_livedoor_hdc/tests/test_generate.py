"""連続生成時の終了条件と文脈更新を検証する。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sentencepiece as sp

from libs.model import generate, _sample_weights


class GenerationTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.tokenizer = base / "tokenizer.model"
        self.text = base / "output.txt"
        self.basis = base / "basis.npz"
        with self.tokenizer.open("wb") as writer:
            sp.SentencePieceTrainer.train(
                sentence_iterator=iter(["あいう"]),
                model_writer=writer,
                model_type="char",
                vocab_size=16,
                hard_vocab_limit=False,
                add_dummy_prefix=False,
                user_defined_symbols=["<n>"],
                minloglevel=2,
            )
        self.codec = sp.SentencePieceProcessor(model_file=str(self.tokenizer))
        np.savez(
            self.basis,
            vectors=np.ones((len(self.codec), 1000), dtype=np.int8),
            bos=self.codec.bos_id(),
            weight="inverse",
        )

    def run_prompt(self, prompt: str, **options) -> dict:
        return generate(
            Path("model.keras"),
            self.tokenizer,
            self.basis,
            self.text,
            prompt,
            **options,
        )

    @patch("tensorflow.keras.models.load_model")
    def test_eos(self, load) -> None:
        model = load.return_value
        ids = [
            self.codec.piece_to_id("い"),
            self.codec.piece_to_id("<n>"),
            self.codec.eos_id(),
        ]
        model.return_value.numpy.side_effect = [
            np.eye(len(self.codec))[[i]] for i in ids
        ]
        stats = self.run_prompt("あ", num_sample=5, prob_power="greedy")
        self.assertEqual(self.text.read_text(), "SAMPLE1: あい\n")
        self.assertEqual(
            stats["samples"][0],
            dict(generated_tokens=2, total_tokens=3, stop_reason="eos"),
        )
        self.assertEqual(model.call_count, 3)
        self.assertEqual(model.call_args_list[1].args[0][0, ids[0]], 1)

    @patch("tensorflow.keras.models.load_model")
    def test_budget(self, load) -> None:
        with self.assertRaises(ValueError):
            self.run_prompt("あ" * 1001)
        self.assertEqual(self.run_prompt("あ" * 1000)["generated_tokens"], 0)
        load.assert_not_called()
        load.return_value.return_value.numpy.return_value = np.eye(len(self.codec))[
            [self.codec.piece_to_id("い")]
        ]
        stats = self.run_prompt("あ" * 999)
        self.assertEqual(stats["stop_reason"], "max_tokens")
        self.assertEqual(self.text.read_text(), "SAMPLE 1(no eos): " + "あ" * 999 + "い")
        load.return_value.assert_called_once()
        self.assertEqual(self.run_prompt("", max_tokens=3)["generated_tokens"], 3)

    def test_power(self) -> None:
        probs = np.array([0.0, 0.2, 0.8])
        for power, ratio in [(0.5, 2), (1, 4), (2, 16)]:
            np.testing.assert_allclose(
                _sample_weights(probs, power), np.array([0, 1, ratio]) / (1 + ratio)
            )

    @patch("tensorflow.keras.models.load_model")
    def test_independent_samples(self, load) -> None:
        model = load.return_value
        eos = self.codec.eos_id()
        ids = [self.codec.piece_to_id("い"), eos, self.codec.piece_to_id("う"), eos]
        model.return_value.numpy.side_effect = [
            np.eye(len(self.codec))[[i]] for i in ids
        ]
        stats = self.run_prompt("あ", num_sample=2)
        self.assertEqual(stats["prob_power"], 1.0)
        self.assertEqual(self.text.read_text(), "SAMPLE1: あい\n\nSAMPLE2: あう")
        self.assertEqual(len(stats["samples"]), 2)
        load.assert_called_once()
        np.testing.assert_array_equal(
            model.call_args_list[0].args[0], model.call_args_list[2].args[0]
        )

    @patch("tensorflow.keras.models.load_model")
    def test_mixed_endings(self, load) -> None:
        prompt = "あ" * 999
        ids = [self.codec.eos_id(), self.codec.piece_to_id("い")]
        load.return_value.return_value.numpy.side_effect = [
            np.eye(len(self.codec))[[i]] for i in ids
        ]
        self.run_prompt(prompt, num_sample=2)
        self.assertEqual(
            self.text.read_text(),
            f"SAMPLE1: {prompt}\n\nSAMPLE 2(no eos): {prompt}い",
        )
