"""生成結果の見出しと終了理由を確認する。"""

from __future__ import annotations

import sys
import unittest
from unittest.mock import Mock

import numpy as np
from pathlib import Path

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1] / "src/pipelines/training/phase5_inference"
    ),
)
from phase5_inference import format_readable_text, generate_single_document


class InferenceTest(unittest.TestCase):
    def test_sample_labels(self) -> None:
        docs = [
            dict(
                document_id=i,
                stopped_reason=reason,
                num_chars=2,
                num_sentences=1,
                num_tokens=1,
                elapsed_seconds=0.1,
                text="本文",
            )
            for i, reason in enumerate(("eos", "max_tokens"), 1)
        ]
        blocks = format_readable_text(docs).strip().split("\n\n")
        self.assertEqual(
            [block.split(":")[0] for block in blocks],
            ["SAMPLE1", "SAMPLE2(not eos)"],
        )
        for block, doc in zip(blocks, docs):
            self.assertIn(f": [stopped={doc['stopped_reason']},", block)
            self.assertTrue(block.endswith("\n本文"))

    def test_token_limit_and_eos(self) -> None:
        pieces = ["<unk>", "<s>", "</s>", "<n>", "当社の売上高"]
        tokenizer = Mock(pieces=pieces, vocab_size=len(pieces), unk_id=0)
        tokenizer.token_to_id.side_effect = pieces.index
        for ids, reason, length in [([4, 3], "max_tokens", 2), ([4, 2], "eos", 1)]:
            with self.subTest(reason=reason):
                model = Mock()
                model.return_value.numpy.side_effect = [
                    np.eye(len(pieces))[[i]] for i in ids
                ]
                doc = generate_single_document(
                    model, tokenizer, max_tokens=2, sampling_mode="greedy"
                )
                self.assertEqual(doc["stopped_reason"], reason)
                self.assertEqual(doc["num_tokens"], length)
                self.assertEqual(doc["num_chars"], len(pieces[4]))
                self.assertEqual(model.call_count, 2)
