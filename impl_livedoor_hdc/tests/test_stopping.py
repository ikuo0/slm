"""学習 CLI の早期終了設定を確認する。"""

from __future__ import annotations

import argparse
import unittest

from libs.model import add_training_options


class StoppingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = argparse.ArgumentParser(exit_on_error=False)
        add_training_options(self.parser)

    def test_defaults_and_options(self) -> None:
        args = self.parser.parse_args([])
        self.assertEqual((args.epochs, args.min_delta, args.patience), (100, 0.0001, 10))
        args = self.parser.parse_args(["--min-delta", "0.001", "--patience", "3"])
        self.assertEqual((args.min_delta, args.patience), (0.001, 3))

    def test_batch_size(self) -> None:
        self.assertIsNone(self.parser.parse_args(["--resume"]).batch_size)
        args = self.parser.parse_args(["--resume", "--batch-size", "1024"])
        self.assertEqual(args.batch_size, 1024)

    def test_invalid_options(self) -> None:
        for option, values in [
            ("--min-delta", ["-1", "nan", "inf"]),
            ("--batch-size", ["0", "-1", "1.5"]),
            ("--patience", ["0", "-1", "1.5"]),
        ]:
            for value in values:
                with self.subTest(option=option, value=value):
                    with self.assertRaises(argparse.ArgumentError):
                        self.parser.parse_args([option, value])
