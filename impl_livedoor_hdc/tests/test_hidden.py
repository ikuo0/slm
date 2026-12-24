"""隠れ層の既定値とコマンドライン指定を検証する。"""

from __future__ import annotations

import argparse
import unittest

from libs.model import DEFAULT_HIDDEN, add_hidden_option, parse_hidden_param


class HiddenTest(unittest.TestCase):
    def test_layers(self) -> None:
        parser = argparse.ArgumentParser()
        add_hidden_option(parser)
        self.assertEqual(
            parser.parse_args([]).hidden_param or DEFAULT_HIDDEN,
            ((256, "relu"), (256, "relu")),
        )
        args = parser.parse_args(
            [
                "--hidden-param",
                "512,relu",
                "--hidden-param",
                "256,eLU",
                "--hidden-param",
                "128,linear",
            ]
        )
        self.assertEqual(
            args.hidden_param, [(512, "relu"), (256, "elu"), (128, "linear")]
        )

    def test_invalid(self) -> None:
        for value in ("0,relu", "-1,relu", "256", "128,", "128,relu,elu", "64,invalid"):
            with self.subTest(value=value), self.assertRaises(
                argparse.ArgumentTypeError
            ):
                parse_hidden_param(value)


class LearnOptionsTest(unittest.TestCase):
    def test_options(self) -> None:
        from libs.model import LearnOptions, add_training_options

        parser = argparse.ArgumentParser()
        add_training_options(parser)
        self.assertEqual(parser.parse_args([]).learn_options, LearnOptions(True, 0))
        for raw, expected in [
            ("none", LearnOptions(False, 0)),
            ("layernormalization", LearnOptions(True, 0)),
            ("Dropout", LearnOptions(False, 0.1)),
            ("Dropout=0.25, LayerNormalization", LearnOptions(True, 0.25)),
            ("LayerNormalization,Dropout=0", LearnOptions(True, 0)),
        ]:
            args = parser.parse_args(["--learn-options=" + raw])
            self.assertEqual(args.learn_options, expected)

    def test_invalid_options(self) -> None:
        from libs.model import parse_learn_options

        for raw in (
            "",
            "unknown",
            "Dropout=nan",
            "Dropout=1",
            "Dropout=-0.1",
            "LayerNormalization=1",
            "Dropout=",
            "Dropout,dropout",
        ):
            with self.subTest(raw=raw), self.assertRaises(argparse.ArgumentTypeError):
                parse_learn_options(raw)
