"""SentencePiece によるトークン化。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from libs import tokenize_text


def run(args: Namespace, paths: dict[str, Path], metadata: Path) -> dict:
    return {
        "stats": tokenize_text.run(
            paths["db"], paths["tokens"], paths["sp"], args.vocab_size
        )
    }
