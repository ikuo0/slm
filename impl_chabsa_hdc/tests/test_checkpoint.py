"""モデルの保存中断時に前回の保存内容を保護する。"""
from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

from libs.model import _save_checkpoint


class CheckpointTest(unittest.TestCase):
    def test_interrupted_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.keras"
            meta = Path(tmp) / "metadata.json"
            path.write_bytes(b"previous")
            meta.write_text("{}")

            def incomplete(target: Path) -> None:
                with zipfile.ZipFile(target, "w") as archive:
                    archive.writestr("config.json", "{}")

            model = Mock()
            model.save.side_effect = incomplete
            with self.assertRaisesRegex(ValueError, "重み"):
                _save_checkpoint(model, path, meta, {"epoch": 2})
            self.assertEqual(path.read_bytes(), b"previous")
            self.assertEqual(meta.read_text(), "{}")
