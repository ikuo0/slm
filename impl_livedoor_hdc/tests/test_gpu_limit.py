import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pipelines.common import main


class GpuLimitTest(unittest.TestCase):
    @patch("pipelines.common.execute")
    def test_limit(self, execute):
        tf = MagicMock()
        tf.config.list_physical_devices.return_value = ["gpu0"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            "sys.modules", {"tensorflow": tf}
        ):
            opts = ["--output-directory", tmp]
            configure = tf.config.set_logical_device_configuration
            main("SR2000", None, opts)
            configure.assert_not_called()
            (Path(tmp) / "gpu_memory_mib").write_text("3072\n")
            for stage in ("SR2000", "SR8000", "SR8100"):
                extra = ["--prompt", ""] if stage == "SR8100" else []
                main(stage, None, opts + extra)
                tf.config.LogicalDeviceConfiguration.assert_called_with(
                    memory_limit=3072
                )
                configure.assert_called_with(
                    "gpu0", [tf.config.LogicalDeviceConfiguration.return_value]
                )
            main("SR2000", None, opts + ["--gpu-memory-mib", "2048"])
            tf.config.LogicalDeviceConfiguration.assert_called_with(memory_limit=2048)
