"""SR8100 のコマンドライン入口。"""

from __future__ import annotations

from ..common import main
from . import run

if __name__ == "__main__":
    main("SR8100", run)
