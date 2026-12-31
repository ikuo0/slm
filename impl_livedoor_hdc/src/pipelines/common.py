"""各工程のパス解決と実行記録。"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from collections.abc import Callable

Stage = Callable[[argparse.Namespace, dict[str, Path], Path], dict]

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    "SR0000": (["db"], {}),
    "SR1000": (["db"], dict(tokens="tokens.json", sp="tokenizer.model")),
    "SR1100": (["tokens"], dict(x="x.npz", y="y.npy", basis="basis.npz")),
    "SR2000": (["x", "y", "sp"], dict(model="model.keras")),
    "SR8100": (["model", "sp", "basis"], dict(text="generated.txt")),
}


def info(path: Path) -> dict:
    stat = path.stat()
    return dict(
        path=str(path),
        bytes=stat.st_size,
        modified=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
    )


def execute(
    stage: str, run: Stage, args: argparse.Namespace, paths: dict[str, Path]
) -> None:
    """工程を囲む入出力と時間の記録を共通化する。"""
    directory = args.output_directory / stage
    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    record = dict(start=datetime.now(timezone.utc).isoformat())
    meta = directory / "metadata.json"
    if stage in STAGES:
        inputs, files = STAGES[stage]
        if stage == "SR2000" and args.stage == "SR2000":
            inputs = [*inputs, "basis"]
            files = dict(files, predictions="predictions.json")
        if stage == "SR8100" and args.top_n is not None:
            files = dict(predictions="predictions.json")
        if stage == "SR2000":
            keys = [k for k in paths if k.startswith("feature_")]
            if keys:
                inputs = [*keys, *inputs[1:]]
                if not paths["basis"].is_file() and not getattr(args, "input_basis", None):
                    inputs = [k for k in inputs if k != "basis"]
                    files.pop("predictions", None)
        record["inputs"] = [info(paths[k]) for k in inputs]
        paths.update({k: directory / v for k, v in files.items()})
        context = directory / "context.json"
        context.write_text(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    record.update(run(args, paths, meta))
    if stage in STAGES:
        record["outputs"] = [info(paths[k]) for k in files] + [info(context)]
    record.update(
        end=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter() - start
    )
    pending = directory / "metadata.json.tmp"
    pending.write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8"
    )
    pending.replace(meta)


def configure_gpu(limit: int) -> None:
    """モデル作成前に、先頭 GPU の TensorFlow 用メモリ上限を設定する。"""
    import tensorflow as tf

    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        print("GPU がないため GPU メモリ上限を適用しません", flush=True)
        return
    tf.config.set_logical_device_configuration(
        devices[0], [tf.config.LogicalDeviceConfiguration(memory_limit=limit)]
    )
    print(f"TensorFlow GPU:0 メモリ上限 {limit} MiB", flush=True)


def main(stage: str, run: Stage, argv: list[str] | None = None) -> None:
    """指定工程に必要な引数と前工程のパスを解決する。"""
    parser = argparse.ArgumentParser(description=stage)
    parser.add_argument("--output-directory", type=Path, default=ROOT / "_data")
    parser.add_argument("--input-context-file", type=Path)
    if stage in ("SR2000", "SR8000", "SR8100"):
        parser.add_argument("--gpu-memory-mib", type=int, help="GPU メモリ上限（MiB）")
    if stage in ("SR1000", "SR8000"):
        parser.add_argument("--vocab-size", type=int, default=4096)
    if stage in ("SR1100", "SR8000"):
        from libs.features import add_feature_options

        add_feature_options(parser)
    if stage in ("SR2000", "SR8000"):
        from libs.model import add_training_options

        add_training_options(parser)
    if stage == "SR2000":
        parser.add_argument("--feature", type=Path, action="append",
                            help="入力列の順に繰り返し指定する .npy / .npz")
        parser.add_argument("--input-basis", type=Path)
        parser.add_argument("--prompt", default="当連結会計年度における")
    if stage == "SR8100":
        from libs.model import add_generation_options, add_top_n_option

        add_generation_options(parser)
        add_top_n_option(parser)
        parser.add_argument(
            "--prompt", required=True, help="生成の開始文（上限は --max-tokens）"
        )
    inputs = ["db"] if stage == "SR8000" else STAGES[stage][0]
    for key in inputs:
        parser.add_argument("--input-" + key, type=Path)
    args = parser.parse_args(argv)
    args.stage = stage
    base = args.output_directory.resolve()
    args.output_directory = base
    if hasattr(args, "gpu_memory_mib"):
        preset = base / "gpu_memory_mib"
        if args.gpu_memory_mib is None and preset.is_file():
            args.gpu_memory_mib = int(preset.read_text().strip())
        if args.gpu_memory_mib is not None:
            if args.gpu_memory_mib <= 0:
                parser.error("--gpu-memory-mib は正の整数で指定してください")
            configure_gpu(args.gpu_memory_mib)
    paths = {"db": ROOT.parent / "_data/impl_preprocessing/texts.sqlite3"}
    if getattr(args, "resume", False):
        saved = json.loads((base / "SR2000/context.json").read_text())
        paths = {k: Path(v) for k, v in saved.items() if k != "predictions"}
    else:
        previous = None
        if stage != "SR8000":
            for name, (_, files) in STAGES.items():
                if name == stage:
                    break
                paths.update({k: base / name / v for k, v in files.items()})
                previous = base / name / "context.json"
        context = args.input_context_file
        if context is None and previous and previous.is_file():
            context = previous
        if context:
            saved = json.loads(context.read_text())
            paths.update({k: Path(saved[k]) for k in paths if k in saved})
        for key in paths:
            override = getattr(args, "input_" + key, None)
            if override:
                paths[key] = override.resolve()
    if stage == "SR2000" and args.feature:
        if args.resume or args.input_x:
            parser.error("--feature は --resume、--input-x と併用できません")
        paths.pop("x", None)
        paths.update({f"feature_{i}": p.resolve() for i, p in enumerate(args.feature)})
    execute(stage, run, args, paths)
