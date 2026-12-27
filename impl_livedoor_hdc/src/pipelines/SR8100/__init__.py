"""保存モデルからプロンプトの続きを生成する。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from libs import model


def run(args: Namespace, paths: dict[str, Path], metadata: Path) -> dict:
    if args.top_n is not None:
        result = model.predict(
            paths["model"],
            paths["sp"],
            paths["basis"],
            paths["predictions"],
            args.prompt,
            top_n=args.top_n,
        )
        for rank, candidate in enumerate(result["top"], 1):
            print(f"{rank:>3}  {candidate['piece']}  {candidate['probability']:.6%}")
        return {"stats": {"top_n": len(result["top"])}, "prediction": result}

    stats = model.generate(
        paths["model"],
        paths["sp"],
        paths["basis"],
        paths["text"],
        args.prompt,
        num_sample=args.num_sample,
        prob_power=args.prob_power,
        seed=args.seed,
        max_tokens=args.max_tokens,
    )
    print(paths["text"].read_text(encoding="utf8"))
    return {"stats": stats}
