"""SQLite の正規化済み本文から SentencePiece の語彙サイズを探索する。"""

import argparse
from collections import Counter
from contextlib import closing
import json
import logging
import math
from pathlib import Path
import sqlite3
import time

import sentencepiece as sp

SYMBOLS = ["<s>", "</s>", "<n>"]


def candidates(start, end, exponent):
    """Phase 2 と同じく、丸める前の値を累乗し、上限を超えた最初の候補も試す。"""
    value = float(start)
    while True:
        size = round(value)
        yield size
        if size > end:
            return
        value **= exponent
        if round(value) <= size:
            value = float(size + 1)


def corpus(path, category):
    lines = []
    documents = 0
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for (text,) in db.execute(
            "SELECT normalized FROM texts WHERE source_category=? ORDER BY id",
            (category,),
        ):
            body = [line for line in (text or "").splitlines() if line.strip()]
            if body:
                documents += 1
                lines.extend(("<s>" + "<n>\n".join(body) + "</s>").split("\n"))
    if not lines:
        raise ValueError(f"{category} の正規化済み本文がありません")
    chars = sum(
        len(s.replace("<s>", "").replace("</s>", "").replace("<n>", "")) for s in lines
    )
    return lines, dict(documents=documents, lines=len(lines), chars=chars)


def evaluate(codec, lines, chars):
    counts = Counter()
    for i in range(0, len(lines), 2048):
        for ids in codec.encode(lines[i : i + 2048], num_threads=4):
            counts.update(ids)
    total = sum(counts.values())
    content = total - sum(counts[codec.piece_to_id(s)] for s in SYMBOLS)
    length = chars / content if content else 0
    frequent = sum(n >= 2 for n in counts.values()) / len(codec)
    entropy = -sum(n / total * math.log(n / total) for n in counts.values())
    unk = counts[codec.unk_id()] / total
    scores = dict(
        length_score=math.exp(-((length - 2.2) ** 2) / (2 * 0.8**2)),
        active_score=frequent,
        entropy_score=min(1.0, entropy / math.log(len(codec))),
        unk_penalty=max(0, 1 - 5 * unk),
    )
    return dict(
        actual_vocab_size=len(codec),
        num_tokens=total,
        num_content_tokens=content,
        chars_per_token=length,
        unk_ratio=unk,
        score_breakdown=scores,
        appropriateness_score=round(math.prod(scores.values()), 6),
    )


def search(args):
    lines, stats = corpus(args.input_sqlite_file, args.source_category)
    logging.info("%s %s", args.source_category, stats)
    trials = []
    result = dict(
        parameters=vars(args),
        corpus=stats,
        trials=trials,
        skipped_trials=[],
        selected_vocab_size=None,
        status="running",
    )
    output = args.output_json_file

    def save():
        tmp = output.with_name(output.name + ".tmp")
        tmp.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        tmp.replace(output)

    for size in candidates(
        args.vocab_size_start, args.vocab_size_end, args.vocab_size_exponent
    ):
        folder = args.models_dir / f"vocab{size}"
        folder.mkdir(parents=True, exist_ok=True)
        logging.info("語彙数 %d 学習開始", size)
        start = time.monotonic()
        try:
            sp.SentencePieceTrainer.train(
                sentence_iterator=iter(lines),
                model_prefix=str(folder / "sp"),
                model_type="unigram",
                vocab_size=size,
                character_coverage=args.character_coverage,
                bos_id=-1,
                eos_id=-1,
                user_defined_symbols=SYMBOLS,
                minloglevel=2,
            )
        except RuntimeError as error:
            reason = str(error)
            if (
                "smaller than required_chars" not in reason
                and "Vocabulary size too high" not in reason
            ):
                raise
            logging.warning("%d %s", size, reason)
            result["skipped_trials"].append(dict(vocab_size=size, reason=reason))
            save()
            if "Vocabulary size too high" in reason:
                break
            continue
        model = folder / "sp.model"
        metrics = evaluate(
            sp.SentencePieceProcessor(model_file=str(model)), lines, stats["chars"]
        )
        trial = dict(
            vocab_size=size,
            model_file=str(model),
            vocab_file=str(folder / "sp.vocab"),
            elapsed_seconds=round(time.monotonic() - start, 3),
            **metrics,
        )
        trials.append(trial)
        best = max(trials, key=lambda t: t["appropriateness_score"])
        result.update(selected_vocab_size=best["vocab_size"], selected_trial=best)
        logging.info(
            "語彙数 %d 指数 %.6f 現在の最適値 %d",
            size,
            trial["appropriateness_score"],
            best["vocab_size"],
        )
        save()
    result["status"] = "completed" if trials else "failed"
    save()
    if not trials:
        raise ValueError("学習可能な候補がありません。語彙数の範囲を変更してください")
    logging.info("選定語彙数 %d", result["selected_vocab_size"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in (
        "input-sqlite-file",
        "output-json-file",
        "output-log-file",
        "models-dir",
    ):
        parser.add_argument(
            "--" + option, type=lambda s: Path(s).resolve(), required=True
        )
    parser.add_argument("--source-category", default="livedoor")
    parser.add_argument("--vocab-size-start", type=int, default=1500)
    parser.add_argument("--vocab-size-end", type=int, default=8000)
    parser.add_argument("--vocab-size-exponent", type=float, default=1.03)
    parser.add_argument("--character-coverage", type=float, default=0.9995)
    args = parser.parse_args()
    if not 1 <= args.vocab_size_start <= args.vocab_size_end:
        parser.error("1 <= start <= end を指定してください")
    if not math.isfinite(args.vocab_size_exponent) or args.vocab_size_exponent <= 1:
        parser.error("指数には1より大きい有限値を指定してください")
    if not 0.98 <= args.character_coverage <= 1:
        parser.error("文字カバレッジは0.98以上1以下です")
    if len({args.input_sqlite_file, args.output_json_file, args.output_log_file}) != 3:
        parser.error("入力、JSON、ログには別々のファイルを指定してください")
    for path in (args.output_json_file, args.output_log_file):
        path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(args.output_log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    try:
        search(args)
    except Exception:
        logging.exception("探索失敗")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
