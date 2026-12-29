"""Create independent memory-mapped arrays for the two DWBoW ranges."""
import json
import shutil
import sqlite3
from contextlib import closing

import numpy as np

WINDOW = 32
SPLITS = ("train", "val", "test")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tokenize(db, root, shared=None, *, all_documents=False):
    import sentencepiece as sp

    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        rows = con.execute(
            "SELECT source_key, normalized FROM texts "
            "WHERE source_category='chabsa_data' ORDER BY id"
        )
        docs = {}
        for key, text in rows:
            if text and text.strip():
                if key in docs:
                    raise ValueError(f"重複した文書 ID: {key}")
                docs[key] = text.strip()
    if len(docs) < 3 or len(set(docs.values())) != len(docs):
        raise ValueError("文書数または重複を確認してください")

    model = root / "tokenizer.model"
    if shared:
        split = read(shared / "split.json")
        keys = [key for name in SPLITS for key in split[name]]
        if sorted(keys) != sorted(docs) or not all(split[n] for n in SPLITS):
            raise ValueError("既存の分割と DB の文書が一致しません")
        shutil.copyfile(shared / "tokenizer.model", model)
    else:
        keys = np.random.default_rng(42).permutation(list(docs)).tolist()
        size = max(1, round(len(keys) / 10))
        split = dict(train=keys[:-2*size], val=keys[-2*size:-size], test=keys[-size:])
        if all_documents:
            split = {"all": list(docs)}
            save(root / "texts.json", docs)
        with model.open("wb") as writer:
            sp.SentencePieceTrainer.train(
                sentence_iterator=(line for k in (docs if all_documents else split["train"]) for line in docs[k].splitlines()),
                model_writer=writer, vocab_size=4096, character_coverage=1.0,
                hard_vocab_limit=False, user_defined_symbols=["<n>"],
                shuffle_input_sentence=False, max_sentence_length=65536,
            )
    save(root / "split.json", split)
    codec = sp.SentencePieceProcessor(model_file=str(model))
    groups = {}
    for name in split:
        groups[name] = {
            key: codec.encode("<n>".join(docs[key].splitlines())) + [codec.eos_id()]
            for key in split[name]
        }
    return groups, len(codec), codec.bos_id(), codec.eos_id()


def examples(ids, vocab, bos, *, start=0):
    """ids includes the final EOS, but no BOS padding. Each prefix excludes its target."""
    tokens = np.asarray(ids, dtype=np.int32)
    recent_w = 1.0 / (1 + np.arange(WINDOW))
    old_w = 0.02 + 0.98 / (1 + np.arange(len(tokens)) / WINDOW) ** 2
    padded = np.concatenate((np.full(WINDOW, bos, dtype=np.int32), tokens))
    for i in range(start, len(tokens)):
        target = tokens[i]
        recent = padded[i:i + WINDOW][::-1]
        old = tokens[:max(0, i - WINDOW)][::-1]
        yield (np.bincount(recent, weights=recent_w, minlength=vocab),
               np.bincount(old, weights=old_w[:len(old)], minlength=vocab), target)


def write_split(folder, documents, vocab, bos, dtype):
    folder.mkdir()
    n = sum(map(len, documents.values()))
    def array(name, kind, shape):
        return np.lib.format.open_memmap(folder / (name + ".npy"), "w+", kind, shape)

    recent = array("recent", dtype, (n, vocab))
    history = array("history", dtype, (n, vocab))
    targets = array("targets", "int32", (n,))
    offsets = {}
    i = 0
    for key, ids in documents.items():
        offsets[key] = [i, i + len(ids)]
        for a, b, y in examples(ids, vocab, bos):
            recent[i], history[i], targets[i] = a, b, y
            i += 1
    for data in (recent, history, targets):
        data.flush()
    save(folder / "offsets.json", offsets)
    return dict(documents=len(documents), samples=n)


def prepare(db, root, shared=None, dtype="float16", *, all_documents=False):
    root.mkdir(parents=True, exist_ok=False)
    groups, vocab, bos, eos = tokenize(db, root, shared, all_documents=all_documents)
    total = sum(len(ids) for group in groups.values() for ids in group.values())
    required = total * (2 * vocab * np.dtype(dtype).itemsize + 4)
    if required + 128 * 1024**2 > shutil.disk_usage(root).free:
        raise OSError(f"特徴量だけで {required:,} bytes 必要です。別の --data を指定してください")
    stats = {name: write_split(root / name, docs, vocab, bos, dtype)
             for name, docs in groups.items()}
    save(root / "metadata.json", dict(
        db=str(db.resolve()), shared=str(shared.resolve()) if shared else None,
        vocab=vocab, bos=bos, eos=eos, dtype=dtype, stride=1, window=WINDOW,
        recent="1/d", history="0.02+0.98/(1+(d-33)/32)^2", splits=stats,
    ))
