"""Build aligned Raw/Clean splits and shared spherical cluster models."""
import csv
import hashlib
import json
import platform
import re
import unicodedata
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sentencepiece as sp

BASE = Path(__file__).resolve().parents[4] / "_data/impl_tsf/verifications"
SRC = BASE / "alpha_sd/livedoor"
OUT = BASE / "df"
HEADER = r"[■●◆【<〈＜]*(関連記事|関連リンク|関連情報|関連ニュース|外部リンク)[】>〉＞:]*"
URL = r"https?://[^\s　]+"
ADS = ["[PR]", "【PR】", "[広告]", "【広告】"]
MODES = ("Raw", "Clean")
SEED = 42


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def clean(text):
    lines = text.splitlines()
    kept, heading, urls = [], "", 0
    for line in lines:
        match = "".join(unicodedata.normalize("NFKC", line).split())
        if kept and re.fullmatch(HEADER, match):
            heading = line
            break
        if kept and match in ADS:
            continue
        body, count = re.subn(URL, "", line)
        urls += count
        if body.strip():
            kept.append(body.strip())
    return "\n".join(kept), dict(heading=heading, removed_lines=len(lines)-len(kept), urls=urls)


def split_positions(n, rng):
    return (n//4, n//2, 3*n//4), np.sort(rng.choice(n, n//2, replace=False))


def save_split(mode, docs):
    rng = np.random.default_rng(SEED)
    cuts, chosen = zip(*(split_positions(len(x), rng) for x in docs))
    lengths = np.array(list(map(len, docs)))
    np.savez(OUT/"splits"/f"{mode}.npz", ids=np.concatenate(docs),
             offsets=np.r_[0, lengths.cumsum()], cuts=cuts,
             positions=np.concatenate(chosen).astype(np.int32),
             pos_offsets=np.r_[0, (lengths//2).cumsum()])


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(n) & (n > 0)):
        raise ValueError("Invalid direction")
    return x/n


def spherical(x, k):
    rng = np.random.default_rng(SEED)
    best = -np.inf
    for _ in range(10):
        centers = [x[rng.integers(len(x))]]
        dist = np.full(len(x), np.inf)
        for _ in range(1,k):
            dist = np.minimum(dist, ((x-centers[-1])**2).sum(1))
            centers.append(x[rng.choice(len(x), p=dist/dist.sum())])
        c = np.array(centers)
        prev = None
        for step in range(300):
            dots = x @ c.T
            labels = dots.argmax(1)
            if np.array_equal(prev, labels):
                break
            prev = labels
            sums = np.stack([np.bincount(labels, weights=v, minlength=k) for v in x.T], axis=1)
            empty = np.linalg.norm(sums,axis=1)==0
            if empty.any():
                sums[empty] = x[dots.max(1).argsort()[:empty.sum()]]
            c = unit(sums)
        score = (x @ c.T).max(1).sum()
        if score > best:
            best, result = score, (c, step+1)
    return result


def soft_weights(sim, seen):
    gaps = sim.max(1, keepdims=True)-sim
    second = np.partition(gaps[seen], 1, axis=1)[:,1]
    if not (second>0).any():
        raise ValueError("No positive margin")
    delta = np.median(second[second>0])
    return 10.**(-gaps/delta), float(delta)


def models(raw, pce, output=OUT, sizes=(8,16)):
    folder = output/"models"
    df = np.bincount(np.concatenate([np.unique(x) for x in raw]), minlength=len(pce))
    np.save(folder/"idf.npy", 1+np.log((1+len(raw))/(1+df)))
    seen = df>0
    directions = unit(pce)
    stats = []
    for k in sizes:
        start = perf_counter()
        c, steps = spherical(directions[seen], k)
        sim = directions @ c.T
        hard = sim.argmax(1).astype(np.uint8)
        soft, delta = soft_weights(sim, seen)
        np.savez(folder/f"k{k}.npz", centers=c, hard=hard, soft=soft, delta=delta)
        row = dict(k=k, delta=delta, steps=steps, seconds=perf_counter()-start,
                   n_seen=int(seen.sum()), sizes=np.bincount(hard[seen]).tolist(),
                   hard_bytes=hard.nbytes,soft_bytes=soft.nbytes)
        for label, vals in (("weight_sum",soft[seen].sum(1)),
                            ("second_weight",np.sort(soft[seen],axis=1)[:,-2])):
            row[label] = dict(zip(("min","median","p95","max"), np.quantile(vals,[0,.5,.95,1]).tolist()))
        stats.append(row)
        print(row,flush=True)
    return stats


def eligible(raw, cleaned):
    return min(len(raw),len(cleaned))>=4


def prepare():
    for sub in ("models","splits"):
        (OUT/sub).mkdir(parents=True,exist_ok=True)
    docs = json.loads((SRC/"documents.json").read_text())
    ids = np.load(SRC/"ids.npy")
    offsets = np.load(SRC/"offsets.npy")
    assert len(offsets)==len(docs)+1 and offsets[0]==0 and offsets[-1]==len(ids)
    raw = {key:ids[a:b] for key,a,b in zip(docs,offsets,offsets[1:])}
    keys = sorted(docs)
    cleaned, details = zip(*(clean(docs[key]) for key in keys))
    tok = sp.SentencePieceProcessor(model_file=str(SRC/"tokenizer.model"))
    encoded = tok.encode(list(cleaned),num_threads=6)
    chosen, pairs, rows = [], [], []
    for key, text, tokens, info in zip(keys,cleaned,encoded,details):
        x, y = raw[key], np.asarray(tokens,dtype=np.int32)
        keep = eligible(x,y)
        rows.append(dict(document=key,**info, raw_chars=len(docs[key]),clean_chars=len(text),
                         raw_tokens=len(x),clean_tokens=len(y),excluded="" if keep else "length<4"))
        if keep:
            chosen.append(key)
            pairs.append((x,y))
    write_csv(OUT/"documents.csv",rows)
    info = {}
    for mode, seqs in zip(MODES,zip(*pairs)):
        save_split(mode,seqs)
        flat = np.concatenate(seqs)
        info[mode] = dict(tokens=len(flat),unknown_rate=float(np.mean(flat==tok.unk_id())),
                          duplicates=len(seqs)-len({x.tobytes() for x in seqs}))
    (OUT/"splits/keys.json").write_text(json.dumps(chosen))
    pce = np.load(SRC/"A05.table.npy").astype(float)
    assert pce.shape==(len(tok),9)
    config = dict(n=len(chosen), total=len(keys), seed=SEED, source=str(SRC),
                  python=platform.python_version(),platform=platform.platform(),
                  numpy=np.__version__, scipy=scipy.__version__, sentencepiece=sp.__version__,
                  header=HEADER, url=URL, ads=ADS, normalization="NFKC on matching lines only",
                  sha256={f:hashlib.sha256((SRC/f).read_bytes()).hexdigest() for f in
                          ("ids.npy","offsets.npy","documents.json","tokenizer.model","A05.table.npy")},
                  samples=np.random.default_rng(SEED).choice(len(chosen),10,replace=False).tolist(),
                  corpora=info,models=models([x for x,y in pairs],pce))
    (OUT/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2))


if __name__=="__main__":
    prepare()
