"""Run all 84 DF conditions and save article-level rankings."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import sentencepiece as sp
from engine import METHODS, SPLITS, sections, features, search, metrics, size
from prepare import SRC, OUT, MODES, prepare, write_csv


def load(path):
    with np.load(path) as arrays:
        return dict(arrays)


def preview(tok, ids):
    text = tok.decode(ids[:80].tolist()).replace("\n","↵").replace("|","｜")
    return text + ("…" if len(ids)>80 else "")


def save(folder, keys, results, samples, qs, ds):
    folder.mkdir(parents=True,exist_ok=True)
    tok = sp.SentencePieceProcessor(model_file=str(SRC/"tokenizer.model"))
    lines = ["# "+" / ".join(folder.parts[-3:]),"",
             "各抜粋は対象区間の先頭80トークンまで。↵ は改行。",""]
    rows = []
    for i,r in enumerate(results):
        row = dict(article=keys[i],**{k:v for k,v in r.items() if k!="top"})
        for pos,(j,score) in enumerate(r["top"],1):
            row[f"id{pos}"] = keys[j]
            row[f"score{pos}"] = score
        rows.append(row)
        if i not in samples:
            continue
        lines.extend([f"## {keys[i]}　正解 {r['rank']} 位","",
                      "検索キー　"+preview(tok,qs[i]),"",
                      "正解区間　"+preview(tok,ds[i]),"",
                      "|順位|正解|類似度|記事ID|候補区間|","|---:|---|---:|---|---|"])
        for pos,(j,score) in enumerate(r["top"],1):
            value = "無効" if score is None else f"{score:.6f}"
            lines.append(f"|{pos}|{'○' if i==j else ''}|{value}|{keys[j]}|{preview(tok,ds[j])}|")
        lines.append("")
    write_csv(folder/"ranks.csv",rows)
    (folder/"top10.md").write_text("\n".join(lines))


def trial(job):
    mode,split,method = job
    config = json.loads((OUT/"config.json").read_text())
    keys = json.loads((OUT/"splits/keys.json").read_text())
    corpus = load(OUT/"splits"/f"{mode}.npz")
    model = dict(pce=np.load(SRC/"A05.table.npy").astype(float),
                 idf=np.load(OUT/"models/idf.npy"))
    for k in (8,16):
        model[k] = load(OUT/f"models/k{k}.npz")
    left,right = SPLITS[split]
    qs = sections(corpus,left)
    ds = qs if left==right else sections(corpus,right)
    start = perf_counter()
    q = features(qs,method,model)
    d = q if left==right else features(ds,method,model)
    built = perf_counter()
    results = list(search(q,d,keys))
    end = perf_counter()
    folder = OUT/mode/split/method
    save(folder,keys,results,config["samples"],qs,ds)
    if split=="V01" and any(r["score"] is not None and
                            (abs(r["score"]-1)>1e-5 or r["higher"]) for r in results):
        raise ValueError(f"Self check failed: {job}")
    row = dict(condition="-".join(job),mode=mode,split=split,method=method,
               n=len(results),dim=q.shape[1],**metrics(results),
               build_s=built-start,search_s=end-built,query_bytes=size(q),candidate_bytes=size(d),
               total_bytes=size(q)+(0 if q is d else size(d)))
    print(row["condition"],round(row["mrr"],5),flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse",action="store_true",help="Reuse prepared splits and models")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    if not args.reuse:
        prepare()
    config = json.loads((OUT/"config.json").read_text())
    config.update(workers=args.workers,blas_threads=1,block=256)
    (OUT/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(trial,product(MODES,SPLITS,METHODS)))
    write_csv(OUT/"summary.csv",rows)
    from report import report
    report()


if __name__=="__main__":
    main()
