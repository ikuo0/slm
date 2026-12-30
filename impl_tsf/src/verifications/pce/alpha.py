"""Compare frequency exponents using the previous SD search inputs."""
from tbe import DEST, OUT, VOCAB, experiment, sphere, write
from evaluate import read, evaluate
from difflib import SequenceMatcher
from statistics import mean, median
import numpy as np

ROOT = OUT / "alpha_sd"
ALPHAS = dict(zip(("A00","A01","A02","A03","A04","A05","A06"),
                  (-0.5, 0, 0.25, 0.5, 0.75, 1, 1.5)))
CONTROLS = {"A00":"T09", "A01":"T05", "A03":"T08"}


def variants(n, freq, ids, offsets, folder):
    unit = sphere(n)
    for method, alpha in ALPHAS.items():
        radius = (freq + 1.) ** (alpha / 3)
        yield method, unit * (radius / radius.max())[:, None]


def verify(name):
    folder = ROOT/name
    prior = DEST/name
    for method, ref in CONTROLS.items():
        np.testing.assert_array_equal(np.load(folder/f"{method}.table.npy"),
                                      np.load(prior/f"{ref}.table.npy"))
    for file, count in (("top10.csv",10),("review9.csv",9)):
        rows, prev = read(folder/file), read(prior/file)
        assert len(rows) == 70*count
        for method, ref in CONTROLS.items():
            def extract(data, code):
                return [{k:v for k,v in r.items() if k!="method"}
                        for r in data if r["method"]==code]
            assert extract(rows,method)==extract(prev,ref), (name,file,method)
    summary = read(folder/"summary.csv")
    assert len(summary)==70 and all(r["self_rank"]=="1" and float(r["self_score"])==1
                                    for r in summary)
    for s in summary:
        candidates = [r for r in rows if (r["method"],r["sample"])==(s["method"],s["sample"])]
        assert len(candidates)==9 and all(r["identical"]==r["overlap"]=="0" for r in candidates)
        s["similarity"] = mean(SequenceMatcher(None,r["query"],r["match"]).ratio()
                               for r in candidates)
    write(folder/"similarity.csv",summary)
    evaluate(folder,"A03")
    return summary


def summarize():
    rows = [r for name in VOCAB for r in verify(name)]
    data = {m:{r["sample"]:r["similarity"] for r in rows if r["method"]==m}
            for m in ALPHAS}
    lines = ["# PCE(2,2)-SD　初期値の頻度係数比較", "",
             "各条件20検索。自己を含む140検索で自己1位・類似度1.0。A00・A01・A03 の特徴表と両ランキングは T09・T05・T08 と一致。", "",
             "重複除外後の上位9件に対する文字列類似度。勝敗と差の中央値は同じ検索文の A03 が基準。", "",
             "|ID|α|chABSA|livedoor|前方|両辺|全体|勝/同/負|差の中央値|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, values in data.items():
        assert len(values)==20
        diffs = [round(x-data["A03"][k],12) for k,x in values.items()]
        scores = [mean(x for k,x in values.items() if k.startswith(n)) for n in VOCAB]
        scores += [mean(r["similarity"] for r in rows if r["method"]==m and r["group"]==g)
                   for g in ("前方","両辺")]
        scores.append(mean(values.values()))
        lines.append(f"|{m}|{ALPHAS[m]}|"+"|".join(f"{s:.4f}" for s in scores)
                     +f"|{sum(d>0 for d in diffs)}/{diffs.count(0)}/{sum(d<0 for d in diffs)}|{median(diffs):+.4f}|")
    write(ROOT/"paired.csv",[dict(sample=k,**{m:data[m][k] for m in data}) for k in data["A03"]])
    lines.extend(["","[検索文ごとの得点](paired.csv)"])
    for n in VOCAB:
        lines.extend(["",f"## {n}","",f"[TOP10]({n}/top10.md) ／ [重複除外後]({n}/review9.csv) ／ [頻度別ノルム]({n}/norms.csv)"])
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    for name in VOCAB:
        experiment(name, ROOT, variants)
    summarize()
