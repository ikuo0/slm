from difflib import SequenceMatcher
from statistics import mean
from collections import defaultdict

from evaluate import read, evaluate
from tbe import DEST, OUT, VOCAB, write

NAMES = ["均等格子","符号付き平方根","符号付き二乗","三乗","フィボナッチ球面",
         "頻度順の体積配分","頻度逆順の体積配分","頻出語を外側に配置","希少語を外側に配置","共起反発"]


def summarize():
    result = defaultdict(dict)
    lines = ["# TBE 初期値比較　PCE(2,2)-SD 固定", "",
             "両コーパス各10件、全10方式。自己・同一ID列・検索元と重なる窓を除く上位9件と原文の文字列類似度を SequenceMatcher.ratio で計算した。方式ごとに180候補を等しく平均した値で、意味や予測精度の評価は含まない。", ""]
    for name in VOCAB:
        folder = DEST/name
        evaluate(folder,"T01")
        summary = read(folder/"summary.csv")
        raw = read(folder/"top10.csv")
        review = read(folder/"review9.csv")
        assert len(summary)==100 and len(raw)==1000 and len(review)==900
        assert all(r["self_rank"]=="1" and float(r["self_score"])==1 for r in summary)
        assert all(r["self"]==r["identical"]==r["overlap"]=="0" for r in review)
        for file, rows in [("top10.csv",raw),("review9.csv",review)]:
            prev = read(OUT/name/file)
            def extract(data, method):
                return [{k:v for k,v in row.items() if k!="method"} for row in data if row["method"]==method]
            assert extract(rows,"T01")==extract(prev,"TBE3-PCE(2,2)-SD")
        energy=read(folder/"repulsion.csv")
        lines.extend([f"## {name}", "",
            f"[TOP10]({name}/top10.md) ／ [重複除外後]({name}/review9.csv) ／ [頻度帯別ノルムと最近傍距離]({name}/norms.csv) ／ [自己一致]({name}/summary.csv) ／ [採点用]({name}/blind.csv)", "",
            f"自己1位・類似度1.0 が100/100件。異なる列の自己との同点は計{sum(int(r['other_ties']) for r in summary)}件。T01 の両ランキングは前回と一致。T10 は {energy[0]['pairs']} 組で反発エネルギーが {float(energy[0]['energy']):.0f} から {float(energy[-1]['energy']):.0f} に変化。", ""])
        per_sample=[]
        for s in summary:
            scores=[SequenceMatcher(None,r["query"],r["match"]).ratio() for r in review
                    if (r["sample"],r["method"])==(s["sample"],s["method"])]
            assert len(scores)==9
            result[s["method"]][s["sample"]]=mean(scores)
            per_sample.append(dict(**s,similarity=mean(scores)))
        write(folder/"similarity.csv",per_sample)
    lines.extend(["## 各方式の平均", "", "勝・同・負は各サンプルの9件平均を T01 と比較した件数。前方・両辺は両コーパスを合算。","","|方式|chABSA|livedoor|前方|両辺|全体|勝/同/負|","|---|---:|---:|---:|---:|---:|---:|"])
    for method,values in sorted(result.items()):
        diffs=[round(v-result["T01"][k],10) for k,v in values.items()]
        scores=[mean(v for k,v in values.items() if k.startswith(n)) for n in VOCAB]
        scores += [mean(v for k,v in values.items() if (int(k[-2:])<=5)==prefix) for prefix in (True,False)]
        scores.append(mean(values.values()))
        lines.append(f"|{method} {NAMES[int(method[1:])-1]}|"+"|".join(f"{v:.4f}" for v in scores)+
                     f"|{sum(d>0 for d in diffs)}/{diffs.count(0)}/{sum(d<0 for d in diffs)}|")
    (DEST/"report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    summarize()
