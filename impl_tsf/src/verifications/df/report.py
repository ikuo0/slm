"""Generate the comparison tables from saved per-condition metrics."""
import csv
import json
from statistics import mean, median
from prepare import OUT, MODES
from engine import METHODS, SPLITS


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def report():
    config = json.loads((OUT/"config.json").read_text())
    rows = read(OUT/"summary.csv")
    by = {(r["mode"],r["split"],r["method"]):r for r in rows}
    assert len(by)==len(rows)==84
    n = config["n"]
    def metric(mode,v,m,col="mrr"):
        return float(by[mode,v,m][col])
    lines = ["# 文書特徴の検索試験　livedoor","",
             f"共通集合 {n:,} 記事、除外 {config['total']-n} 件。各検索で {n:,} 候補を全件比較した。"
             f"無効な正解ペアは全条件で延べ {sum(int(r['invalid']) for r in rows)} 件。","",
             "[全84条件の集計](summary.csv) ／ [記事別の前処理](documents.csv) ／ [実行条件](config.json)","",
             f"ランダム順位の MRR は {sum(1/i for i in range(1,n+1))/n:.6f}、"
             + "、".join(f"Top{k} は {k/n:.4%}" for k in (1,5,10))+"。",""]
    for v,title in zip(("V04","V02","V03","V05","V06","V01"),
                       ("前半から後半","前半から全文","ランダム半分から全文",
                        "前方25%から残り75%","前方75%から残り25%","全文から全文")):
        lines.extend([f"## {v}　{title}","","方式名から上位10件の抜粋を開ける。差は Clean − Raw。","",
                      "|方式|次元|Clean MRR|Raw MRR|差|Clean Top1|Top5|Top10|順位中央値|Raw 抜粋|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for m in sorted(METHODS,key=lambda m:-metric("Clean",v,m)):
            a,b=metric("Clean",v,m),metric("Raw",v,m)
            r=by["Clean",v,m]
            link=f"{v}/{m}/top10.md"
            lines.append(f"|[{m} {METHODS[m]}](Clean/{link})|{r['dim']}|{a:.5f}|{b:.5f}|{a-b:+.5f}|"
                         +"|".join(f"{float(r[k]):.2%}" for k in ("top1","top5","top10"))
                         +f"|{r['median_rank']}|[Raw](Raw/{link})|")
        lines.append("")
    lines.extend(["## 計算負荷","","各方式12条件の所要時間中央値。並列実行中の経過秒で、ファイル入出力と中心学習を除く。"
                  "容量は Clean V04 の検索キーと候補を合わせた配列実容量。BoW 系は CSR、他は密配列。","",
                  "|方式|特徴作成 秒|検索 秒|配列 MiB|","|---|---:|---:|---:|"])
    for m,label in METHODS.items():
        timings=[median(float(r[k]) for r in rows if r["method"]==m) for k in ("build_s","search_s")]
        lines.append(f"|{label}|{timings[0]:.3f}|{timings[1]:.3f}|{metric('Clean','V04',m,'total_bytes')/2**20:.2f}|")
    lines.extend(["","## クラスタと前処理",""])
    for model in config["models"]:
        lines.append(f"- K={model['k']} の所属語数は {min(model['sizes'])}〜{max(model['sizes'])}。"
                     f"Soft の減衰幅 {model['delta']:.5f}、重み合計の中央値 {model['weight_sum']['median']:.3f}、"
                     f"P95 {model['weight_sum']['p95']:.3f}、最大 {model['weight_sum']['max']:.3f}。")
    for mode in MODES:
        c=config["corpora"][mode]
        lines.append(f"- {mode} は {c['tokens']:,} トークン、未知語率 {c['unknown_rate']:.3%}、"
                     f"重複を除くと減る記事数 {c['duplicates']}。")
    lines.extend(["","V01 は正解優先の並べ替えをせず、同点を記事ID順にした。"
                  f"同点で自己が2位以下になった件数は延べ {sum(int(r['tie_lost']) for r in rows if r['split']=='V01')} 件。",
                  "Raw と Clean は同じ特徴表・中心・IDF を使用。本文の長さが変わるため分割位置も変わる。"
                  "今回は同一コーパス内の識別を評価した。次トークン予測精度は別途確認する。",""])
    (OUT/"report.md").write_text("\n".join(lines))


if __name__=="__main__":
    report()
