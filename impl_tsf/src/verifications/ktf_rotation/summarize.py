"""Render local result tables with links to the underlying examples."""
from common import ROOT,DF,BASE,METHODS,NORMS,MODES,SPLITS,read,plan,write_csv


def report():
    rows=read(ROOT/"summary.csv")
    assert len(rows)==336 and {r["condition"] for r in rows}=={r["condition"] for r in plan()}
    by={(r["mode"],r["split"],r["method"],r["norm"]):r for r in rows}
    lines=["# KTF ローテーション試験　1,152次元","",
           "livedoor 7,367記事。各条件で全記事を検索。PCE は元の9成分、Unit はトークンごとに L2 正規化。いずれも128枠を連結してコサイン類似度で検索した。","",
           "[336条件の数値](summary.csv) ／ [配置と更新](stability.csv) ／ [二値照合](binary_control.csv) ／ [条件一覧](conditions.csv)","",
           "## V04 Clean　前半から後半を検索","",
           "|方式|MRR|Top1|Top5|Top10|中央値|","|---|---:|---:|---:|---:|---:|"]
    prior=read(DF/"summary.csv")+read(BASE/"df_02/summary.csv")
    baseline=[r for r in prior if r["mode"]=="Clean" and r["split"]=="V04" and r["method"] in ("DF01","DF02","DF28")]
    selected=sorted([r for r in rows if r["mode"]=="Clean" and r["split"]=="V04"],key=lambda r:-float(r["mrr"]))
    for r in baseline+selected:
        m=r["method"]
        label={"DF01":"BoW","DF02":"TF-IDF","DF28":"Soft 128＋IDF"}.get(m)
        if not label:
            label=f"[{m} {r['norm']}](Clean/V04/{m}_{r['norm']}/top10.md)"
        lines.append(f"|{label}|{float(r['mrr']):.5f}|"+"|".join(f"{float(r[k]):.2%}" for k in ("top1","top5","top10"))+f"|{float(r['median_rank']):,.0f}|")
    lines+=["","## 配置と更新　Clean","","前後半で共通の保持 ID のうち、同じ位置にも現れる ID の比率を全記事通算で求めた。更新は1記事につきランダムな位置で1回測定。","",
            "|方式|共通ID平均|同じ位置の共通ID平均|同じ位置の割合|変更枠平均|変更枠P95|","|---|---:|---:|---:|---:|---:|"]
    for r in read(ROOT/"stability.csv"):
        if r["mode"]=="Clean":
            lines.append(f"|{r['method']}|{float(r['common_ids']):.2f}|{float(r['aligned_ids']):.2f}|{float(r['alignment']):.2%}|{float(r['changed_mean']):.2f}|{float(r['changed_p95']):.0f}|")
    lines+=["","## 補助試験　同じ語を語彙 ID の有無で照合","","V04 Clean の選定語を語彙次元の二値ベクトルで比較した。PCE とスロット位置を同時に外したため、圧縮版の順位には含めない。",""]
    for r in read(ROOT/"binary_control.csv"):
        lines.append(f"- {r['method']}　MRR {float(r['mrr']):.5f}、Top10 {float(r['top10']):.2%}")
    for mode in MODES:
        lines+=["",f"## {mode}　全条件の MRR","","得点から上位10件の抜粋を開ける。V01 は自己一致、V02 は前半から全文、V03 はランダム半分から全文、V04〜06 は前方50%・25%・75%から残りの区間。","",
                "|方式|V01|V02|V03|V04|V05|V06|","|---|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS:
            for norm in NORMS:
                cells=[]
                for v in SPLITS:
                    r=by[mode,v,m,norm]
                    cells.append(f"[{float(r['mrr']):.5f}]({mode}/{v}/{m}_{norm}/top10.md)")
                lines.append(f"|{m} {norm}|"+"|".join(cells)+"|")
    lines+=["",f"無効ペアは延べ {sum(int(r['invalid']) for r in rows)} 件。V01 で同点のため自己が2位以下になった例は延べ {sum(int(r['tie_lost']) for r in rows if r['split']=='V01'):,} 件。処理時間の build_s は保存済み ID のベクトル展開部分。"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report()
