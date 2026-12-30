"""Summarize the matched R02/R08/R09 comparisons."""
from mix import ROOT,OUT,DF,MODES,SPLITS,NORMS,read,write_csv


def report():
    original=read(ROOT/"summary.csv")
    rows=read(OUT/"summary.csv")
    assert len(rows)==24 and sum(int(r["invalid"]) for r in rows)==0
    by={r["condition"]:r for r in original+rows}
    lines=["# R09　TF-IDF 上位128語と固定ハッシュの組み合わせ","",
           "R08 で区間ごとに TF-IDF の高い異なる語を最大128語選び、R02 と同じハッシュで配置する。衝突時は TF-IDF が高い方、同点では ID が小さい方を残す。空き枠はゼロ。R02・R08・R09 はすべて128枠 × 9成分の1,152次元。","",
           "PCE は元の9成分、Unit は各語を単位長にした値。TF-IDF は選定時だけに使う。評価は livedoor 7,367記事の同一コーパス内検索。","",
           "## V04 Clean　前半から後半を探す","","|方式|MRR|Top1|Top5|Top10|順位中央値|","|---|---:|---:|---:|---:|---:|"]
    for name,r in [(r["method"],r) for r in read(DF/"summary.csv") if r["condition"] in ("Clean-V04-DF01","Clean-V04-DF02")]+[(m+" "+n,by[f"Clean-V04-{m}-{n}"]) for m in ("R08","R02","R09") for n in NORMS]:
        lines.append(f"|{dict(DF01='BoW',DF02='TF-IDF').get(name,name)}|{float(r['mrr']):.5f}|"
                     +"|".join(f"{float(r[k]):.2%}" for k in ("top1","top5","top10"))+f"|{float(r['median_rank']):,.0f}|")
    lines+=["","R09 Unit は R02 Unit から MRR が0.06247、Top10 が7.09ポイント上昇した。固定ハッシュで配置を揃えた上で、上位128語に含まれない語を除く効果が見られた。TF-IDF の検索性能には届かなかった。","",
            "R09 の各枠は R02 の勝者が全体の上位128語に入っていればそのまま残り、入っていなければ空になる。上位128語だけを明示的にハッシュした結果との一致を全区間で検証した。","",
            "|Clean 区間|上位選定語数|衝突で除外|R09 保持数|R02 保持数|","|---|---:|---:|---:|---:|"]
    for r in read(OUT/"occupancy.csv"):
        if r["mode"]=="Clean" and r["part"] in ("half","tail"):
            lines.append("|"+("前半" if r["part"]=="half" else "後半")+"|"+"|".join(f"{float(r[k]):.2f}" for k in ("selected","lost","kept","original"))+"|")
    comparisons=[]
    for mode in MODES:
        lines+=["",f"## {mode} の MRR","","V01 は自己一致、V02 は前半から全文、V03 はランダム半分から全文。V04〜06 は前方50%、25%、75%から残りの区間。","","|分割|正規化|R08|R02|R09|R09 − R02|","|---|---|---:|---:|---:|---:|"]
        for v in SPLITS:
            for norm in NORMS:
                a,b,c=[float(by[f"{mode}-{v}-{m}-{norm}"]["mrr"]) for m in ("R08","R02","R09")]
                lines.append(f"|{v}|{norm}|{a:.5f}|{b:.5f}|{c:.5f}|{c-b:+.5f}|")
                comparisons.append(dict(mode=mode,split=v,norm=norm,R08=a,R02=b,R09=c,delta=c-b))
    write_csv(OUT/"comparisons.csv",comparisons)
    (OUT/"report.md").write_text("\n".join(lines+["","## 上位候補",""]+
        [f"- [{r['condition']}]({r['mode']}/{r['split']}/R09_{r['norm']}/top10.md)" for r in rows])+"\n")
    return lines


if __name__=="__main__":
    report()
