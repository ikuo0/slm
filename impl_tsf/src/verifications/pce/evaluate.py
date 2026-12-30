"""Aggregate manual 0/1/2 labels without counting missing labels as zeros."""
import csv
from collections import defaultdict
from statistics import mean

from corpus import OUT, VOCAB


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["sample"], row["document"], row["start"], row["end"]


def evaluate(folder, baseline="TBE3"):
    points = {}
    for row in read(folder / "blind.csv"):
        if row["score"].strip():
            score = int(row["score"])
            if score not in (0, 1, 2):
                raise ValueError(key(row))
            points[key(row)] = score
    groups = defaultdict(list)
    for r in read(folder / "review9.csv"):
        groups[r["group"], r["method"], r["sample"]].append(points.get(key(r)))
    lines = ["|対象|方式|採点済み/全件|得点率|上位3件に2点|対基準 勝/同/負|", "|---|---|---:|---:|---:|---|"]
    for group in ("全体", "前方", "両辺"):
        for method in sorted({k[1] for k in groups}):
            pairs = [(v, groups[g,baseline,s]) for (g,m,s),v in groups.items()
                     if m == method and group in ("全体",g)]
            done = [(v,b) for v,b in pairs if len(v)==len(b)==9 and None not in v+b]
            result = "—|—|—"
            if done:
                score = mean(sum(v)/18 for v,b in done)
                hit = mean(2 in v[:3] for v,b in done)
                diff = [sum(v)-sum(b) for v,b in done]
                result = f"{score:.1%}|{hit:.1%}|{sum(d>0 for d in diff)}/{diff.count(0)}/{sum(d<0 for d in diff)}"
            lines.append(f"|{group}|{method}|{len(done)}/{len(pairs)}|{result}|")
    (folder / "evaluation.md").write_text(f"# 目視評価\n\n対象方式と {baseline} の両方で9件すべて採点済みのサンプルを集計。\n\n"+"\n".join(lines)+"\n")


def index(output):
    lines = ["# PCE 類似検索の結果", "",
             "各コーパスで前方5件、両辺5件を検索。TOP10には自己を含めた。重複を除く上位9件について、TBE3 と同じ文書・位置の候補が何件残るかを比較した。共通率は順位の変化や意味の近さを表さない。", ""]
    for name in VOCAB:
        folder = output / name
        if not (folder / "summary.csv").exists():
            continue
        summary = read(folder / "summary.csv")
        sets = defaultdict(set)
        for r in read(folder / "review9.csv"):
            sets[r["method"]].add(key(r))
        lines += [f"## {name}", "",
                  f"[TOP10]({name}/top10.md) ／ [集計]({name}/summary.csv) ／ [採点用]({name}/blind.csv) ／ [目視評価]({name}/evaluation.md)", "",
                  "|方式|次元|自己1位|最低自己類似度|異なる列の同点数|TBE3と共通|",
                  "|---|---:|---:|---:|---:|---:|"]
        for method, entries in sets.items():
            s = [r for r in summary if r["method"] == method]
            common = len(entries & sets["TBE3"])
            lines.append(f"|{method}|{s[0]['dim']}|{sum(r['self_rank']=='1' for r in s)}/{len(s)}|"
                         f"{min(float(r['self_score']) for r in s):.6f}|"
                         f"{sum(int(r['other_ties']) for r in s)}|{common}/{len(entries)}|")
        lines.append("")
    (output / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    for name in VOCAB:
        if (OUT / name / "blind.csv").exists():
            evaluate(OUT / name)


    index(OUT)
