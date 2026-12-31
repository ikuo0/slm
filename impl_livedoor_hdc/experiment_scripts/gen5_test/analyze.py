"""Usage: python analyze.py results.zip shared/SR1000 output_dir"""

import csv, json, re, statistics, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import sentencepiece as sp


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def analyze(archive, shared, out):
    z = zipfile.ZipFile(archive)
    assert z.testzip() is None
    out.mkdir(parents=True, exist_ok=True)
    for info in json.loads(z.read("shared/SR1000/metadata.json"))["outputs"][:2]:
        assert (shared / Path(info["path"]).name).stat().st_size == info["bytes"]
    codec = sp.SentencePieceProcessor(model_file=str(shared / "tokenizer.model"))
    docs = [
        ids[32:-1]
        for ids in json.loads((shared / "tokens.json").read_text())[
            "documents"
        ].values()
    ]
    assert len(docs) == 7367 and sum(len(d) + 1 for d in docs) == 4519023
    full = {codec.decode(ids).replace("<n>", "\n").strip() for ids in docs}
    prefix = {tuple(ids[:100]) for ids in docs if len(ids) >= 100}
    summaries = []
    samples = []
    windows = defaultdict(list)
    for row in csv.DictReader(z.read("summary.csv").decode("utf-8-sig").splitlines()):
        name = row["pattern"]
        assert name in ("G5-1000", "G5-2000", "G5-4000")

        def stage(s):
            return json.loads(z.read(f"{name}/SR{s}/metadata.json"))

        f = stage(1100)["stats"]
        t = stage(2000)
        g = stage(8100)["stats"]
        assert (
            len(t["history"]) == 30
            and t["steps_per_epoch"] == 1104
            and f["samples"] == 4519023
        )
        assert f["past_feature"] == "tfidf" + name[3:] and f["past_normalize"] == "l2"
        assert (
            f["recent_feature"] == "sum"
            and f["recent_length"] == 32
            and f["weight"] == "inverse"
        )
        for epoch in (10, 20, 30):
            for key in ("accuracy", "loss"):
                assert t["history"][epoch - 1][key] == float(row[f"{key}_{epoch}"])
        times = list(
            map(
                float,
                re.findall(
                    r"1104 steps - ([0-9.]+)s", z.read(name + "/SR2000.log").decode()
                ),
            )
        )
        assert len(times) == 30
        raw = z.read(name + "/SR8100/generated.txt").decode()
        (out / f"{name}.txt").write_text(raw)
        seq = re.split(r"(?m)^SAMPLE ?\d+(?:\(no eos\))?: ", raw)[1:]
        assert (
            len(seq) == len(g["samples"]) == 100
            and g["seed"] == 20261222
            and g["prob_power"] == 2
        )
        group = []
        for i, (text, m) in enumerate(zip(seq, g["samples"]), 1):
            text = text.strip()
            ids = codec.encode(text.replace("\n", "<n>"))
            repeats = Counter(tuple(ids[j : j + 12]) for j in range(len(ids) - 11))
            result = dict(
                pattern=name,
                sample=i,
                tokens=m["generated_tokens"],
                eos=int(m["stop_reason"] == "eos"),
                repeat12=int(max(repeats.values(), default=0) >= 5),
                prefix100=int(tuple(ids[:100]) in prefix),
                full=int(text in full),
                any100=0,
            )
            for j in range(0, len(ids) - 99, 50):
                windows[tuple(ids[j : j + 12])].append((ids, j, result))
            samples.append(result)
            group.append(result)
        assert sum(s["eos"] for s in group) == int(row["eos_count"])
        summaries.append(
            dict(
                **row,
                epoch1=times[0],
                avg2_30=statistics.mean(times[1:]),
                train_min=t["seconds"] / 60,
                feature_GB=f["feature_bytes"] / 1e9,
                median_tokens=statistics.median(s["tokens"] for s in group),
            )
        )
    # Any common run of 100 contains a 12-token anchor on the 50-token grid.
    for d in docs:
        for k in range(len(d) - 11):
            for ids, j, result in windows.get(tuple(d[k : k + 12]), ()):
                if result["any100"]:
                    continue
                l = 0
                while l < min(k, j) and d[k - l - 1] == ids[j - l - 1] and l < 88:
                    l += 1
                n = 100 - l
                if (
                    k + n <= len(d)
                    and j + n <= len(ids)
                    and d[k : k + n] == ids[j : j + n]
                ):
                    result["any100"] = 1
    for r in summaries:
        for key in ("repeat12", "prefix100", "any100", "full"):
            r[key] = sum(s[key] for s in samples if s["pattern"] == r["pattern"])
        print(r)
    write(out / "gen5_summary.csv", summaries)
    write(out / "gen5_samples.csv", samples)


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
