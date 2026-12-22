"""各コーパスから1ファイルずつ本文と出典を取得する。"""

import json
from collections.abc import Iterator
from pathlib import Path


def read_aozora(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "cp932"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    # 『法窓夜話』など、CP932 の範囲外の文字を含む作品
    return data.decode("shift_jisx0213")


def documents(samples: Path, category: str) -> Iterator[tuple[str, Path, str]]:
    root = samples / category
    if category == "aozora":
        for path in sorted(root.rglob("*.txt")):
            author = path.parents[2].name if path.parent.parent.name == "files" else path.parent.name
            yield f"aozora-{author}-{path.stem}", path, read_aozora(path)
    elif category == "chabsa_data":
        for path in sorted(root.rglob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
            key = f"chABSA-{doc['header']['document_id']}-{path.stem}"
            yield key, path, "\n".join(s["sentence"] for s in doc["sentences"])
    elif category == "livedoor":
        for path in sorted(root.glob("text/*/*.txt")):
            if path.name == "LICENSE.txt":
                continue
            article = path.read_text(encoding="utf-8-sig")
            if article.startswith(("http://", "https://")):
                article = article.split("\n", 2)[2]
            section = path.parent.name
            number = path.stem.removeprefix(section + "-")
            yield f"livedoor-{section}-{number}", path, article
    else:
        raise ValueError(category)
