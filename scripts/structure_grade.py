"""Export masked packets or run the unchanged dual judge on masked packets only."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "blind60"))
import blind

OLD = blind.OUT
OUT = Path("reports/structure-v3-eval")
blind.OUT = OUT


def verify(path):
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name.startswith("src/"):
            continue
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name


def grade():
    import judge

    judge.OUT = OUT
    judge.client = judge.OpenAICompatibleChatClient.from_values(
        judge.Settings.load(Path(".env")).values
    )
    assert judge.client.model_name == "deepseek-flash"
    judge.run()


def export():
    verify(blind.DATA / "sealed.sha256")
    verify(OLD / "reviews.sha256")
    verify(OUT / "raw.sha256")
    assert blind.export() == 360
    old = blind.load(OLD / "sealed-reviews.json")
    reused = 0
    for path in sorted((OUT / "blind").glob("*.json")):
        if path.stem in old:
            assert blind.load(path) == blind.load(OLD / "blind" / path.name)
            original = old[path.stem]
            blind.dump(
                OUT / "judgments" / "rule" / path.name,
                dict(
                    c=original["c"],
                    s=original["s"],
                    alt=0,
                    why="相同匿名答卷复用已封存评分",
                ),
            )
            reused += 1
    print("Identical previously sealed packets", reused)


def inspect():
    import review
    from collections import Counter

    counts = Counter()
    review.OUT = OUT
    for k, r, v, vs in review.packets():
        counts["total"] += 1
        counts["arbitrations"] += int(len(vs) == 3)
        flags = review.flags(r, v, vs)
        if flags or (len(vs) == 3 and (v["c"] != v["s"])):
            print(
                k[:8],
                r["id"],
                v["c"],
                v["s"],
                flags,
                review.pages(r["answer"]),
                vs[-1]["why"],
            )
    print(counts)


if __name__ == "__main__":
    {"export": export, "grade": grade, "inspect": inspect}[sys.argv[1]]()
