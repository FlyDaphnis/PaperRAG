"""Use the sealed v3 evaluation as the control. Never overwrite the control series."""

import hashlib
import json
from pathlib import Path
import sys

OUT = Path("reports/p0-feedback60")
BASE = Path("reports/structure-v3-eval")


def run():
    import structure_regression as regression

    OUT.mkdir(parents=True, exist_ok=True)
    regression.OUT = OUT
    (OUT / "publication.json").write_bytes((BASE / "publication.json").read_bytes())
    sources = sorted(Path("src/sc_rag").glob("*.py")) + [
        Path("scripts/blind60/run.py"),
        Path("scripts/structure_regression.py"),
    ]
    record = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in sources
    )
    path = OUT / "runtime.sha256"
    if path.exists() and path.read_text() != record:
        raise RuntimeError("Do not mix different implementations in one run")
    path.write_text(record)
    regression.main()


def grade(action):
    import structure_grade as scoring

    scoring.OUT = scoring.blind.OUT = OUT
    scoring.OLD = BASE
    if action == "export":
        scoring.verify(BASE / "review.sha256")
        scoring.verify(BASE / "raw.sha256")
        scoring.verify(OUT / "raw.sha256")
        scoring.verify(scoring.blind.DATA / "sealed.sha256")
        scoring.verify(Path("reports/lidar-blind60/reviews.sha256"))
        assert scoring.blind.export() == 360
        prior = scoring.blind.load(BASE / "sealed-reviews.json")
        reused = 0
        for packet in (OUT / "blind").glob("*.json"):
            if packet.stem not in prior:
                continue
            assert scoring.blind.load(packet) == scoring.blind.load(
                BASE / "blind" / packet.name
            )
            vote = prior[packet.stem]
            scoring.blind.dump(
                OUT / "judgments" / "rule" / packet.name,
                dict(c=vote["c"], s=vote["s"], alt=0, why="复用同题相同答卷原评分"),
            )
            reused += 1
        print("Reused", reused)
    else:
        {"grade": scoring.grade, "inspect": scoring.inspect}[action]()


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    else:
        grade(sys.argv[1])
