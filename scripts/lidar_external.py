"""Convert scored native product responses to the same per-trial format."""

import argparse, csv, json
from pathlib import Path
from lidar_gold import ROOT, read_jsonl


def ingest(source, target, trial):
    questions = {x["id"]: x["question"] for x in read_jsonl(ROOT / "questions.jsonl")}
    seen = set()
    versions = {}
    records = []
    with source.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["run"] != trial:
                continue
            arm = row["arm"]
            key = row["id"]
            if (
                arm not in ("A_native", "B")
                or (arm, key) in seen
                or questions.get(key) != row["question"]
            ):
                raise ValueError(f"Bad arm, duplicate or changed question: {arm} {key}")
            seen.add((arm, key))
            if not row["product"] or not row["model"] or not row["answer"].strip():
                raise ValueError(f"Trial marked but response metadata missing: {key}")
            version = (row["product"], row["model"], row["index_date"])
            if versions.setdefault(arm, version) != version:
                raise ValueError("One product and index per arm per run")
            if any(row[k] not in ("0", "1") for k in ["correct", "sources"]):
                raise ValueError("Review both scores")
            row["seconds"] = float(row["seconds"]) if row["seconds"] else None
            records.append(row)
    if not records:
        raise ValueError("No responses for chosen trial")
    for row in records:
        d = target / row["arm"]
        d.mkdir(exist_ok=True, parents=True)
        with (d / (row["id"] + ".json")).open("x") as f:
            json.dump(row, f, ensure_ascii=False, indent=2)
    print(f"{len(records)} native responses imported")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("trial")
    a = ap.parse_args()
    ingest(a.csv, a.target, a.trial)
