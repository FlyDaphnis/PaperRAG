import hashlib, sqlite3, json
from pathlib import Path
from sc_rag.settings import Settings

DATA = Path("data/eval/lidar-blind60")
OUT = Path("reports/lidar-blind60")


def corpus():
    s = Settings.load(Path(".env"))
    with sqlite3.connect(s.database_path.as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        v = json.loads(
            db.execute("select value from settings where key='active_index_version'").fetchone()[0]
        )
        papers = []
        for pid, name, payload in db.execute(
            "select paper_id,filename,payload from documents where status='ready' and deleted_at is null order by filename"
        ):
            p = Path(json.loads(payload)["original_path"]).resolve()
            assert p.is_relative_to(s.data_dir.resolve())
            papers.append(
                dict(id=pid, file=name, path=p, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            )
        excluded = [
            p[0] for p in db.execute("select paper_id from documents where deleted_at is not null")
        ]
    m = json.loads((DATA / "manifest.json").read_text())
    assert m["version"] == v and [(d["id"], d["file"], d["sha256"]) for d in papers] == [
        (d["id"], d["file"], d["sha256"]) for d in m["papers"]
    ]
    return v, papers, excluded
