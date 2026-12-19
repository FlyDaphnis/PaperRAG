"""Freeze the pre-registered experiment, inputs and code before any answers."""
from paths import DATA,OUT, OLD,corpus
from experiment import write_hash
from pathlib import Path
import collections,json,hashlib
from blind import load
if __name__=="__main__":
    assert not (OUT/"raw").exists()
    q=list(map(json.loads,(DATA/"questions.jsonl").read_text().splitlines()))
    gold=load(DATA/"gold.json")
    assert len(set(i["question"] for i in q))==60 and [p['id'] for p in q]==list(gold)
    assert collections.Counter(i[0] for i in gold)=={c:12 for c in "TFXEN"}
    family=[k for g in load(DATA/"families.json") for k in g]
    assert len(set(family))==len(family) and set(family)<=set(gold)
    v,docs,_=corpus.corpus()
    assert {d["sha256"] for d in docs}=={hashlib.sha256(f.read_bytes()).hexdigest() for f in (OUT/'.local'/'files').rglob('*.pdf') if f.is_file()}
    assert all(p["parse_status"]=="completed" for p in load(OUT/"B-coverage.json").values())
    for line in Path("reports/p0-feedback60/runtime.sha256").read_text().splitlines():
        h,p=line.split("  ",1)
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    print(v,len(docs),len(gold),"tasks", 60-len(family)+len(load(DATA/"families.json")),"families")
    write_hash(DATA/"sealed.sha256",[
        *(p for p in DATA.iterdir() if p.is_file() and p.suffix in {'.json','.jsonl','.md'}),
        *Path('src/sc_rag').glob('*.py'),
        *(OLD/p for p in ('run.py','platform_b.py','corpus.py','blind.py','judge.py','review.py','analyze.py','weknora.yaml','native_search.py','config_b.py','ingest_check.py')),
        *(Path('scripts/holdout60')/p for p in ('calibrate.py','paths.py','questions.py','extract.py','experiment.py','setup.py','auth.yaml','grade.py','lock.py')),
        OUT/"B-coverage.json",OUT/"calibration.json",*OUT.glob('probes-*.json')])

