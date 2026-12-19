"""Fixed two-arm run. No answer key, votes or scoring are loaded here."""
from paths import OUT, DATA, OLD, corpus, platform_b
from calibrate import configure, outcome, BUDGETS
from blind import load, dump
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from collections import Counter
import run, time, json, hashlib, sys

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write_hash(path, files):
    blob="".join(f"{sha(f)}  {f}\n" for f in sorted(files))
    if path.exists():
        assert path.read_text()==blob
    else:
        path.write_text(blob)

def ready():
    for row in (DATA/'sealed.sha256').read_text().splitlines():
        digest,f=row.split('  ',1)
        if Path(f).name in ['gold.json','key.md','questions.py','families.json']:continue
        assert sha(Path(f))==digest,f
    settings=run.Settings.load(Path(".env"))
    db=run.Database(settings.database_path)
    prompt=run.PromptStore(db).current()
    db.engine.dispose()
    assert prompt["version"]==22
    version,papers,excluded=corpus.corpus()
    coverage=load(OUT/'B-coverage.json')
    assert len(coverage)==len(papers)==61
    for p in papers:
        v=coverage[p['id']]
        assert v['file_name']==p['file'] and v['file_size']==p['path'].stat().st_size
        assert v['parse_status']=='completed' and v['enable_status']=='enabled'
    run.settings, run.version, run.prompt, run.excluded=settings,version,prompt,excluded
    run.platform=platform_b.store()
    run.client=run.OpenAICompatibleChatClient.from_values(settings.values)
    assert run.client.model_name=="deepseek-flash"
    run.chat_client.record_usage=run.usage

def primary():
    ready()
    run.service=run.build_answer_service(run.settings,run.version,run.excluded)
    run.service.prompt_snapshot=run.prompt
    jobs=[j for j in run.order() if j[0] in ('B','D')]
    assert len(jobs)==360 and len(set((a,t,q['id']) for a,t,q in jobs))==360
    cap=load(OUT/'calibration.json')['budget']
    print("ready",run.version,len(jobs),"tokens",cap,flush=True)
    try:
        with closing(platform_b.login()) as c,ThreadPoolExecutor(max_workers=16) as exc:
            run.browser=c
            configure(c,cap)
            counts=Counter()
            fs={exc.submit(run.execute,j):j for j in jobs}
            for n,f in enumerate(as_completed(fs),1):
                f.result()
                a,t,q=fs[f]
                r=load(OUT/'raw'/str(t)/a/(q["id"]+".json"))
                counts[a+"."+outcome(r)]+=1
                if n%10==0:print("completed",n,dict(counts),flush=True)
    finally:
        run.close_answer_service(run.service)
    files=list((OUT/'raw').glob("*/*/*.json"))
    assert len(files)==360
    write_hash(OUT/'raw.sha256',files)

def recover():
    # Only the explicit, textless token-limit response is eligible. Never replace normal text.
    caps=BUDGETS[BUDGETS.index(load(OUT/'calibration.json')['budget'])+1:]
    initial=sorted((OUT/'raw').glob('*/B/*.json'))
    assert len(initial)==180
    todo=[p for p in initial if outcome(load(p))=='output_limit']
    print('primary_budget_stops',len(todo),flush=True)
    run_info=platform_b.store()
    with closing(platform_b.login()) as c:
        for cap in caps:
            if not todo:break
            configure(c,cap)
            def ask(p):
                base=load(p)
                dest=OUT/'extra'/str(cap)/str(base['trial'])/p.name
                if not dest.exists():
                    r={k:base[k] for k in ['arm','trial','id','question','model','index']}
                    r.update(budget=cap,start=time.time(),chat_usage=None)
                    t=time.monotonic()
                    try:
                        r.update(platform_b.query(c,r['question'],run_info))
                    except Exception as exc:
                        r.update(status='error',error=type(exc).__name__,answer='')
                    r['seconds']=round(time.monotonic()-t,3)
                    dump(dest,r)
                return dest
            with ThreadPoolExecutor(max_workers=8) as exp:
                todo=[p for p in exp.map(ask,todo) if outcome(load(p))=='output_limit']
            print('remaining_budget_stops',cap,len(todo),flush=True)
    write_hash(OUT/'extra.sha256',list((OUT/'extra').glob('*/*/*.json')))

if __name__=="__main__":
    primary()
    recover()

