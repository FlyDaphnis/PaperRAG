"""Separate masked export, independent judging and anonymous sign-off."""
from paths import DATA,OUT
from blind import load,dump,normalize
from pathlib import Path
from collections import Counter
import sys,json,hashlib,random

def verify(f):
    for row in f.read_text().splitlines():
        digest,p=row.split("  ",1)
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest,p

def anonymize(r):
    a=normalize(r)
    stop=(r.get('agent_trace') or {}).get('stop_reason')
    if r['status']=='error' or stop=="stream_incomplete" or "output limit before any text" in a.lower():
        a=""
    digest=hashlib.sha256((r["question"]+"\n"+a).encode()).hexdigest()[:20]
    return digest,dict(id=r["id"],question=r["question"],answer=a)

def export():
    verify(DATA/"sealed.sha256")
    verify(OUT/"raw.sha256")
    verify(OUT/"extra.sha256")
    files=sorted((OUT/"raw").glob('*/*/*.json'))
    assert len(files)==360
    files+=sorted((OUT/'extra').glob('*/*/*.json'))
    random.Random(810125).shuffle(files)
    packets={}
    for path in files:
        k,r=anonymize(load(path))
        assert packets.setdefault(k,r)==r
        dump(OUT/'blind'/f"{k}.json",r)
    assert len(packets)==len(list((OUT/'blind').glob('*.json')))
    print("blind",len(packets),"of",len(files),flush=True)

def grade():
    import judge
    judge.client=judge.OpenAICompatibleChatClient.from_values(judge.Settings.load(Path(".env")).values)
    assert judge.client.model_name=="deepseek-flash"
    judge.run()

def seal():
    import review
    overrides=load(OUT/'decisions.json') if (OUT/'decisions.json').exists() else {}
    reviews={}
    for k,r,v,vs in review.packets():
        c,s,note=overrides.get(k,[v['c'],v['s'],''])
        assert c in (0,1) and s in (0,1) and (k not in overrides or note)
        reviews[k]=dict(id=r["id"],c=c,s=s,strict=c*s,vote_c=v["c"],vote_s=v["s"],note=note,flags=review.flags(r,v,vs),mode={0:"rule",2:"double",3:"arbitration"}[len(vs)],reasons=[j['why'] for j in vs] or [v["why"]])
    assert set(overrides)<=set(reviews)
    assert len(reviews)==len(list((OUT/"blind").glob("*.json")))>0
    dest=OUT/"sealed-reviews.json"
    if dest.exists():assert load(dest)==reviews
    dump(dest,reviews)
    paths=[dest,*OUT.glob("blind/*.json"),*OUT.glob("judgments/*/*.json"),*OUT.glob("decisions.json"),Path(__file__).relative_to(Path.cwd())]
    (OUT/'reviews.sha256').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in sorted(paths)))
    print(Counter(x["mode"] for x in reviews.values()),"overrides",len(overrides))
if __name__=="__main__":
    {"export":export,"grade":grade,"seal":seal}[sys.argv[1]]()

