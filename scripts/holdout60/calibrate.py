"""Use old, previously public questions only. Never inspect answer quality to choose the cap."""
from paths import OUT, DATA, platform_b as api
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json, time
from blind import dump,load
AGENT="agents/builtin-quick-answer"
BUDGETS=[16384,32768,65536,131072]
PROBES=['T02','T09','F03','X06','E03','E04','N05']

def configure(c, cap):
    obj=api.call(c,"GET",AGENT)["data"]
    cfg=dict(obj["config"],max_completion_tokens=cap)
    assert cfg['model_id']==api.store()['KnowledgeQA'] and not cfg['web_search_enabled'] and cfg["rerank_model_id"]==api.store()['Rerank']
    if obj["config"]!=cfg:
        api.call(c,"PUT",AGENT,json=dict(name=obj['name'],description=obj['description'],config=cfg))
    assert api.call(c,"GET",AGENT)["data"]["config"]==cfg

def outcome(r):
    answer=r.get("answer","").strip()
    if "output limit before any text" in answer.lower() or (not answer and "output limit" in str(r.get("errors",[])).lower()):
        return "output_limit"
    if r.get('status')=='error' or r.get('errors') or r.get('error'):
        return "error"
    if not answer or not any(x.isalnum() for x in answer):
        return "empty"
    return "ok"

def main():
    docs=load(OUT/"B-coverage.json")
    assert len(docs)==61 and all(d["parse_status"]=="completed" for d in docs.values())
    q={r["id"]:r["question"] for r in map(json.loads,(DATA.parent/"lidar-blind60/questions.jsonl").read_text().splitlines())}
    info=api.store()
    with closing(api.login()) as c:
        for cap in BUDGETS:
            configure(c,cap)
            print("probe",cap,flush=True)
            def ask(i):
                base=OUT/".local"/"probes"/str(cap)
                prev=sorted(base.glob(i+"-*.json"))
                if prev and outcome(load(prev[-1])) in ("ok","output_limit"):
                    return load(prev[-1])
                t=time.monotonic()
                r=api.query(c,q[i],info)
                r.update(seconds=round(time.monotonic()-t,3),id=i,cap=cap)
                dump(base/f"{i}-{len(prev)}.json",r)
                print(i,outcome(r),len(r['answer']),r['seconds'],flush=True)
                return r
            with ThreadPoolExecutor(max_workers=4) as pool:
                results=list(pool.map(ask,PROBES))
            history=[dict(id=r["id"],budget=cap,seconds=r['seconds'],status=outcome(r),characters=len(r['answer'])) for r in results]
            dump(OUT/f"probes-{cap}.json",history)
            if all(t['status']=="ok" for t in history):
                dump(OUT/"calibration.json",dict(budget=cap,old=PROBES))
                print("calibrated",cap);return
            if any(t['status'] not in ('output_limit','ok') for t in history):
                raise RuntimeError("Check API failure before proceeding")
    raise RuntimeError("Probe budget exhausted without full body coverage")
if __name__=="__main__":main()

