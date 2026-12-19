"""Produce two local, independent PDF text views for the answer key only."""
from paths import DATA, OUT, corpus
import pymupdf, subprocess, json
if __name__ == "__main__":
    versions = [[],[]]
    for p,m in zip(corpus.corpus()[1], json.loads((DATA/"manifest.json").read_text())["papers"],strict=True):
        with pymupdf.open(p["path"]) as pdf:
            t=[page.get_text() for page in pdf]
        u=subprocess.check_output(['pdftotext','-raw',str(p["path"]),'-']).decode('utf8').split('\f')
        if not u[-1].strip():u.pop()
        assert len(t)==len(u)==m["pages"]
        versions[0].append(t)
        versions[1].append(u)
    for typ, view in zip(['raw','layout'],versions):
        print(typ, sum(map(len,view)))
        (OUT/'.local'/f'{typ}.json').write_text(json.dumps(view,ensure_ascii=False))

