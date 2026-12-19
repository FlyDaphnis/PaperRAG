from pathlib import Path
import sys, hashlib, time
import blind, judge, review
from blind import normalize, dump, load
from sc_rag.settings import Settings
from sc_rag.chat_client import OpenAICompatibleChatClient

P = blind.OUT
W = P / "supplement"


def prepare():
    mapping = {}
    previous = load(P / "sealed-reviews.json")
    for path in sorted(W.glob("[123]/*.json")):
        r = load(path)
        a = normalize(r)
        key = hashlib.sha256((r["question"] + "\n" + a).encode()).hexdigest()[:20]
        mapping[str(path.relative_to(P))] = key
        if key in previous:
            continue
        file = W / "blind" / (key + ".json")
        if not file.exists():
            dump(file, dict(id=r["id"], question=r["question"], answer=a))
    dump(P / ".local/addlink.json", mapping)
    return len(mapping)


if __name__ == "__main__":
    judge.OUT = W
    review.OUT = W
    judge.client = OpenAICompatibleChatClient.from_values(Settings.load(Path(".env")).values)
    for _ in range(40):
        n = prepare()
        print("processed", n, flush=True)
        judge.run()
        if n == 180:
            break
        time.sleep(25)
    print("pending", sum(review.votes(f.stem)[0] is None for f in (W / "blind").glob("*.json")))
