from platform_b import *

with closing(login()) as c:
    check(c)
    info = store()
    obj = call(c, "GET", f"knowledge-bases/{info['kb']}")["data"]
    print({k: obj.get(k) for k in ["chunk_count", "knowledge_count", "processing_count"]})
    obj = query(c, "PointPillars 的完整流水线速度是多少？请给出处。", info)
    print(
        obj["events"],
        obj["status"],
        str(obj["answer"])[:146],
        obj["errors"],
        len(obj["refs"]),
        list((obj["refs"] or [{}])[0]),
    )
