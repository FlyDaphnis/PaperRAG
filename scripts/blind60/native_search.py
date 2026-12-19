from platform_b import *

with closing(login()) as c:
    info = store()
    path = "knowledge-bases/" + info["kb"]
    assert len(info["files"]) == 61
    assert all(
        o["parse_status"] == "completed"
        for o in json.loads((ROOT / "B-coverage.json").read_text()).values()
    )
    # The isolated index contains no generated questions. Don't add a complex
    # SQL exclusion for those absent rows. Never re-ingest after this step.
    obj = call(
        c, "PATCH", path, json={"question_generation_config": dict(enabled=True, question_count=1)}
    )
    kb = call(c, "GET", path)["data"]
    print(kb["question_generation_config"]["enabled"], kb.get("processing_count"))
