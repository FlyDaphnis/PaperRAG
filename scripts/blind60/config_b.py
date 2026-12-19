from platform_b import *

with closing(login()) as c:
    path = "agents/builtin-quick-answer"
    obj = call(c, "GET", path)["data"]
    config = obj["config"]
    config.update(
        model_id=store()["KnowledgeQA"], rerank_model_id=store()["Rerank"], web_search_enabled=False
    )
    saved = call(
        c, "PUT", path, json=dict(name=obj["name"], description=obj["description"], config=config)
    )["data"]["config"]
    print(
        "model set",
        saved.get("model_id") == store()["KnowledgeQA"],
        "rerank set",
        saved.get("rerank_model_id") == store()["Rerank"],
    )
