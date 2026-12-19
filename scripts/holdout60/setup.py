"""Provision the isolated benchmark KB with the same upload and search settings."""
from paths import OUT, OLD, platform_b as b, corpus
from contextlib import closing
import json, runpy

def main():
    assert b.LOCAL.is_dir() and len(corpus.corpus()[1]) == 61
    with closing(b.login(register=not b.STATE.exists())) as c:
        b.setup(c)
        runpy.run_path(str(OLD / 'config_b.py'))
        b.upload(c,61)
    runpy.run_path(str(OLD / 'ingest_check.py'))
    runpy.run_path(str(OLD / 'native_search.py'))
    with closing(b.login()) as c:
        cfg=b.call(c,"GET","agents/builtin-quick-answer")["data"]["config"]
        assert cfg["max_completion_tokens"] == 0 and not cfg["web_search_enabled"]
        assert cfg["rerank_model_id"] == b.store()["Rerank"] and cfg["model_id"] == b.store()["KnowledgeQA"]
        print("validated 61 papers, default generation, native quick answer")
if __name__ == '__main__':
    main()
