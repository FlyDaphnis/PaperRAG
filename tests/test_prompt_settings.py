from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from sc_rag.persistence import Database
from sc_rag.prompt_settings import PromptStore, default_config, compose_answer_prompt
from sc_rag.prompts import SYSTEM_PROMPT

@pytest.fixture
def db(tmp_path):
    db = Database(tmp_path / 'state.sqlite')
    db.initialize()
    yield db
    db.engine.dispose()

def test_publish_pin_conflict_and_restart(db):
    store = PromptStore(db)
    first = store.current()
    session = db.create_session()
    run = db.create_run(session['id'], 'question', 'auto', 'same')
    config = dict(first['config'], assistant='你是论文研究助手。')
    second = store.save(first['version'], config)
    assert second['version'] != first['version']
    assert run['payload']['prompt_snapshot']['version'] == first['version']
    assert db.create_run(session['id'], 'question', 'auto', 'same')['payload'] == run['payload']
    assert db.create_run(session['id'], 'next', 'auto')['payload']['prompt_snapshot'] == second
    with pytest.raises(ValueError, match='conflict'):
        store.save(first['version'], config)
    assert PromptStore(Database(db.path)).current() == second
    restored = store.save(second['version'], first['config'])
    assert restored['version'] > second['version']
    assert len(store.versions()) == 3

def test_validation_and_protocol(db):
    store = PromptStore(db)
    first = store.current()
    for bad in (' ', 'x'*8001):
        with pytest.raises(ValueError):
            store.save(first['version'], dict(first['config'], assistant=bad))
    assert store.current() == first
    assert compose_answer_prompt(default_config()) == SYSTEM_PROMPT
    custom = compose_answer_prompt(dict(default_config(), assistant='CUSTOM ${literal}'))
    assert 'CUSTOM ${literal}' in custom
    assert 'Never invent a span ID' in custom

def test_api(db):
    from sc_rag.api import app
    with patch('sc_rag.managed_api.get_database', return_value=db):
        c = TestClient(app)
        current = c.get('/prompt-settings').json()
        config = dict(current['config'], assistant='custom')
        payload = {'base_version':current['version'], 'config':config}
        assert c.put('/prompt-settings', json=payload).status_code == 200
        assert c.put('/prompt-settings', json=payload).status_code == 409
        assert c.put('/prompt-settings', json={'base_version':2,'config':{}}).status_code == 422
        assert len(c.get('/prompt-settings/versions').json()) == 2

def test_ui_edits_then_saves_without_losing_session(db, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'ui'))
    import managed
    from sc_rag.prompt_settings import LABELS, generic_config
    store = PromptStore(db)
    def request(client, method, path, payload=None, **kwargs):
        if path == '/prompt-settings':
            if method == 'PUT':
                return store.save(payload['base_version'], payload['config'])
            return {**store.current(), 'labels':LABELS, 'defaults':default_config(), 'generic_preset':generic_config(), 'protocol':'固定协议'}
        if path == '/prompt-settings/versions': return store.versions()
        return []
    monkeypatch.setenv('SC_RAG_MANAGED','true')
    monkeypatch.setattr(managed.Client, 'request', request)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'ui/app.py')
    app.query_params['session_id'] = 'kept'
    app.run()
    next(b for b in app.button if b.label == '提示词设置').click().run()
    assert len(app.text_area) == 6
    app.text_area[0].set_value('中文新身份')
    assert store.current()['version'] == 1
    next(b for b in app.button if b.label == '保存并生效').click().run()
    assert not app.exception
    assert store.current()['config']['assistant'] == '中文新身份', [e.value for e in app.error]
    next(b for b in app.button if b.label == '返回聊天').click().run()
    assert app.query_params['session_id'] == 'kept'

def test_generation_and_repair_use_pinned_business_and_fixed_protocol(db):
    import json
    from test_answering import FakeRetriever, hit
    from sc_rag.answering import GroundedAnswerService
    store = PromptStore(db)
    first = store.current()
    pinned = store.save(first['version'], dict(first['config'], assistant='PINNED', fundamentals='MODE_PINNED'))
    systems, users = [], []
    class Client:
        model_name = 'fake'
        def complete(self, system, user):
            systems.append(system); users.append(user)
            if len(systems) == 1:
                store.save(pinned['version'], dict(pinned['config'], assistant='NEW_VERSION'))
                return 'invalid json'
            return json.dumps({'evidence_sufficiency':'insufficient','confidence':0,'claims':[], 'missing_information':['missing'], 'reason':'missing'})
    GroundedAnswerService(FakeRetriever([hit()]), Client(), prompt_snapshot=pinned).answer('Explain multiplication')
    assert len(systems) == 2
    assert systems[0] == systems[1]
    assert 'PINNED' in systems[0] and 'NEW_VERSION' not in systems[0]
    assert 'Never invent a span ID' in systems[0]
    assert all('MODE_PINNED' in user for user in users)

def test_review_all_calls_share_snapshot_and_fixed_dimensions(db):
    import json
    from test_literature_review import LiteratureReviewTests, extraction
    from sc_rag.literature_review import LiteratureReviewService
    fixture = LiteratureReviewTests(); fixture.setUp()
    store = PromptStore(db); old = store.current()
    snapshot = store.save(old['version'], dict(old['config'], assistant='PINNED', review_extraction='EXTRACT', review_synthesis='SYNTHESIZE'))
    systems = []
    outputs = ['invalid', extraction('first'), extraction('second'), {'comparison':[], 'ideas':[]}]
    class Client:
        model_name = 'fake'
        def complete(self, system, user):
            systems.append(system)
            if len(systems) == 1:
                store.save(snapshot['version'], dict(snapshot['config'], assistant='NEW'))
            output = outputs[len(systems)-1]
            return output if isinstance(output,str) else json.dumps(output)
    result = LiteratureReviewService(fixture.index, Client(), prompt_snapshot=snapshot).review('sequences', ['Sobol','P2LSG'], 1)
    assert len(systems) == 4
    assert all('PINNED' in system and 'NEW' not in system for system in systems)
    assert systems[0] == systems[1] == systems[2]
    assert 'EXTRACT' in systems[0] and 'SYNTHESIZE' in systems[-1]
    assert 'bitstream' in systems[-1]
    assert len(result.comparison) == 5

def test_upgrade_pins_legacy_runs_and_can_repeat(tmp_path):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text
    from sc_rag.persistence import runs
    db = Database(tmp_path / 'legacy.sqlite')
    cfg = Config()
    cfg.set_main_option("script_location", "sc_rag.repositories:migrations")
    with db.engine.begin() as c:
        cfg.attributes['connection'] = c
        command.upgrade(cfg, '0001')
        c.execute(text("INSERT INTO sessions (id,payload,created_at,updated_at,title) VALUES ('s','{}','now','now','old')"))
        c.execute(text("INSERT INTO runs (id,payload,created_at,updated_at,session_id,question,mode,status,excluded_paper_ids) VALUES ('r','{}','now','now','s','old','auto','pending','[]')"))
    db.initialize(); db.initialize()
    store = PromptStore(db); initial = store.current()
    store.save(initial['version'],dict(initial['config'],assistant='new'))
    with db.engine.connect() as c:
        payload = c.execute(runs.select()).mappings().one()['payload']
    assert payload['prompt_snapshot'] == initial
    assert len(store.versions()) == 2
    db.engine.dispose()

def test_concurrent_publications_have_one_winner(db):
    from concurrent.futures import ThreadPoolExecutor
    store = PromptStore(db); first = store.current()
    def publish(name):
        try:
            return store.save(first['version'],dict(first['config'],assistant=name))['version']
        except ValueError:
            return 'conflict'
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(publish,['first','second']))
    assert results.count(2) == 1 and results.count('conflict') == 1

def test_ui_unsaved_draft_survives_navigation(db, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from sc_rag.prompt_settings import LABELS, generic_config
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'ui'))
    import managed
    store = PromptStore(db)
    def request(client, method, path, payload=None, **kwargs):
        if path == '/prompt-settings':
            return {**store.current(),'labels':LABELS,'defaults':default_config(),'generic_preset':generic_config(),'protocol':'fixed'}
        if path == '/prompt-settings/versions': return store.versions()
        return []
    monkeypatch.setenv('SC_RAG_MANAGED','true')
    monkeypatch.setattr(managed.Client,'request',request)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'ui/app.py')
    app.query_params['view'] = 'prompts'
    app.run()
    app.text_area[0].set_value('未保存草稿').run()
    next(b for b in app.button if b.label == '返回聊天').click().run()
    first = store.current()
    store.save(first['version'],dict(first['config'],assistant='其他页面已保存'))
    next(b for b in app.button if b.label == '提示词设置').click().run()
    assert app.text_area[0].value == '未保存草稿'
    assert app.session_state['prompt_base_version'] == 1
    assert app.warning


def test_answer_mode_edit_does_not_change_review_systems(db):
    import json
    from test_literature_review import LiteratureReviewTests, extraction
    from sc_rag.literature_review import LiteratureReviewService, EXTRACTION_SYSTEM_PROMPT, SYNTHESIS_SYSTEM_PROMPT
    fixture = LiteratureReviewTests(); fixture.setUp()
    first = PromptStore(db).current()
    snapshot = PromptStore(db).save(first['version'],dict(first['config'],fundamentals='改成详细回答'))
    systems=[]
    class Client:
        model_name='fake'
        def complete(self, system, user):
            systems.append(system)
            return json.dumps(extraction('fact') if len(systems)<3 else {'comparison':[],'ideas':[]})
    LiteratureReviewService(fixture.index,Client(),prompt_snapshot=snapshot).review('sequences',['Sobol','P2LSG'],1)
    assert systems == [EXTRACTION_SYSTEM_PROMPT,EXTRACTION_SYSTEM_PROMPT,SYNTHESIS_SYSTEM_PROMPT]
