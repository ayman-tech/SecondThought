import csv
import json
from types import SimpleNamespace

import pytest

from secondthought.lab.synthetic import generate, read_jsonl, write_jsonl
from secondthought.lab.synthetic_store import ResponseStore, sync_empathy_store
from research.steering_experimentation.empathy.controlled_pairs import plan


def fixture(tmp_path, name='empathy-run'):
    sources = tmp_path/'sources.jsonl'
    write_jsonl(sources, [dict(id=f'case-{i}', family=f'family-{i}', original=f'I need case {i} today despite your heavy workload.',
                              required_terms=['today']) for i in range(10)])
    run = tmp_path/name
    manifest, jobs = plan(sources, run)
    record = dict(experiment_id=manifest['experiment_id'], request_id=jobs[0]['request_id'], status='generated',
                  output=dict(low='neutral fixture', high='empathy fixture'), teacher={'model':'test'})
    write_jsonl(run/'responses.jsonl', [record])
    return run, manifest, jobs, record


def test_import_is_idempotent_and_restores_deleted_snapshot(tmp_path):
    run, manifest, _, record = fixture(tmp_path)
    original = (run/'responses.jsonl').read_bytes()
    result = sync_empathy_store(tmp_path)
    store = ResponseStore(result['path'])
    sync_empathy_store(tmp_path)
    assert store.records(manifest['experiment_id']) == [record]
    assert (run/'responses.jsonl').read_bytes() == original
    (run/'responses.jsonl').unlink()
    sync_empathy_store(tmp_path)
    assert read_jsonl(run/'responses.jsonl') == [record]
    with open(result['pairs_csv'], newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]['low'] == 'neutral fixture'
    assert rows[0]['original_message']
    assert rows[0]['review_status'] == 'not_assessed_by_storage'


def test_conflicts_and_unknown_records_do_not_overwrite_history(tmp_path):
    run, manifest, jobs, record = fixture(tmp_path)
    store = ResponseStore(tmp_path/'shared.sqlite3')
    store.import_run(run)
    with pytest.raises(ValueError, match='Conflicting'):
        store.append(manifest['experiment_id'], [record | {'output':'changed'}])
    with pytest.raises(ValueError, match='bound'):
        store.append(manifest['experiment_id'], [record | {'request_id':'unknown'}])
    assert store.records(manifest['experiment_id']) == [record]


def test_shared_generation_resumes_without_paid_repeats(tmp_path, monkeypatch):
    run, manifest, jobs, first = fixture(tmp_path)
    calls = []
    class Client:
        def __init__(self, **kwargs):
            self.responses = SimpleNamespace(create=self.create)
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text=json.dumps({'low':'neutral','high':'empathetic'}),
                                   id='response-test', model='teacher-test', usage=None)
    monkeypatch.setattr('openai.OpenAI', Client)
    path = tmp_path/'empathy/responses.sqlite3'
    result = generate(run, 'responses', 'teacher-test', 2, response_store=path)
    assert result['issued_requests'] == 2 and len(calls) == 2
    assert len(ResponseStore(path).records(manifest['experiment_id'])) == 3
    (run/'responses.jsonl').unlink()
    result = generate(run, 'responses', 'teacher-test', 1, response_store=path)
    assert result['already_recorded'] == 3 and len(calls) == 3
    assert len(read_jsonl(run/'responses.jsonl')) == 4
    assert (path.parent/'pairs.csv').exists()


def test_failed_requests_retry_without_losing_history_or_counting_as_completed(tmp_path,monkeypatch,capsys):
    run,manifest,jobs,_=fixture(tmp_path)
    (run/'responses.jsonl').unlink()
    path=tmp_path/'empathy/responses.sqlite3'
    calls=[]
    class AuthFailure(Exception):status_code=401
    class Client:
        def __init__(self,**kwargs):self.responses=SimpleNamespace(create=self.create)
        def create(self,**kwargs):
            calls.append(kwargs)
            if len(calls)==1:raise AuthFailure('must-not-appear-secret')
            return SimpleNamespace(output_text=json.dumps(dict(low='source',high='target')),
                                   id='response',model='teacher',usage=None)
    monkeypatch.setattr('openai.OpenAI',Client)
    failed=generate(run,'responses','teacher',1,response_store=path,stop_on_error=True,retry_errors=True)
    assert failed==dict(issued_requests=1,already_recorded=0,pending=10,failed_requests=1)
    error=read_jsonl(run/'responses.jsonl')[0]
    fixed=generate(run,'responses','teacher',1,response_store=path,stop_on_error=True,retry_errors=True)
    assert fixed==dict(issued_requests=1,already_recorded=0,pending=9,failed_requests=0)
    rows=read_jsonl(run/'responses.jsonl')
    assert len(rows)==1 and rows[0]['status']=='generated'
    assert rows[0]['request_id']==error['request_id']==jobs[0]['request_id']
    store=ResponseStore(path)
    with store.connection() as db:
        archived=db.execute('SELECT record FROM response_attempts').fetchall()
    assert len(archived)==1 and json.loads(archived[0][0])==error
    # Restore an interrupted old export: import must not undo the successful retry.
    write_jsonl(run/'responses.jsonl',[error])
    store.import_run(run);store.export_run(run)
    assert read_jsonl(run/'responses.jsonl')==rows
    output=capsys.readouterr().out
    assert '401' in output and 'OpenAI rejected' in output
    assert 'must-not-appear-secret' not in output
