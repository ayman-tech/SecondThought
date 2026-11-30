import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch

from secondthought.lab.catalog import Catalog
from secondthought.lab.synthetic import read_jsonl, sha, write_json, write_jsonl
from research.steering_experimentation.empathy.controlled_pairs import quick_plan, prepare_quick
from research.steering_experimentation.synthetic_pipeline import main, load_teacher_env

ROOT = Path(__file__).resolve().parents[2]


def base_pairs(tmp_path):
    path = tmp_path/'baseline.jsonl'
    rows = [dict(source=f'This is baseline source {i} with enough words.',
                 target=f'This is changed baseline source {i} with enough words.',
                 group=f'baseline-{i}', row_id=str(i), split='extraction' if i<3 else 'heldout') for i in range(5)]
    write_jsonl(path,rows)
    write_json(path.with_suffix('.metadata.json'),dict(feature='empathy',dataset='EPITOME fixture',pairs_sha256=sha(path.read_bytes())))
    return path


def generated_run(tmp_path):
    run=tmp_path/'empathy-quick'
    manifest,jobs=quick_plan(run)
    scenarios={s['id']:s for s in manifest['configuration']['scenarios']}
    rows=[]
    for job in jobs:
        original=json.loads(scenarios[job['scenario_id']]['context'])['original_message']
        rows.append(dict(request_id=job['request_id'],experiment_id=manifest['experiment_id'],status='generated',
                         output=dict(low=original,high='In view of this, '+original)))
    write_jsonl(run/'responses.jsonl',rows)
    return run


def test_all_100_valid_pairs_enter_extraction_and_mixed_keeps_external_holdout(tmp_path):
    run=generated_run(tmp_path)
    baseline=base_pairs(tmp_path)
    pairs,summary=prepare_quick(run,baseline)
    assert summary['attempted']==100 and summary['synthetic_accepted']==100
    assert summary['extraction_pairs']==100 and summary['heldout_pairs']==2
    assert summary['review']=='structural_checks_only'
    assert {r['split'] for r in read_jsonl(run/'requests.jsonl')}=={'extraction'}
    assert not (run/'review.csv').exists()
    assert prepare_quick(run,baseline)[1]==summary
    mixed,mixed_summary=prepare_quick(run,baseline,'mixed')
    assert mixed_summary['extraction_pairs']==103 and mixed_summary['heldout_pairs']==2
    assert [r for r in read_jsonl(pairs) if r['split']=='heldout']==[r for r in read_jsonl(mixed) if r['split']=='heldout']
    responses=read_jsonl(run/'responses.jsonl');responses[0]['output']['low']+=' Changed.'
    write_jsonl(run/'responses.jsonl',responses)
    with pytest.raises(ValueError,match='changed'):
        prepare_quick(run,baseline)


def test_quick_rejects_invalid_original_and_does_not_silently_train_partial_generation(tmp_path):
    run=generated_run(tmp_path);baseline=base_pairs(tmp_path)
    rows=read_jsonl(run/'responses.jsonl');rows[0]['output']['low']+=' Changed.'
    write_jsonl(run/'responses.jsonl',rows)
    _,summary=prepare_quick(run,baseline)
    assert summary['synthetic_rejected']==1 and summary['synthetic_accepted']==99
    assert 'original_was_changed' in read_jsonl(run/'dataset/synthetic/rejected.jsonl')[0]['reasons']
    write_jsonl(run/'responses.jsonl',rows[:-1])
    with pytest.raises(ValueError,match='Finish the 100'):
        prepare_quick(run,baseline)


def test_env_file_is_data_not_executable_and_never_prints_secrets(tmp_path,monkeypatch,capsys):
    env=tmp_path/'.env'
    env.write_text('OPENAI_API_KEY="sk-fixture-$(never-execute)"\nSYNTHETIC_TEACHER_MODEL="fixture-model"\nIGNORED_SETTING=no\n')
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    monkeypatch.delenv('SYNTHETIC_TEACHER_MODEL',raising=False)
    assert load_teacher_env(env)=='fixture-model'
    assert capsys.readouterr().out==''


def test_two_command_generation_and_all_layer_activation(tmp_path,monkeypatch):
    run=tmp_path/'empathy-quick';baseline=base_pairs(tmp_path)
    env=tmp_path/'.env';env.write_text('OPENAI_API_KEY=sk-test-fixture\nSYNTHETIC_TEACHER_MODEL=teacher-fixture\n')
    monkeypatch.setenv('OPENAI_API_KEY','test')
    monkeypatch.setenv('SYNTHETIC_TEACHER_MODEL','test')
    calls=[]
    class Teacher:
        def __init__(self,**kwargs):self.responses=SimpleNamespace(create=self.create)
        def create(self,**kwargs):
            calls.append(kwargs)
            original=json.loads(json.loads(kwargs['input'])['context'])['original_message']
            return SimpleNamespace(output_text=json.dumps(dict(low=original,high='In view of this, '+original)),
                                   model='teacher-fixture',id=f'response-{len(calls)}',usage=None)
    monkeypatch.setattr('openai.OpenAI',Teacher)
    gen=['pipeline','empathy-generate','--run',str(run),'--base-pairs',str(baseline),'--env-file',str(env)]
    monkeypatch.setattr('sys.argv',gen);assert main()==0
    monkeypatch.setattr('sys.argv',gen);assert main()==0
    assert len(calls)==100
    assert (run/'dataset/synthetic/pairs.jsonl').exists()
    assert (tmp_path/'empathy/responses.sqlite3').exists()
    # Exercise activation against a private copy of the actual catalog.
    serving=tmp_path/'artifacts'
    shutil.copytree(ROOT/'artifacts',serving,ignore=shutil.ignore_patterns('history'))
    original=Catalog.load(serving/'catalog/qwen2_5_0_5b.json',serving)
    import secondthought.lab.catalog as catalog_module
    monkeypatch.setattr(catalog_module,'ARTIFACT_ROOT',serving)
    monkeypatch.setattr(catalog_module,'DEFAULT_MANIFEST',serving/'catalog/qwen2_5_0_5b.json')
    extracts=[]
    def fake_extract(command,**kwargs):
        extracts.append(command)
        pairs=Path(command[command.index('--prepared-pairs')+1])
        output=Path(command[command.index('--output')+1]);output.mkdir(parents=True)
        version=command[command.index('--artifact-version')+1]
        data=torch.load(ROOT/'artifacts/qwen2_5_0_5b_empathy_all_layers_v1.pt',weights_only=True,map_location='cpu')
        data['provenance']=json.loads(pairs.with_suffix('.metadata.json').read_text())
        for candidate in data['candidates'].values():candidate['heldout_pairs']=2
        torch.save(data,output/f'qwen2_5_0_5b_empathy_all_layers_{version}.pt')
    monkeypatch.setattr('research.steering_experimentation.synthetic_pipeline.subprocess.run',fake_extract)
    command=['pipeline','empathy-extract','--run',str(run),'--base-pairs',str(baseline),'--activate','--device','cpu']
    monkeypatch.setattr('sys.argv',command);assert main()==0
    active=Catalog.load(serving/'catalog/qwen2_5_0_5b.json',serving)
    assert not active.issues and active.version!=original.version
    vectors=[v for v in active.spec.vectors if v.feature_id=='empathy']
    assert len(vectors)==48
    assert {(v.layer_index,v.pooling) for v in vectors}=={(i,p) for i in range(24) for p in ('mean','final_token')}
    from uuid import uuid4
    from website.api.schemas import RunRequest
    from website.api.runs import resolve_run
    from secondthought.lab.interventions import compile_interventions, steering_context
    layers=[torch.nn.Identity() for _ in range(24)]
    for v in vectors:
        request=RunRequest(session_id=str(uuid4()),revision=1,model_id=v.model_id,
            input='A fresh message.',task='rewrite',interventions=[dict(vector_id=v.id,strength=0.5)])
        plan,configuration=resolve_run(request,active)
        assert configuration['plan']['interventions'][0]['artifact_sha256']==active.artifacts[v.artifact_id].sha256
        compiled=compile_interventions(active,v.model_id,plan.interventions)
        assert set(compiled)=={v.layer_index}
        original_tensor=torch.zeros(1,2,896)
        with steering_context(layers,compiled):
            actual=layers[v.layer_index](original_tensor)
        expected=active.vector(v.id)*0.5
        torch.testing.assert_close(actual,expected.view(1,1,-1).expand(1,2,-1))
        torch.testing.assert_close(layers[v.layer_index](original_tensor),original_tensor)

    assert {v.id:v.model_dump() for v in active.spec.vectors if v.feature_id!='empathy'}=={
        v.id:v.model_dump() for v in original.spec.vectors if v.feature_id!='empathy'}
    previous=serving/f'catalog/history/qwen2_5_0_5b-{original.version}.json'
    assert Catalog.load(previous,serving).version==original.version
    monkeypatch.setattr('sys.argv',command);assert main()==0
    assert len(extracts)==1
    monkeypatch.setattr('sys.argv',command+['--mode','mixed']);assert main()==0
    mixed=Catalog.load(serving/'catalog/qwen2_5_0_5b.json',serving)
    assert not mixed.issues and mixed.version!=active.version
    assert len(extracts)==2


def test_new_run_name_is_a_new_recipe_identity(tmp_path):
    first,_=quick_plan(tmp_path/'empathy-quick-100-v1')
    second,_=quick_plan(tmp_path/'empathy-quick-100-v2')
    assert first['experiment_id']!=second['experiment_id']


def test_teacher_error_stops_batch_and_is_stored(tmp_path,monkeypatch):
    from secondthought.lab.synthetic import generate
    run=tmp_path/'empathy-quick';quick_plan(run)
    calls=[]
    class Client:
        def __init__(self,**kwargs):self.responses=SimpleNamespace(create=self.create)
        def create(self,**kwargs):
            calls.append(kwargs)
            raise RuntimeError('fake teacher failure')
    monkeypatch.setattr('openai.OpenAI',Client)
    result=generate(run,'responses','fixture',100,response_store=tmp_path/'empathy/responses.sqlite3',stop_on_error=True)
    assert len(calls)==1 and result['pending']==99
    records=read_jsonl(run/'responses.jsonl')
    assert records[0]['status']=='error' and records[0]['error_type']=='RuntimeError'
