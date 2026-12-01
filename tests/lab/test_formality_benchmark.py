import json
from collections import Counter

import pytest

from research.steering_experimentation.formality_benchmark import plan,prepare
from secondthought.lab.synthetic import write_jsonl


def complete_fake_teacher(out):
    manifest,requests=plan(out)
    scenarios={s['id']:s for s in manifest['configuration']['scenarios']}
    rows=[]
    for job in requests:
        spec=json.loads(scenarios[job['scenario_id']]['context'])
        low=spec['specification']
        high=low if spec['input_register']=='already_formal' else 'Please '+low
        rows.append(dict(request_id=job['request_id'],experiment_id=manifest['experiment_id'],
            status='generated',output=json.dumps(dict(low=low,high=high))))
    write_jsonl(out/'teacher/responses.jsonl',rows)
    return manifest,requests,rows


def test_scenario_families_are_disjoint_and_plan_immutable(tmp_path):
    manifest,requests=plan(tmp_path)
    assert Counter(r['split'] for r in requests)=={'development':40,'test':120}
    families={}
    for r in requests:
        families.setdefault(r['family'],set()).add(r['split'])
    assert len(families)==20 and all(len(s)==1 for s in families.values())
    assert plan(tmp_path)[0]['experiment_id']==manifest['experiment_id']
    path=tmp_path/'teacher/requests.jsonl'
    path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError,match='Immutable plan'):
        plan(tmp_path)


def test_already_formal_controls_allow_identity_references(tmp_path):
    complete_fake_teacher(tmp_path)
    prepare(tmp_path)
    summary=json.loads((tmp_path/'dataset-summary.json').read_text())
    assert summary['accepted']==160
    assert summary['register_counts']=={'already_formal':40,'informal':120}
    assert summary['review']=='automated only'


def test_missing_required_name_is_rejected_not_silently_changed(tmp_path):
    _,requests,rows=complete_fake_teacher(tmp_path)
    pair=json.loads(rows[0]['output']);pair['low']=pair['low'].replace('Maya','Someone')
    rows[0]['output']=json.dumps(pair)
    write_jsonl(tmp_path/'teacher/responses.jsonl',rows)
    prepare(tmp_path)
    rejected=[json.loads(x) for x in (tmp_path/'rejected-inputs.jsonl').read_text().splitlines()]
    assert rejected[0]['id']==requests[0]['scenario_id']
    assert rejected[0]['reason']=='required_term_missing'


def test_wrong_experiment_responses_are_rejected(tmp_path):
    _,_,rows=complete_fake_teacher(tmp_path)
    rows[0]['experiment_id']='another-experiment'
    write_jsonl(tmp_path/'teacher/responses.jsonl',rows)
    with pytest.raises(ValueError,match='different experiment'):
        prepare(tmp_path)


def test_scoring_keeps_layer_conditions_and_empty_failures(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import evaluation.evaluation as evaluators
    import secondthought.formality_evaluation as formality
    from research.steering_experimentation.formality_alpha_sweep import score

    calls=[]
    class Scalar:
        model_name='test-scalar'
        def __init__(self,**kwargs):self._model=SimpleNamespace(config=SimpleNamespace(_commit_hash='test'))
        def score(self,texts):
            calls.append(len(texts));return [.5]*len(texts)
    class Similarity:
        model_name='test-similarity'
        def __init__(self,**kwargs):self._model=[SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash='test')))]
        def score_pairs(self,pairs):return [.9]*len(pairs)
    monkeypatch.setattr(evaluators,'DetoxifyToxicityScorer',Scalar)
    monkeypatch.setattr(evaluators,'SentenceTransformerSimilarityScorer',Similarity)
    monkeypatch.setattr(formality,'RobertaFormalityScorer',Scalar)
    source=dict(id='one',original_text='Please send the file.',generated_tokens=4,generation_seconds=.1,finish_reason='stop')
    rows=[source|dict(layer=-1,alpha=0.,rewritten_text='Please send the file.'),
          source|dict(layer=0,alpha=1.,rewritten_text='Send the file.'),
          source|dict(layer=1,alpha=1.,rewritten_text='Send the file.'),
          source|dict(layer=2,alpha=-1.,rewritten_text='')]
    write_jsonl(tmp_path/'generations.jsonl',rows)
    (tmp_path/'manifest.json').write_text(json.dumps(dict(expected_generations=4)))
    score(tmp_path)
    scored=[json.loads(x) for x in (tmp_path/'scored.jsonl').read_text().splitlines()]
    assert len(scored)==4
    assert scored[-1]['empty_response'] and scored[-1]['formality_vs_prompt_only'] is None
    assert scored[1]['semantic_similarity']==scored[2]['semantic_similarity']==.9
    before=list(calls)
    score(tmp_path)
    assert calls==before,'Resume should reuse evaluator-bound pair metrics'
