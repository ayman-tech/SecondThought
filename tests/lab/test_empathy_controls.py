import csv
import json

import pytest

from research.steering_experimentation.empathy.controlled_pairs import (
    audit, plan, prepare_reviewed, review_sheet, JUDGMENTS,
)
from secondthought.lab.synthetic import read_jsonl, write_jsonl


def experiment(tmp_path):
    sources = tmp_path / 'sources.jsonl'
    write_jsonl(sources, [dict(id=f'case-{i}', family=f'family-{i}',
        original=f'Your workload is heavy. Send the report for case {i} today.',
        required_terms=['today']) for i in range(12)])
    run = tmp_path / 'run'
    manifest, requests = plan(sources, run)
    rows = []
    for request in requests:
        i = request['scenario_id'].split('-')[1]
        rows.append(dict(request_id=request['request_id'], experiment_id=manifest['experiment_id'], status='generated',
            output=dict(low=f'Your workload is heavy. Send the report for case {i} today.',
                        high=f'Despite your heavy workload, I need the report for case {i} today.')))
    write_jsonl(run/'responses.jsonl', rows)
    return run


def approve(path):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    for row in rows:
        row.update({key: 'yes' for key in JUDGMENTS}, decision='approve')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_original_to_empathy_pairs_keep_sources_and_exclude_reserved_test(tmp_path):
    run = experiment(tmp_path)
    assert all(not row['flags'] for row in audit(run))
    review = review_sheet(run)
    approve(review)
    output = tmp_path/'prepared'
    summary = prepare_reviewed(run, review, output)
    assert summary['accepted'] == 12
    rows = read_jsonl(output/'empathy/accepted.jsonl')
    originals = {row['original'] for row in audit(run)}
    assert all(row['source'] in originals for row in rows)
    assert all(row['split'] != 'test' for row in read_jsonl(output/'empathy/pairs.jsonl'))
    assert not (output/'neutral_control').exists()
    assert not (output/'total_rewrite').exists()
    metadata = json.loads((output/'empathy/pairs.metadata.json').read_text())
    assert metadata['orientation'] == 'empathetic_minus_original'
    assert prepare_reviewed(run, review, output) == summary
    (output/'empathy/pairs.jsonl').write_text('modified')
    with pytest.raises(ValueError, match='files changed'):
        prepare_reviewed(run, review, output)


def test_teacher_must_copy_original_exactly(tmp_path):
    run = experiment(tmp_path)
    responses = read_jsonl(run/'responses.jsonl')
    responses[0]['output']['low'] += ' '
    write_jsonl(run/'responses.jsonl', responses)
    assert 'original_was_changed' in audit(run)[0]['flags']


def test_unreviewed_or_modified_text_cannot_be_exported(tmp_path):
    run = experiment(tmp_path)
    review = review_sheet(run)
    with pytest.raises(ValueError, match='explicit'):
        prepare_reviewed(run, review, tmp_path/'unreviewed')
    approve(review)
    rows = read_jsonl(run/'responses.jsonl')
    rows[0]['output']['high'] += ' Please.'
    write_jsonl(run/'responses.jsonl', rows)
    with pytest.raises(ValueError, match='changed'):
        prepare_reviewed(run, review, tmp_path/'stale')
    assert not (tmp_path/'stale').exists()
    with pytest.raises(ValueError, match='exists'):
        review_sheet(run)


def test_stock_prefix_length_and_number_confounds_are_flagged(tmp_path):
    run = experiment(tmp_path)
    rows = read_jsonl(run/'responses.jsonl')
    rows[0]['output']['high'] = 'I understand your feelings. Please send 999 reports.'
    write_jsonl(run/'responses.jsonl', rows)
    flags = audit(run)[0]['flags']
    assert 'length_confound' in flags
    assert 'stock_prefix' in flags
    assert 'changes_original_numbers' in flags
    assert 'courtesy_mismatch' in flags


def test_changed_plan_and_pending_requests_are_rejected(tmp_path):
    run = experiment(tmp_path)
    sources = tmp_path/'sources.jsonl'
    rows = read_jsonl(sources)
    rows[0]['original'] += ' Please.'
    write_jsonl(sources, rows)
    with pytest.raises(ValueError, match='fresh run'):
        plan(sources, run)
    responses = read_jsonl(run/'responses.jsonl')[:-1]
    write_jsonl(run/'responses.jsonl', responses)
    review = review_sheet(run)
    approve(review)
    with pytest.raises(ValueError, match='Finish generation'):
        prepare_reviewed(run, review, tmp_path/'pending')
