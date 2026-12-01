import pytest

from research.steering_experimentation.formality_insights import select_candidates, paired_interval


def summary_rows(split, layer, alpha, formality, similarity=.95, values=.95, terms=.95, truncated=0):
    metrics = dict(formality_rewritten=formality, semantic_similarity=similarity,
                   critical_value_micro_recall=values, required_term_recall=terms,
                   truncated=truncated, empty_response=0)
    return [dict(split=split, layer=str(layer), alpha=str(alpha), metric=k, mean=str(v))
            for k, v in metrics.items()]


def test_selection_ignores_test_champion_and_rejects_preservation_losses():
    rows = summary_rows('development', 11, 0, .6)
    rows += summary_rows('development', 4, 1, .7)
    rows += summary_rows('development', 11, 2, .99, similarity=.8)
    rows += summary_rows('test', 23, 2, 1.)
    result = select_candidates(rows)
    assert result['preservation_candidate'] == (4, 1.)
    assert result['max_formality_candidate'] == (11, 2.)
    assert result['eligible_count'] == 1


def test_no_candidate_is_reported_when_all_settings_fail_constraints():
    rows = summary_rows('development', 11, 0, .6)
    rows += summary_rows('development', 4, 1, .8, truncated=.025)
    assert select_candidates(rows)['preservation_candidate'] is None


def test_pairing_is_by_input_identity_and_families_not_row_order():
    control = [dict(id='a', family='x', score=.4), dict(id='b', family='y', score=.6)]
    treatment = [dict(id='b', family='y', score=.7), dict(id='a', family='x', score=.5)]
    result = paired_interval(treatment, control, 'score')
    assert result['delta'] == pytest.approx(.1)
    assert result['ci_low'] == pytest.approx(.1)
    assert result['ci_high'] == pytest.approx(.1)
    with pytest.raises(AssertionError, match='identical inputs'):
        paired_interval(treatment[:1], control, 'score')


def test_value_recall_uses_occurrence_counts_not_mean_of_input_recalls():
    control = [dict(id='a', family='x', critical_value_count=1, critical_value_preserved_count=1),
               dict(id='b', family='y', critical_value_count=9, critical_value_preserved_count=9)]
    treatment = [control[0] | dict(critical_value_preserved_count=0), control[1]]
    result = paired_interval(treatment, control, 'critical_value_micro_recall')
    assert result['delta'] == pytest.approx(-.1)
    assert result['denominator_unit'] == 'value occurrences'


def test_full_report_checks_matching_t5_data_and_exports_flagged_cases(tmp_path, monkeypatch):
    import json
    from research.steering_experimentation import formality_insights as module
    from research.steering_experimentation.formality_alpha_sweep import save_csv
    from secondthought.lab.synthetic import write_jsonl
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    out = tmp_path / 'sweep'
    out.mkdir()
    rows, summary = [], []
    alphas = [-2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2.]
    for split in ['development', 'test']:
        for layer in range(24):
            for alpha in alphas:
                summary += summary_rows(split, layer, alpha, .6 + .03 * alpha)
                if alpha == 0 and layer != 11:
                    continue
                rows.append(dict(id=split, family=split, split=split,
                    layer=-1 if alpha == 0 else layer, alpha=alpha,
                    formality_rewritten=.6+.03*alpha, formality_gain=.1+.03*alpha,
                    formality_vs_prompt_only=.03*alpha, semantic_similarity=.95,
                    critical_value_count=1, critical_value_preserved_count=1,
                    critical_value_exact=True, required_term_recall=.95,
                    missing_required_terms=['Maya'], truncated=False,
                    input_register='informal', original_text='Maya, send 12 items.',
                    rewritten_text='Please send 12 items.'))
    write_jsonl(out / 'scored.jsonl', rows)
    save_csv(out / 'summary.csv', summary)
    (out / 'completion.json').write_text('{}')
    (out / 'manifest.json').write_text(json.dumps(dict(expected_generations=len(rows), dataset_sha256='fixture')))
    t5 = tmp_path / 'evaluation/finetuned-synthetic-v1'
    t5.mkdir(parents=True)
    (t5 / 'completion.json').write_text('{}')
    (t5 / 'manifest.json').write_text(json.dumps(dict(dataset_sha256='fixture')))
    control = next(r for r in rows if r['split']=='test' and r['alpha']==0)
    write_jsonl(t5 / 'scored.jsonl', [control | dict(system=s, generation_success=True)
        for s in ['joint_formal', 'joint_both', 'joint_guarded']])
    module.main(out)
    assert (out / 'insights/product-insights.md').exists()
    flags = [json.loads(line) for line in (out / 'insights/flagged-cases.jsonl').read_text().splitlines()]
    assert any(r['system']=='t5_joint_guarded' for r in flags)
    assert (out / 'insights/product-tradeoffs.png').exists()
    (t5 / 'manifest.json').write_text(json.dumps(dict(dataset_sha256='different')))
    with pytest.raises(AssertionError, match='Different T5/Qwen inputs'):
        module.main(out)
