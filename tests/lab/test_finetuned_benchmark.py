"""Benchmark checks without model downloads or teacher calls."""
import json
from types import SimpleNamespace

import pytest

from research.steering_experimentation import finetuned_benchmark as benchmark
from secondthought.lab.synthetic import read_jsonl, write_jsonl


def test_production_settings_failures_and_resumption(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    for folder in ['formalize-t5', 't5-small-paradetox', 'both-t5']:
        path = root / 'models' / folder
        path.mkdir(parents=True)
        for name in ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json']:
            (path / name).write_text('fixture')
    runtime_code = root / 'src/secondthought/t5_rewriter.py'
    runtime_code.parent.mkdir(parents=True)
    runtime_code.write_text('fixture')
    monkeypatch.setattr(benchmark, 'ROOT', root)
    calls = []

    class Runtime:
        def __init__(self, steps, **settings):
            self.settings = settings
            calls.append((steps, settings))

        def rewrite(self, text):
            if self.settings['max_input_tokens'] == 64:
                raise ValueError('Input exceeds token budget')
            return SimpleNamespace(rewritten_text='Please send the report by 3 PM.')

    monkeypatch.setattr(benchmark, 'T5Rewriter', Runtime)
    dataset = tmp_path / 'inputs.jsonl'
    write_jsonl(dataset, [dict(id='one', original_text='send the report by 3 PM')])
    out = tmp_path / 'results'
    out.mkdir()
    benchmark.generate(dataset, out)
    rows = read_jsonl(out / 'generations.jsonl')
    assert len(rows) == 6
    assert rows[0]['system'] == 'copy'
    assert rows[0]['rewritten_text'] == 'send the report by 3 PM'
    rejected = next(row for row in rows if row['system'] == 'formal_only')
    assert rejected['generation_status'] == 'rejected'
    assert rejected['rewritten_text'] == ''
    assert calls[-1][1]['facts_guard'] is True
    assert len(calls[-1][0]) == 2
    assert all(settings['num_beams'] == 4 for _, settings in calls)
    benchmark.generate(dataset, out)
    assert len(calls) == 5
    assert len(read_jsonl(out / 'generations.jsonl')) == 6
    (root / 'models/both-t5/config.json').write_text('changed checkpoint')
    with pytest.raises(ValueError, match='checkpoint changed'):
        benchmark.generate(dataset, out)


def test_comparison_uses_common_inputs_and_keeps_failure_coverage(tmp_path):
    rows = []
    for split in ['development', 'test']:
        for system in benchmark.SYSTEMS:
            for index in range(2):
                success = not (system['id'] == 'formal_only' and index == 1)
                rows.append(dict(
                    id=f'{split}-{index}', family=f'family-{index}', split=split,
                    system=system['id'], generation_success=success,
                    formality_rewritten=.8 if success else None,
                    formality_gain=.2 if success else None,
                    semantic_similarity=.9 if success else None,
                    toxicity_rewritten=.01 if success else None,
                    critical_value_preserved_count=int(success), critical_value_count=1,
                    critical_value_exact=success, required_term_recall=float(success),
                    edit_ratio=.2, length_ratio=1., word_overlap=.8, exact_match=False,
                    register_marker_count=0 if success else None,
                    repeated_trigram_fraction=0., generation_seconds=.1,
                ))
    write_jsonl(tmp_path / 'scored.jsonl', rows)
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(dataset_sha256='fixture')))
    benchmark.plots(tmp_path)
    import csv
    with (tmp_path / 'summary.csv').open() as stream:
        summary = list(csv.DictReader(stream))
    common = [r for r in summary if r['split'] == 'test' and r['cohort'] == 'common_success']
    assert all(r['n_total'] == '1' for r in common)
    coverage = next(r for r in summary if r['split'] == 'test' and
                    r['cohort'] == 'all_inputs' and r['system'] == 'formal_only' and
                    r['metric'] == 'generation_success')
    assert float(coverage['mean']) == .5
    assert coverage['n_total'] == '2'
    assert (tmp_path / 'test-model-comparison.png').is_file()
    assert len(read_jsonl(tmp_path / 'generation-failures.jsonl')) == 2
