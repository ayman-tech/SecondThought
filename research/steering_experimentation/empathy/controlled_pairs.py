"""Empathy-only original-to-rewrite experiment; reuses the existing pair extractor.

Teacher generation stays in synthetic.generate. No model/API calls happen here.
The original endpoint is immutable throughout generation, review and export.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import tempfile

from secondthought.lab.synthetic import (
    Contrast, FeatureDefinition, Scenario, load_plan, make_plan, normalize,
    parse_contrast, read_jsonl, sha, validate_contrast, write_json, write_jsonl,
)

VERSION = 'original-v3'
DEFINITION = dict(
    id='empathy', version=VERSION, label='Empathy',
    low='Copy original_message EXACTLY, preserving every word, capitalization, whitespace and punctuation. Do not rewrite this endpoint.',
    high='A natural empathetic rewrite of the SAME original_message in the SAME speaker voice. Acknowledge only the feelings or circumstances already stated. Preserve the original practical message, facts, speaker and commitments.',
    preserve=['speaker and recipient', 'facts, names and numbers', 'requests and deadlines',
              'negation, refusals and certainty', 'commitments and options'],
    nuisance_controls=[
        'Copy original_message verbatim into low. Generate only high as an empathetic rewrite, never a reply.',
        'Prefer similar length and keep the endpoint word-count ratio within 1.35. Do not systematically make high longer.',
        'Match grammatical quality, formality and courtesy. Keep please in both or neither.',
        'Do not add apologies, promises, help, advice, agreement, or inferred feelings.',
        'Express acknowledgement within the sentence, not a stock introductory phrase.',
        'Avoid stock openings in high such as I understand, I see, For reference, or To be clear; use varied natural wording.',
        'Do not add filler or repeat emotional facts merely to meet the length target.',
    ], min_words=6, max_words=70, max_word_ratio=1.35, scale='unit_l2',
)
REVIEW_FIELDS = ['request_id', 'split', 'original', 'empathetic', 'flags',
                 'meaning_preserved', 'empathy_improved', 'formality_matched',
                 'politeness_matched', 'decision', 'notes']
JUDGMENTS = ['meaning_preserved', 'empathy_improved', 'formality_matched', 'politeness_matched']


def plan(sources, run):
    rows = read_jsonl(sources)
    scenarios = [dict(id=r['id'], family=r['family'],
        task='Copy original_message verbatim into low; write its empathetic rewrite in high. Return only the JSON low/high object, not a reply.',
        context=json.dumps({'original_message': r['original']}, ensure_ascii=False),
        required_terms=r['required_terms']) for r in rows]
    expected = dict(feature=FeatureDefinition.model_validate(DEFINITION).model_dump(),
                    scenarios=scenarios, seed=42, variants=1)
    if not Path(run).exists():
        make_plan(DEFINITION, scenarios, run, seed=42)
    manifest, requests = load_plan(run)
    if manifest['experiment_id'] != sha(expected):
        raise ValueError('Sources/recipe changed; use a fresh run and version.')
    return manifest, requests


def audit(run):
    manifest, requests = load_plan(run)
    jobs = {r['request_id']: r for r in requests}
    scenarios = {s['id']: Scenario.model_validate(s) for s in manifest['configuration']['scenarios']}
    definition = FeatureDefinition.model_validate(manifest['configuration']['feature'])
    path = Path(run) / 'responses.jsonl'
    rows = read_jsonl(path) if path.exists() else []
    if len({r['request_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate response IDs; do not silently select a retry.')
    result = []
    for row in rows:
        job = jobs.get(row.get('request_id'))
        if job is None or row.get('experiment_id') != manifest['experiment_id']:
            raise ValueError('Response belongs to a different experiment.')
        scenario = scenarios[job['scenario_id']]
        original = json.loads(scenario.context)['original_message']
        flags = []
        low = high = ''
        if row.get('status') != 'generated':
            flags.append('generation_error')
        else:
            try:
                pair = parse_contrast(row['output'])
                low, high = pair.low.strip(), pair.high.strip()
            except (ValueError, TypeError):
                flags.append('invalid_json_or_schema')
            else:
                error = validate_contrast(pair, definition, scenario)
                if error:
                    flags.append(error)
                if pair.low != original:
                    flags.append('original_was_changed')
                numbers = lambda t: Counter(re.findall(r'\d+(?:[.,:]\d+)*', t))
                if numbers(high) != numbers(original):
                    flags.append('empathetic_changes_original_numbers')
                if re.match(r'^(i understand|i see|for reference|to be clear)\b', high, re.I):
                    flags.append('empathetic_stock_prefix')
                if bool(re.search(r'\bplease\b', low, re.I)) != bool(re.search(r'\bplease\b', high, re.I)):
                    flags.append('courtesy_mismatch')
        result.append(dict(request_id=job['request_id'], split=job['split'], original=original,
                           empathetic=high, flags='; '.join(flags)))
    return result


def review_sheet(run):
    """Never overwrite human decisions. A fresh sheet is needed after response edits."""
    path = Path(run) / 'review.csv'
    if path.exists():
        raise ValueError('Review sheet exists; preserve it or explicitly archive it before regenerating.')
    rows = audit(run)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def prepare_reviewed(run, review, output):
    """Export reviewed original-to-empathetic pairs for the existing extractor.

    Both endpoints must be split-isolated, including reserved test text.
    Decisions bind to exact teacher text; edits need a new response/review version.
    """
    run, review, output = Path(run), Path(review), Path(output)
    manifest, requests = load_plan(run)
    actual = {r['request_id']: r for r in audit(run)}
    with review.open(newline='', encoding='utf-8') as stream:
        decisions = list(csv.DictReader(stream))
    ids = [r['request_id'] for r in decisions]
    if len(ids) != len(set(ids)) or set(ids) != set(actual) or set(ids) != {r['request_id'] for r in requests}:
        raise ValueError('Finish generation and review exactly one row for every planned request.')
    selected = []
    for decision in decisions:
        row = actual[decision['request_id']]
        if any(decision[k] != row[k] for k in row):
            raise ValueError('Review text/flags changed; create a new review sheet after editing responses.')
        if decision['decision'] not in ('approve', 'reject'):
            raise ValueError('Each row needs an explicit approve/reject decision.')
        if decision['decision'] == 'reject':
            continue
        if row['flags'] or any(decision[k].strip().casefold() != 'yes' for k in JUDGMENTS):
            raise ValueError('Approved pairs need clear structural checks and four affirmative review judgments.')
        selected.append(row)
    counts = Counter(r['split'] for r in selected)
    if counts['extraction'] < 2 or counts['heldout'] < 2 or counts['test'] < 2:
        raise ValueError('Need at least two approved messages in each split; do not move families between splits.')
    # Reject exact cross-split leakage through ANY endpoint before making any files.
    partitions = {}
    for row in selected:
        for key in ('original', 'empathetic'):
            text = normalize(row[key])
            if text in partitions and partitions[text] != row['split']:
                raise ValueError('Original or rewrite text crosses splits.')
            partitions[text] = row['split']
    jobs = {r['request_id']: r for r in requests}
    output.parent.mkdir(parents=True, exist_ok=True)
    binding = dict(preparation_code_sha256=sha(Path(__file__).read_bytes()),
                   responses_sha256=sha((run/'responses.jsonl').read_bytes()),
                   review_sha256=sha(review.read_bytes()), plan_sha256=sha((run/'plan.json').read_bytes()))
    if output.exists():
        saved = json.loads((output/'summary.json').read_text())
        if any(saved.get(key) != value for key, value in binding.items()):
            raise ValueError('Responses, review or preparation code changed; use a new output version.')
        hashes = saved.get('files_sha256', {})
        expected = {f'{name}/{filename}' for name in ('empathy',)
                    for filename in ('accepted.jsonl', 'evaluation.jsonl', 'pairs.jsonl', 'pairs.metadata.json')}
        if set(hashes) != expected or any(not (output/key).is_file() or sha((output/key).read_bytes()) != value
                                        for key, value in hashes.items()):
            raise ValueError('Saved prepared files changed; restore them or use a new output version.')
        return saved
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / 'prepared'
        staging.mkdir()
        for name, source, target in [('empathy', 'original', 'empathetic')]:
            folder = staging / name
            folder.mkdir()
            pairs = [dict(source=r[source], target=r[target], group=sha(jobs[r['request_id']]['family']),
                          row_id=r['request_id'], split=r['split']) for r in selected]
            write_jsonl(folder/'accepted.jsonl', pairs)
            write_jsonl(folder/'evaluation.jsonl', [r for r in pairs if r['split'] == 'test'])
            write_jsonl(folder/'pairs.jsonl', [r for r in pairs if r['split'] != 'test'])
            write_json(folder/'pairs.metadata.json', dict(feature='empathy',
                experiment_id=manifest['experiment_id'], pairs_sha256=sha((folder/'pairs.jsonl').read_bytes()),
                dataset='Reviewed original-to-empathetic rewrites original-v3', orientation=f'{target}_minus_{source}',
                pair_construction=f'{target} minus {source}; original endpoint copied verbatim',
                split_policy='scenario-family split before generation; test excluded',
                definition=manifest['configuration']['feature'], input_checksums=binding,
                limitations='Small synthetic pilot; human review is not an independent benchmark.'))
        write_json(staging/'summary.json', dict(accepted=len(selected), rejected=len(decisions)-len(selected),
            split_counts=dict(counts), review='explicit_human_judgments',
            files_sha256={str(p.relative_to(staging)):sha(p.read_bytes()) for p in staging.glob('*/*')}, **binding))
        staging.rename(output)
    return json.loads((output/'summary.json').read_text())


# Quick scale experiment: same two endpoints and extractor, no mandatory CSV review.
def quick_plan(run, sources=None):
    sources = Path(sources or Path(__file__).with_name('quick_sources_v1.jsonl'))
    rows = read_jsonl(sources)
    if len(rows) != 100:
        raise ValueError('The quick recipe requires 100 fixed originals.')
    definition = dict(DEFINITION, version=Path(run).name.removeprefix('empathy-'), max_word_ratio=1.5,
        nuisance_controls=[rule.replace('1.35','1.5') for rule in DEFINITION['nuisance_controls']])
    scenarios = [dict(id=r['id'], family=r['family'],
        task='Copy original_message verbatim into low; write its empathetic rewrite in high. Return only the JSON low/high object, not a reply.',
        context=json.dumps({'original_message':r['original']}, ensure_ascii=False),
        required_terms=r['required_terms']) for r in rows]
    if not Path(run).exists():
        make_plan(definition, scenarios, run, extraction_only=True)
    manifest, requests = load_plan(run)
    expected = dict(feature=FeatureDefinition.model_validate(definition).model_dump(),
        scenarios=scenarios, seed=42, variants=1,
        split_policy='all_generated_pairs_for_extraction_external_holdout')
    if sha(expected) != manifest['experiment_id']:
        raise ValueError('Quick recipe changed; choose a fresh run/version.')
    return manifest, requests


def prepare_quick(run, base_pairs, mode='synthetic'):
    """Use every structurally valid generated pair; retain EPITOME's external holdout."""
    from research.steering_experimentation.extract_lab_vectors import load_prepared_pairs, validate_split, Pair
    run, base_pairs = Path(run), Path(base_pairs)
    manifest, requests = quick_plan(run)
    if mode not in ('synthetic', 'mixed'):
        raise ValueError('Choose synthetic or mixed data.')
    checked = audit(run)
    if {r['request_id'] for r in checked} != {r['request_id'] for r in requests}:
        raise ValueError('Finish the 100 generation attempts before extraction.')
    # These two remain warnings for rapid experimentation, rather than review gates.
    warnings = {'empathetic_stock_prefix', 'courtesy_mismatch'}
    accepted, rejected, warning_rows = [], [], []
    jobs = {r['request_id']:r for r in requests}
    for row in checked:
        flags = set(row['flags'].split('; ')) if row['flags'] else set()
        if flags - warnings:
            rejected.append(dict(request_id=row['request_id'], reasons=sorted(flags-warnings)))
            continue
        if flags:
            warning_rows.append(dict(request_id=row['request_id'], warnings=sorted(flags)))
        accepted.append(dict(source=row['original'], target=row['empathetic'], split='extraction',
            group=sha('synthetic:'+jobs[row['request_id']]['family']), row_id=row['request_id']))
    baseline_train, baseline_holdout, baseline_metadata = load_prepared_pairs(base_pairs, 'empathy')
    pairs = ([dict(source=p.source,target=p.target,group=p.group,row_id='epitome:'+p.row_id,split='extraction')
              for p in baseline_train] if mode == 'mixed' else []) + accepted
    # Stable deduplication; never put a training example into the external holdout.
    seen = set()
    extraction = []
    for row in pairs:
        key = normalize(row['source'])
        if key not in seen:
            seen.add(key)
            extraction.append(row)
    holdout = [dict(source=p.source,target=p.target,group=p.group,row_id='epitome:'+p.row_id,split='heldout')
               for p in baseline_holdout]
    as_pair = lambda r: Pair(r['source'],r['target'],r['group'],r['row_id'])
    validate_split(list(map(as_pair,extraction)),list(map(as_pair,holdout)))
    text_left = {normalize(r[k]) for r in extraction for k in ('source','target')}
    text_right = {normalize(r[k]) for r in holdout for k in ('source','target')}
    if text_left & text_right or {r['group'] for r in extraction} & {r['group'] for r in holdout}:
        raise ValueError('Training/holdout overlap; do not extract from this mixture.')
    if len(accepted) < 2:
        raise ValueError('Fewer than two valid synthetic pairs; inspect rejected records.')
    binding = dict(mode=mode, experiment_id=manifest['experiment_id'],
        responses_sha256=sha((run/'responses.jsonl').read_bytes()),
        baseline_sha256=sha(base_pairs.read_bytes()),
        baseline_metadata_sha256=sha(base_pairs.with_suffix('.metadata.json').read_bytes()),
        preparation_code_sha256=sha(Path(__file__).read_bytes()))
    output = run/'dataset'/mode
    if output.exists():
        saved = json.loads((output/'summary.json').read_text())
        if saved['binding'] != binding or any(sha((output/k).read_bytes()) != v for k,v in saved['files_sha256'].items()):
            raise ValueError('Prepared data changed; use a new run/version.')
        return output/'pairs.jsonl', saved
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary)/'dataset'
        staging.mkdir()
        write_jsonl(staging/'pairs.jsonl', extraction+holdout)
        write_jsonl(staging/'rejected.jsonl', rejected)
        write_json(staging/'pairs.metadata.json', dict(feature='empathy',
            experiment_id=manifest['experiment_id'], definition=manifest['configuration']['feature'],
            dataset='Synthetic empathy original/rewrite quick test'+(' + EPITOME extraction' if mode=='mixed' else ''),
            pairs_sha256=sha((staging/'pairs.jsonl').read_bytes()), input_checksums=binding,
            pair_construction='empathetic rewrite minus unchanged original; '+mode,
            split_policy='All valid synthetic pairs enter extraction; heldout is existing EPITOME split, unchanged',
            baseline_dataset=baseline_metadata['dataset'],
            limitations='Automatic structural checks, no mandatory human review. EPITOME ordering is an external-domain diagnostic, not synthetic empathy or generation validation.'))
        summary = dict(binding=binding, attempted=len(checked), synthetic_accepted=len(accepted),
            synthetic_rejected=len(rejected), extraction_pairs=len(extraction), heldout_pairs=len(holdout),
            duplicate_sources_removed=len(pairs)-len(extraction), warnings=warning_rows,
            review='structural_checks_only', files_sha256={p.name:sha(p.read_bytes()) for p in staging.iterdir()})
        write_json(staging/'summary.json', summary)
        staging.rename(output)
    return output/'pairs.jsonl', summary
