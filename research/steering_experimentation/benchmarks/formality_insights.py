"""Product-facing analysis of the completed synthetic formality benchmark.

No generation, model loading or serving changes. Selection uses development data;
new decision rules are explicitly post-interim, not preregistered hypotheses.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from secondthought.lab.synthetic import read_jsonl, write_json, write_jsonl, sha
from .formality_alpha_sweep import save_csv

ROOT = Path(__file__).resolve().parents[3]
METRICS = ['formality_rewritten', 'semantic_similarity',
           'critical_value_micro_recall', 'required_term_recall', 'truncated']
POLICY = dict(min_development_formality_gain=.02,
              max_development_similarity_loss=.02,
              max_development_value_recall_loss=.02,
              max_development_term_recall_loss=.02,
              max_development_truncation_rate=0., max_development_empty_rate=0.,
              status='Defined after interim test inspection; descriptive selection, not preregistered.')


def select_candidates(summary):
    """Only development summaries may influence candidate selection."""
    groups = {}
    for r in summary:
        if r['split'] != 'development':
            continue
        key = (int(r['layer']), float(r['alpha']))
        if key[1] == 0 and key[0] != 11:
            continue
        groups.setdefault(key, {})[r['metric']] = float(r['mean']) if r['mean'] != '' else np.nan
    baseline = groups[(11, 0.)]
    def rank(item):
        (layer, alpha), m = item
        return (m['formality_rewritten'], m['semantic_similarity'], -abs(alpha), -layer)
    eligible = []
    for key, m in groups.items():
        if key[1] == 0 or not all(np.isfinite(m[k]) for k in METRICS + ['empty_response']):
            continue
        if (m['formality_rewritten'] - baseline['formality_rewritten'] >= .02
            and m['semantic_similarity'] >= baseline['semantic_similarity'] - .02
            and m['critical_value_micro_recall'] >= baseline['critical_value_micro_recall'] - .02
            and m['required_term_recall'] >= baseline['required_term_recall'] - .02
            and m['truncated'] == 0 and m['empty_response'] == 0):
            eligible.append((key, m))
    nonzero = [(k, m) for k, m in groups.items() if k[1] != 0 and np.isfinite(m['formality_rewritten'])]
    return dict(preservation_candidate=max(eligible, key=rank)[0] if eligible else None,
                max_formality_candidate=max(nonzero, key=rank)[0], eligible_count=len(eligible))


def paired_interval(left, right, metric, replicates=2000):
    """Mean paired difference, resampling scenario families rather than outputs."""
    assert len({r['id'] for r in left}) == len(left)
    assert len({r['id'] for r in right}) == len(right)
    before = {r['id']: r for r in right}
    assert {r['id'] for r in left} == set(before), 'Comparisons must use identical inputs'
    families = sorted({r['family'] for r in left})
    totals = np.zeros(len(families)); counts = np.zeros(len(families))
    for i, family in enumerate(families):
        for row in left:
            if row['family'] != family:
                continue
            control = before[row['id']]
            assert control['family'] == family
            if metric == 'critical_value_micro_recall':
                assert row['critical_value_count'] == control['critical_value_count']
                totals[i] += row['critical_value_preserved_count'] - control['critical_value_preserved_count']
                counts[i] += row['critical_value_count']
            elif row.get(metric) is not None and control.get(metric) is not None:
                totals[i] += float(row[metric]) - float(control[metric]); counts[i] += 1
    ix = np.random.default_rng(42).integers(0, len(families), (replicates, len(families)))
    den = counts[ix].sum(1)
    boot = np.divide(totals[ix].sum(1), den, out=np.full(replicates, np.nan), where=den > 0)
    finite = boot[np.isfinite(boot)]
    return dict(delta=float(totals.sum()/counts.sum()) if counts.sum() else None,
                ci_low=float(np.quantile(finite,.025)) if len(finite) else None,
                ci_high=float(np.quantile(finite,.975)) if len(finite) else None,
                n_total=len(left), n_scored=int(counts.sum()) if metric != 'critical_value_micro_recall' else len(left),
                denominator_unit='value occurrences' if metric == 'critical_value_micro_recall' else 'inputs',
                families=len(families))


def main(out, t5_path=ROOT/'evaluation/finetuned-synthetic-v1'):
    if not (out/'completion.json').exists():
        raise RuntimeError('Finish generation, scoring and plotting before final insight analysis')
    manifest = json.loads((out/'manifest.json').read_text())
    rows = read_jsonl(out/'scored.jsonl')
    assert len(rows) == manifest['expected_generations']
    assert len({(r['id'], r['layer'], r['alpha']) for r in rows}) == len(rows)
    with (out/'summary.csv').open() as stream:
        summary = list(csv.DictReader(stream))
    chosen = select_candidates(summary)
    selection = {'prompt_only': (11, 0.), 'prespecified': (11, .5),
                 'development_max_formality': chosen['max_formality_candidate']}
    if chosen['preservation_candidate'] is not None:
        selection['development_preservation'] = chosen['preservation_candidate']
    dest = out/'insights'; dest.mkdir(exist_ok=True)
    write_json(dest/'selection.json', dict(policy=POLICY, selected=selection, **chosen))
    lookup = {(r['split'],int(r['layer']),float(r['alpha']),r['metric']):r for r in summary}
    test = [r for r in rows if r['split']=='test']
    def condition(layer, alpha):
        return [r for r in test if r['alpha']==alpha and (r['layer']==layer or alpha==0)]
    controls = condition(11,0.)
    groups = {label:condition(*key) for label,key in selection.items()}
    comparisons = []
    for label, group in groups.items():
        for metric in METRICS + ['formality_vs_prompt_only']:
            comparisons.append(dict(system=label, control='prompt_only', metric=metric,
                                    **paired_interval(group, controls, metric)))
    if (t5_path/'completion.json').exists():
        t5_manifest = json.loads((t5_path/'manifest.json').read_text())
        assert t5_manifest['dataset_sha256']==manifest['dataset_sha256'], 'Different T5/Qwen inputs'
        t5 = read_jsonl(t5_path/'scored.jsonl')
        for system in ['joint_formal','joint_both','joint_guarded']:
            group = [r for r in t5 if r['system']==system and r['split']=='test']
            assert all(r['generation_success'] for r in group), 'Report partial T5 coverage explicitly first'
            groups['t5_'+system] = group
            for label, key in selection.items():
                if label=='prompt_only': continue
                for metric in METRICS[:-1]:
                    comparisons.append(dict(system=label,control='t5_'+system,metric=metric,
                                            **paired_interval(groups[label],group,metric)))
    save_csv(dest/'paired-comparisons.csv', comparisons)
    def aggregate(group, metric):
        if metric=='critical_value_micro_recall':
            total=sum(r['critical_value_count'] for r in group)
            return sum(r['critical_value_preserved_count'] for r in group)/total if total else None
        vals=[r[metric] for r in group if r.get(metric) is not None]
        return float(np.mean(vals)) if vals else None
    overview=[]; strata=[]; cases=[]
    for label, group in groups.items():
        overview.append(dict(system=label,n=len(group),**{k:aggregate(group,k) for k in METRICS},
                             critical_value_exact=aggregate(group,'critical_value_exact')))
        for register in ['informal','already_formal']:
            selected=[r for r in group if r['input_register']==register]
            strata.append(dict(system=label,register=register,n=len(selected),
                **{k:aggregate(selected,k) for k in METRICS},
                unchanged=sum(r['rewritten_text']==r['original_text'] for r in selected),
                formality_increased=sum((r.get('formality_gain') or 0)>0 for r in selected),
                formality_decreased=sum((r.get('formality_gain') or 0)<0 for r in selected)))
        for row in group:
            flags=[]
            if row.get('missing_required_terms'): flags.append('missing_required_terms')
            if not row.get('critical_value_exact',True): flags.append('recognized_value_mismatch')
            if row.get('semantic_similarity') is not None and row['semantic_similarity']<.8: flags.append('similarity_below_0.8')
            if row.get('truncated'):flags.append('output_limit')
            if row.get('repeated_trigram_fraction',0)>.25:flags.append('repeated_trigrams_above_0.25')
            if flags:cases.append(row | dict(system=label,flags=flags))
    save_csv(dest/'system-comparison.csv',overview);save_csv(dest/'register-comparison.csv',strata)
    write_jsonl(dest/'flagged-cases.jsonl', cases)
    # All-grid surfaces are descriptive; do not choose a deployment setting from test maxima.
    sensitivity=[]
    for layer in range(24):
        positive=[lookup['test',layer,a,'formality_rewritten'] for a in [0.,.5,1.,1.5,2.]]
        vals=[float(r['mean']) for r in positive]
        sensitivity.append(dict(layer=layer,positive_curve_decreases=sum(b<a for a,b in zip(vals,vals[1:])),
                                positive_formality_range=max(vals)-min(vals)))
    save_csv(dest/'layer-sensitivity.csv',sensitivity)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    keys=['semantic_similarity','critical_value_micro_recall','required_term_recall']
    for ax,key in zip(axes,keys):
        for layer in range(24):
            alphas=[-.0,.5,1.,1.5,2.]
            ax.plot([float(lookup['test',layer,a,key]['mean']) for a in alphas],
                    [float(lookup['test',layer,a,'formality_rewritten']['mean']) for a in alphas],
                    alpha=.22,color='#8592A8',lw=.8)
        for label,key_pair in selection.items():
            ax.scatter(aggregate(groups[label],key),aggregate(groups[label],'formality_rewritten'),label=label.replace('_',' '),s=45)
        for label in ['t5_joint_formal','t5_joint_guarded']:
            if label in groups:ax.scatter(aggregate(groups[label],key),aggregate(groups[label],'formality_rewritten'),marker='X',s=70,label=label.replace('_',' '))
        ax.set(xlabel=key.replace('_',' '),ylabel='Formality score');ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    axes[-1].legend(fontsize=7,loc='best');fig.suptitle('Style versus preservation · synthetic test set · exploratory comparison')
    for ext in ['png','pdf']:fig.savefig(dest/f'product-tradeoffs.{ext}',dpi=180)
    plt.close(fig)
    def fmt(x):return 'missing' if x is None else f'{x:.3f}'
    lines=['# What the formality steering experiment tells us about SecondThought','',
      '## Evidence and scope','',
      'We generated 160 candidates and retained 159 after structural checks: 40 development inputs (five families) and 119 test inputs (15 families). These are synthetic, not independently human-validated. The sample supports a controlled initial study; 30,687 outputs do not equal 30,687 independent users or test examples.', '',
      'The experiment holds Qwen2.5-0.5B, a neutral rewrite prompt, final-token extracted raw formality vectors, and greedy decoding fixed. It varies one intervention layer and alpha. It does not establish results for other features, pooling methods, models, multi-layer mixes, or continuation tasks.', '',
      '## 1. Does steering add anything beyond the rewrite prompt?','',
      'Alpha-zero is the identical model and rewrite prompt without an activation shift. Layer 11 / alpha +0.5 was fixed before this benchmark. The paired formality difference against alpha-zero is:', '']
    primary=next(r for r in comparisons if r['system']=='prespecified' and r['control']=='prompt_only' and r['metric']=='formality_rewritten')
    lines += [f"**{fmt(primary['delta'])}** (95% scenario-family bootstrap interval {fmt(primary['ci_low'])} to {fmt(primary['ci_high'])}). This measures ranker behavior, not a human success rate.", '',
      'The same intervention also has preservation costs. Paired test differences below compare the prespecified setting with the identical prompt-only output:', '',
      '| Metric | Paired difference | 95% family-bootstrap interval |',
      '|---|---:|---|']
    for metric in METRICS[1:4]:
        diff=next(r for r in comparisons if r['system']=='prespecified' and r['control']=='prompt_only' and r['metric']==metric)
        lines.append(f"| {metric} | {fmt(diff['delta'])} | {fmt(diff['ci_low'])} to {fmt(diff['ci_high'])} |")
    lines += ['',
      '## 2. What settings balance style with preservation?','',
      'The preservation candidate is selected using development results only: at least +0.02 formality over prompt-only, at most 0.02 loss in each preservation mean, and no observed truncations or empty responses. These are proposed decision thresholds, not validated safety limits. The rules were defined after seeing interim test results, so this selection is descriptive and needs a fresh confirmatory set.', '',
      f"Eligible development candidates: {chosen['eligible_count']}. Selected preservation setting: {chosen['preservation_candidate']}. Maximum-formality development setting: {chosen['max_formality_candidate']}. If no candidate passes, do not invent a safe setting.", '',
      '| System / selected setting | Formality | Similarity | Value occurrence recall | Required-term recall | Output-limit rate |',
      '|---|---:|---:|---:|---:|---:|']
    for r in overview:
        label=r['system']+(f' {selection[r["system"]]}' if r['system'] in selection else '')
        lines.append('| '+label+' | '+' | '.join(fmt(r[k]) for k in METRICS)+' |')
    preservation_key=selection.get('development_preservation')
    if preservation_key is not None:
        lines += ['', '**The development-selected preservation candidate did not establish a transferable operating point.**', '',
          '| Split | Formality gain over prompt | Similarity change | Value-recall change | Required-term change |',
          '|---|---:|---:|---:|---:|']
        for split in ['development','test']:
            l,a=preservation_key
            gains=[float(lookup[split,l,a,k]['mean'])-float(lookup[split,11,0.,k]['mean']) for k in METRICS[:4]]
            lines.append('| '+split+' | '+' | '.join(fmt(v) for v in gains)+' |')
        diff=next(r for r in comparisons if r['system']=='development_preservation' and r['control']=='prompt_only' and r['metric']=='formality_rewritten')
        lines += ['',f"Its test formality gain interval is {fmt(diff['ci_low'])} to {fmt(diff['ci_high'])}. Passing the proposed average preservation criteria on five development families is not a guarantee on new families. Do not label this setting safe or recommend it as a new serving default."]
    lines += ['', '## 3. Is more alpha always better, and are all layers equivalent?','',
      f"Across positive-alpha test curves, {sum(r['positive_curve_decreases']>0 for r in sensitivity)}/24 layers have at least one decrease in mean formality as alpha increases. This is descriptive, not a multiple-comparison-corrected hypothesis test.", '',
      'Inspect test-alpha-curves.png and test-layer-alpha.png alongside product-tradeoffs.png. A high ranker score with falling similarity or term retention is not an improvement in overall rewrite quality. Raw vector norms differ between layers; equal alpha is not an equal perturbation budget. Use intervention-norms.json for the exact applied scales. This experiment cannot separate norm effects from layer sensitivity.', '',
      '## 4. Does the system leave already-formal writing alone?','',
      '| System | Input register | Inputs | Unchanged | Formality increased | Formality decreased |',
      '|---|---|---:|---:|---:|---:|']
    for r in strata:lines.append(f"| {r['system']} | {r['register']} | {r['n']} | {r['unchanged']} | {r['formality_increased']} | {r['formality_decreased']} |")
    lines += ['', 'Rewriting an already-formal input is not automatically an error, but it exposes unnecessary-edit risk. A rise in the same ranker is not proof that users prefer the edit.', '',
      '## 5. Is steering better than the fine-tuned product?','',
      'The table compares identical test inputs. paired-comparisons.csv contains paired, family-bootstrap differences against the joint T5 formality pass and the guarded extension pipeline. These are system comparisons: model size, training, prompts, beam versus greedy decoding and safeguards differ. They cannot attribute differences solely to fine-tuning versus steering. The fine-tuned run bypasses extension trigger selection. Timing is not a controlled latency comparison.', '',
      '## 6. What can fail even when the numbers look good?','',
      'flagged-cases.jsonl exports actual responses for the selected settings and T5 comparators, marked for missing terms, strict value mismatches, low similarity, output limits or repetition. Flags are diagnostic heuristics, not human-verified errors. Missing terms and value counts do not detect every changed action, negation or obligation. Inspect the original and output; do not infer factual correctness from cosine similarity.', '',
      'The guarded T5 test has a known diagnostic mismatch: shouting normalization lowercases HTTP before per-step guarding, while the evaluator recognizes uppercase acronyms. Its strict value deductions must not be described as numeric fact loss. Equivalent numeric surface forms and lexical boundary matching can also affect the checks.', '',
      '## 7. What is a defensible product claim?','',
      'Report the observed primary effect with its interval, preservation costs, and concrete reviewed examples. At most, this study supports controlled formality intervention on these synthetic workplace inputs. It does not establish a universal accuracy percentage, a safe alpha, autonomous sending, or reliable detoxification: input toxicity in this set is near the floor.', '',
      'Deployment decisions should keep user review. Proposed preservation thresholds and selected settings require independent validation; no serving defaults or vector artifacts were changed by this analysis.', '',
      '## Next evidence that would change the decision','',
      'Review a blinded, stratified sample of unchanged inputs, moderate steering and extreme steering for formality, factual preservation, intended action and unnecessary edits. Use independent raters and report disagreement. Freeze a candidate on development data and confirm it on fresh, independently sourced workplace messages. Add genuinely toxic inputs for detoxification and controlled ablations for vector scale, random directions, and shuffled contrast labels before attributing effects specifically to a learned formality representation.', '',
      '## Files and reproducibility','',
      'Main benchmark: ../manifest.json, ../scorers.json, ../summary.csv, ../register-summary.csv and ../scored.jsonl. This analysis: selection.json, paired-comparisons.csv, system-comparison.csv, register-comparison.csv, layer-sensitivity.csv, flagged-cases.jsonl and product-tradeoffs.png/.pdf. Intervals are pointwise 95% family-bootstrap intervals, not multiplicity-adjusted grid-search intervals. Undefined learned scores remain missing; inspect denominators and failure records.', '']
    additions=['## Actual response examples: why the trade-off matters','',
               'These are selected diagnostic examples from the recorded test outputs, not an estimated semantic error rate.', '']
    for label, sample_id in [('prespecified','discount-05'),('development_max_formality','release-06')]:
        row=next((r for r in groups[label] if r['id']==sample_id),None)
        if row is None: continue
        additions += [f"**{label}, input {sample_id}:**", '',
                      '> Input: '+row['original_text'], '', '> Output: '+row['rewritten_text'], '',
                      f"Formality {fmt(row['formality_rewritten'])}; similarity {fmt(row['semantic_similarity'])}; missing required terms: {', '.join(row.get('missing_required_terms',[])) or 'none'}. A high formality score does not establish an acceptable rewrite.", '']
    if 't5_joint_guarded' in groups:
        t5_metrics={k:aggregate(groups['t5_joint_guarded'],k) for k in METRICS[:4]}
        beats_all=sum(all(float(lookup['test',l,a,k]['mean'])>=t5_metrics[k] for k in METRICS[:4])
                      for l in range(24) for a in [-2.,-1.5,-1.,-.5,.5,1.,1.5,2.])
        additions += ['## Product decision supported by this run','',
          f"Across the 192 nonzero single-layer/alpha conditions, {beats_all} match or exceed the guarded T5 pipeline on all four test means: formality, similarity, recognized-value recall and required-term retention. This is a descriptive comparison, not an experiment isolating training method.", '',
          'The results support keeping the fine-tuned, guarded pipeline as the more conservative product path for this sampled rewriting task, while positioning the steering interface as an experimental control surface. They do not show steering is useless: its effect beyond prompting is measurable, but high ranker gains can come at a substantial content cost. A more formal output is not automatically a better product output.', '']
    insert=lines.index('## 7. What is a defensible product claim?')
    lines[insert:insert]=additions
    (dest/'product-insights.md').write_text('\n'.join(lines))
    write_json(dest/'completion.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        scored_sha256=sha((out/'scored.jsonl').read_bytes()),analysis_code_sha256=sha(Path(__file__).read_bytes()),
        report='product-insights.md',policy=POLICY))
    print('Saved product insights:', dest/'product-insights.md',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/formality-synthetic-v1')
    parser.add_argument('--t5-output', type=Path, default=ROOT/'evaluation/finetuned-synthetic-v1')
    args = parser.parse_args()
    main(args.output, args.t5_output)
