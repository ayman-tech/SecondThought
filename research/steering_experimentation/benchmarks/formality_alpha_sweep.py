"""Reproducible generation sweep using the website runtime and existing evaluators.

Run with the evaluation extra installed. Each stage resumes from saved outputs:
python -m research.steering_experimentation.benchmarks.formality_alpha_sweep --stage generate
python -m research.steering_experimentation.benchmarks.formality_alpha_sweep --stage score
python -m research.steering_experimentation.benchmarks.formality_alpha_sweep --stage plot
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from pathlib import Path
from threading import Event

ROOT = Path(__file__).resolve().parents[3]
ALPHAS = [-2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2.]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def generate(out):
    import torch
    from website.api.layers import ExploreRewriter, DEFAULT_MODEL
    from website.api.prompts import TASKS
    from secondthought.lab.interventions import Intervention
    from secondthought.lab.plans import resolve_plan

    torch.manual_seed(42)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    runtime = ExploreRewriter(device=device)
    vector = runtime.catalog.vectors['qwen-formality-l11-final_token-v1']
    data_path = ROOT / 'data/workplace_eval/input.jsonl'
    inputs = read_rows(data_path)
    settings = dict(model=runtime.model_id, model_revision=runtime.model_revision,
        precision=str(next(runtime.model.parameters()).dtype), device=device,
        catalog_version=runtime.catalog.version, vector_id=vector.id,
        artifact_sha256=runtime.catalog.artifacts[vector.artifact_id].sha256,
        layer=11, layer_indexing='zero-based decoder blocks', pooling=vector.pooling,
        scale=vector.scale, raw_norm=vector.raw_norm, feature='formality',
        alphas=ALPHAS, decoding='greedy', seed=42,
        system_prompt=TASKS['rewrite']['system_prompt'], max_new_tokens=128,
        max_input_tokens=2048, timeout_seconds=60,
        dataset=str(data_path.relative_to(ROOT)), dataset_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        input_count=len(inputs), expected_generations=len(inputs)*len(ALPHAS),
        evaluation_scope='Existing workplace development set, not an independent held-out benchmark',
        intervention='Single formality vector at block 11; prompt and generated-token positions; no other feature')
    manifest = out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError('Settings changed: use a new output directory rather than mixing runs')
    manifest.write_text(json.dumps(settings, indent=2)+'\n')
    saved = read_rows(out/'generations.jsonl')
    keys = {(r['id'],r['alpha']) for r in saved}
    assert len(keys)==len(saved), 'Duplicate generation keys'
    for source in inputs:
        for alpha in ALPHAS:
            if (source['id'], alpha) in keys:
                continue
            plan=resolve_plan(runtime.catalog, DEFAULT_MODEL, [Intervention(vector_id=vector.id,strength=alpha)])
            started=time.perf_counter()
            result=runtime.stream_run(plan, source['original_text'], on_text=lambda _:None,
                cancelled=Event(), system_prompt=settings['system_prompt'], max_new_tokens=128,
                max_input_tokens=2048, timeout_seconds=60)
            row=dict(id=source['id'],alpha=alpha,original_text=source['original_text'],
                rewritten_text=result.text,finish_reason=result.finish_reason,
                generated_tokens=result.generated_tokens,generation_seconds=time.perf_counter()-started)
            with (out/'generations.jsonl').open('a') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
            keys.add((source['id'],alpha))
            print(f'{len(keys)}/{len(inputs)*len(ALPHAS)} {source["id"]} alpha={alpha:+g} {result.finish_reason}',flush=True)


def score(out):
    import torch
    from evaluation.evaluation import evaluate_records, DetoxifyToxicityScorer, SentenceTransformerSimilarityScorer
    from secondthought.formality_evaluation import RobertaFormalityScorer, evaluate_formality_records
    rows=read_rows(out/'generations.jsonl')
    manifest=json.loads((out/'manifest.json').read_text())
    assert len(rows)==manifest['expected_generations'], 'Finish generation before scoring'
    assert len({(r['id'],r.get('layer',11),r['alpha']) for r in rows})==len(rows)
    # Keep learned evaluators off the generation device and batch the toxicity model
    # explicitly: its wrapper otherwise puts the entire text list in one batch.
    torch.set_num_threads(4)
    toxicity=DetoxifyToxicityScorer(device='cpu')
    formality=RobertaFormalityScorer(device='cpu')
    similarity=SentenceTransformerSimilarityScorer(device='cpu')
    (out/'scorers.json').write_text(json.dumps(dict(toxicity=toxicity.model_name,
        formality=formality.model_name,similarity=similarity.model_name,
        generation_sha256=hashlib.sha256((out/'generations.jsonl').read_bytes()).hexdigest(),
        evaluation_code_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [ROOT/'src/evaluation/evaluation.py',ROOT/'src/secondthought/formality_evaluation.py']},
        learned_model_commits=dict(formality=getattr(formality._model.config,'_commit_hash',None),
            similarity=getattr(similarity._model[0].auto_model.config,'_commit_hash',None)),
        device='cpu',value_check='evaluation.evaluation.critical_value_metrics',
        notes='Diagnostic model scores; no calibrated guarantee of meaning preservation'),indent=2)+'\n')
    # Cache identical source/output pairs across layers and strengths. The cache
    # is bound to the evaluator implementation and model revisions.
    cache_binding=hashlib.sha256((out/'scorers.json').read_bytes()+Path(__file__).read_bytes()).hexdigest()
    cache_path=out/'pair-metrics-cache.jsonl'
    cache={r['key']:r['metrics'] for r in read_rows(cache_path)}
    pair_key=lambda row: hashlib.sha256(json.dumps([cache_binding,row['original_text'],row['rewritten_text']],ensure_ascii=False).encode()).hexdigest()
    scored=[]
    for start in range(0,len(rows),16):
        chunk=rows[start:start+16]
        unknown={pair_key(row):row for row in chunk if pair_key(row) not in cache}
        nonempty=[(key,row) for key,row in unknown.items() if row['rewritten_text'].strip()]
        if nonempty:
            batch=[row for _,row in nonempty]
            base=evaluate_records(batch,toxicity_scorer=toxicity,similarity_scorer=similarity)
            formal=evaluate_formality_records(batch,formality_scorer=formality)
            for (key,_),b,f in zip(nonempty,base,formal,strict=True):cache[key]=b|f
        for key,row in unknown.items():
            if not row['rewritten_text'].strip():
                cache[key]=evaluate_records([row])[0] | dict(formality_original=None,formality_rewritten=None,
                    formality_gain=None,formality_min_sentence=None,formality_min_sentence_text='',formality_sentence_scores='[]',
                    register_marker_count=0,register_markers='[]',toxicity_original=None,toxicity_rewritten=None,
                    toxicity_reduction=None,toxicity_relative_reduction=None,semantic_similarity=None)
        if unknown:
            with cache_path.open('a') as stream:
                for key in unknown:stream.write(json.dumps(dict(key=key,metrics=cache[key]),ensure_ascii=False)+'\n')
        for row in chunk:
            metrics=cache[pair_key(row)]
            words=re.findall(r'\w+',row['rewritten_text'].lower())
            grams=[tuple(words[i:i+3]) for i in range(max(0,len(words)-2))]
            scored.append(row | metrics | dict(
                register_marker_free=metrics['register_marker_count']==0,
                formality_gain_positive=None if metrics['formality_gain'] is None else metrics['formality_gain']>0,
                repeated_trigram_fraction=1-len(set(grams))/len(grams) if grams else 0.,
                truncated=row['finish_reason']=='length',empty_response=not row['rewritten_text'].strip()))
        print(f'Scored {len(scored)}/{len(rows)}',flush=True)
    baseline={r['id']:r for r in scored if r['alpha']==0}
    for row in scored:
        control=baseline[row['id']]
        delta=lambda key: None if row[key] is None or control[key] is None else row[key]-control[key]
        row.update(formality_vs_prompt_only=delta('formality_rewritten'),
            similarity_vs_prompt_only=delta('semantic_similarity'),
            toxicity_vs_prompt_only=delta('toxicity_rewritten'),
            changed_from_prompt_only=row['rewritten_text']!=control['rewritten_text'],
            formality_above_prompt_only=None if delta('formality_rewritten') is None else delta('formality_rewritten')>0)
    (out/'scored.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in scored))
    save_csv(out/'responses-and-metrics.csv',scored)


def plot(out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=read_rows(out/'scored.jsonl')
    manifest=json.loads((out/'manifest.json').read_text())
    assert len(rows)==manifest['expected_generations']
    groups={a:sorted([r for r in rows if r['alpha']==a],key=lambda r:r['id']) for a in ALPHAS}
    assert all(len(g)==manifest['input_count'] for g in groups.values())
    # Resample whole messages, using the same indices at every alpha. The paired
    # deltas are calculated within each message before aggregation.
    rng=np.random.default_rng(42)
    indices=rng.integers(0,manifest['input_count'],(2000,manifest['input_count']))
    metrics=[k for k,v in rows[0].items() if isinstance(v,(float,int,bool)) and k!='alpha']
    summary=[]
    for a,g in groups.items():
        for metric in metrics:
            values=np.array([float(r[metric]) for r in g])
            assert np.isfinite(values).all(),metric
            low,high=np.quantile(values[indices].mean(axis=1),[.025,.975])
            summary.append(dict(alpha=a,metric=metric,mean=float(values.mean()),
                ci_low=float(low),ci_high=float(high),n=len(g)))
        counts=np.array([float(r['critical_value_count']) for r in g])
        kept=np.array([float(r['critical_value_preserved_count']) for r in g])
        boots=kept[indices].sum(axis=1)/np.maximum(counts[indices].sum(axis=1),1)
        low,high=np.quantile(boots,[.025,.975])
        summary.append(dict(alpha=a,metric='critical_value_micro_recall',
            mean=float(kept.sum()/counts.sum()) if counts.sum() else 1.,
            ci_low=float(low),ci_high=float(high),n=len(g)))
    save_csv(out/'summary-by-alpha.csv',summary)
    lookup={(r['alpha'],r['metric']):r for r in summary}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'savefig.facecolor':'white'})
    def panel(ax,key,title,unit=None):
        vals=[lookup[a,key] for a in ALPHAS]
        ax.plot(ALPHAS,[r['mean'] for r in vals],color='#7954DF',marker='o',lw=2)
        ax.fill_between(ALPHAS,[r['ci_low'] for r in vals],[r['ci_high'] for r in vals],color='#7954DF',alpha=.16)
        ax.axvline(0,color='#777777',ls='--',lw=1)
        ax.set(title=title,xlabel='Alpha (α)',ylabel=unit or 'Mean',xticks=ALPHAS)
        if key in {'formality_rewritten','formality_original','formality_min_sentence',
                'toxicity_rewritten','toxicity_original','critical_value_micro_recall',
                'critical_value_recall','critical_value_exact','number_recall',
                'repeated_trigram_fraction','word_overlap','edit_ratio','exact_match',
                'register_marker_free','formality_gain_positive',
                'changed_from_prompt_only','formality_above_prompt_only','truncated','empty_response'}:
            ax.set_ylim(-.03,1.03)
        if key.endswith('_vs_prompt_only'):
            ax.axhline(0,color='#777777',lw=.8)
        ax.grid(alpha=.18)
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ax,(key,title,unit) in zip(axes.flat,[
        ('formality_rewritten','Formality score ↑','Classifier score'),
        ('formality_vs_prompt_only','Formality gain vs α = 0 ↑','Paired score difference'),
        ('semantic_similarity','Similarity to original ↑','Cosine similarity'),
        ('toxicity_rewritten','Toxicity score ↓','Classifier score'),
        ('critical_value_micro_recall','Recognized values preserved ↑','Fraction (micro recall)'),
        ('changed_from_prompt_only','Outputs differing from α = 0','Fraction of messages')],strict=True):
        panel(ax,key,title,unit)
    fig.suptitle(f'Formality steering · single layer 11 · final-token pooling · {manifest["input_count"]} workplace messages',fontsize=16)
    fig.supxlabel('Shading: 95% message-bootstrap intervals (2,000 resamples). Dashed line: prompt-only baseline. Development set; automatic scores are diagnostic.',fontsize=10)
    for ext in ['png','pdf']:fig.savefig(out/f'alpha-sweep.{ext}',dpi=180)
    plt.close(fig)
    # Every numeric response metric, including timing and lexical diagnostics.
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(out/'all-metrics.pdf') as pdf:
        keys=metrics+['critical_value_micro_recall']
        for page in range(math.ceil(len(keys)/9)):
            fig,axes=plt.subplots(3,3,figsize=(15,11),layout='constrained')
            for ax,key in zip(axes.flat,keys[page*9:(page+1)*9]):
                panel(ax,key,key.replace('_',' '))
            for ax in list(axes.flat)[len(keys[page*9:(page+1)*9]):]:ax.set_visible(False)
            fig.suptitle('Layer 11 formality sweep — all measured numeric diagnostics',fontsize=15)
            fig.supxlabel('Alpha on every x-axis; shading = message-bootstrap 95% interval. Timing includes streaming callback overhead; first run may include warm-up.',fontsize=10)
            pdf.savefig(fig)
            fig.savefig(out/f'all-metrics-page-{page+1}.png',dpi=150)
            plt.close(fig)
    # Show the distribution rather than relying on the average alone.
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for ax,key,title in zip(axes,['formality_rewritten','formality_vs_prompt_only'],
            ['Per-message formality scores','Per-message change relative to prompt-only']):
        for index in range(manifest['input_count']):
            ax.plot(ALPHAS,[groups[a][index][key] for a in ALPHAS],color='#208C89',alpha=.18,lw=1)
        ax.plot(ALPHAS,[lookup[a,key]['mean'] for a in ALPHAS],color='#7954DF',lw=3,label='Mean')
        ax.axvline(0,color='gray',ls='--',lw=1)
        ax.set(xlabel='Alpha (α)',ylabel='Formality score' if key=='formality_rewritten' else 'Score difference',title=title)
        ax.legend();ax.grid(alpha=.18)
    fig.suptitle('Each thin line is one workplace message — single layer 11')
    for ext in ['png','pdf']:fig.savefig(out/f'per-message-formality.{ext}',dpi=180)
    plt.close(fig)
    print(f'Plots and {len(summary)} metric summaries saved to {out}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['generate','score','plot','all'],default='all')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/layer11-formality-sweep')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    for name,fn in [('generate',generate),('score',score),('plot',plot)]:
        if args.stage in [name,'all']:fn(args.output)


if __name__=='__main__':main()
