"""Evaluate local fine-tuned checkpoints on the frozen synthetic benchmark.

Uses T5Rewriter and existing evaluators. Outputs stay under the ignored evaluation/
folder. No teacher requests, retraining or changes to serving configuration.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import re
import time

from secondthought.lab.synthetic import read_jsonl,write_json,write_jsonl,sha
from research.steering_experimentation.formality_alpha_sweep import save_csv
from secondthought.t5_rewriter import T5Rewriter,T5Step

ROOT=Path(__file__).resolve().parents[2]
SYSTEMS=[
 dict(id='copy',label='Copy input',steps=[],guard=False,input_tokens=128),
 dict(id='formal_only',label='Formality-only T5',steps=[('formalize-t5','formal','formalize: ')],guard=False,input_tokens=64),
 dict(id='detox_only',label='Detox-only T5',steps=[('t5-small-paradetox','detox','detoxify: ')],guard=False,input_tokens=128),
 dict(id='joint_formal',label='Joint T5: formalize',steps=[('both-t5','formal','formalize: ')],guard=False,input_tokens=128),
 dict(id='joint_both',label='Joint T5: two stages',steps=[('both-t5','detox','detoxify: '),('both-t5','formal','formalize: ')],guard=False,input_tokens=128),
 dict(id='joint_guarded',label='Extension: two stages + guard',steps=[('both-t5','detox','detoxify: '),('both-t5','formal','formalize: ')],guard=True,input_tokens=128),
]


def generate(dataset,out):
 import torch
 torch.set_num_threads(2)
 data=read_jsonl(dataset);checkpoints={}
 for name in sorted({step[0] for s in SYSTEMS for step in s['steps']}):
  path=ROOT/'models'/name
  checkpoints[name]={file:sha((path/file).read_bytes()) for file in ['config.json','model.safetensors','tokenizer.json','tokenizer_config.json']}
 settings=dict(dataset_sha256=sha(dataset.read_bytes()),systems=SYSTEMS,checkpoints=checkpoints,
  samples=len(data),expected_rows=len(data)*len(SYSTEMS),device='cpu',dtype='float32',num_beams=4,
  max_new_tokens=128,scope='Same frozen synthetic inputs; no independent human semantic review',
  timing='CPU inference measured while the separate GPU steering sweep may run; not an isolated latency benchmark',
  pipeline_code_sha256=sha((ROOT/'src/secondthought/t5_rewriter.py').read_bytes()),
  script_sha256=sha(Path(__file__).read_bytes()),
  length_policy='No truncation; formality-only retains its 64-token training/inference budget, other models use 128. Rejections remain in results.')
 path=out/'manifest.json'
 if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(settings)):
  raise ValueError('Settings/checkpoint changed; use a new output directory')
 write_json(path,settings)
 saved=read_jsonl(out/'generations.jsonl') if (out/'generations.jsonl').exists() else []
 seen={(r['system'],r['id']) for r in saved};assert len(seen)==len(saved)
 for system in SYSTEMS:
  if all((system['id'],r['id']) in seen for r in data):continue
  runtime=T5Rewriter([T5Step(name,ROOT/'models'/folder,prefix) for folder,name,prefix in system['steps']],
   max_input_tokens=system['input_tokens'],max_new_tokens=128,num_beams=4,facts_guard=system['guard']) if system['steps'] else None
  for source in data:
   if (system['id'],source['id']) in seen:continue
   started=time.perf_counter()
   row=source|dict(system=system['id'],system_label=system['label'],facts_guard=system['guard'],
    finish_reason='not_exposed_by_production_rewriter',generation_error=None)
   try:
    row['rewritten_text']=runtime.rewrite(source['original_text']).rewritten_text if runtime else source['original_text']
    row['generation_status']='success'
   except ValueError as exc:
    row.update(rewritten_text='',generation_status='rejected',generation_error=str(exc))
   except RuntimeError as exc:
    row.update(rewritten_text='',generation_status='error',generation_error=str(exc))
   row['generation_seconds']=time.perf_counter()-started
   with (out/'generations.jsonl').open('a') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
   seen.add((system['id'],source['id']))
   print(f'{len(seen)}/{settings["expected_rows"]} {system["id"]} {source["id"]} {row["generation_status"]}',flush=True)
  del runtime;gc.collect()


def evaluate(out):
 import torch
 from evaluation.evaluation import evaluate_records,DetoxifyToxicityScorer,SentenceTransformerSimilarityScorer
 from secondthought.formality_evaluation import evaluate_formality_records,RobertaFormalityScorer
 torch.set_num_threads(2)
 rows=read_jsonl(out/'generations.jsonl');manifest=json.loads((out/'manifest.json').read_text())
 assert len(rows)==manifest['expected_rows']
 assert len({(r['system'],r['id']) for r in rows})==len(rows)
 tox=DetoxifyToxicityScorer(device='cpu');formal=RobertaFormalityScorer(device='cpu');sim=SentenceTransformerSimilarityScorer(device='cpu')
 spec=dict(toxicity=tox.model_name,formality=formal.model_name,similarity=sim.model_name,
  revisions=dict(formality=getattr(formal._model.config,'_commit_hash',None),similarity=getattr(sim._model[0].auto_model.config,'_commit_hash',None)),
  code={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in [ROOT/'src/evaluation/evaluation.py',ROOT/'src/secondthought/formality_evaluation.py']},
  generations_sha256=sha((out/'generations.jsonl').read_bytes()),
  notes='Learned scores missing for failed/empty generations; all source rows retained. No human semantic validation.')
 write_json(out/'scorers.json',spec);binding=sha(spec)
 cache_path=out/'metric-cache.jsonl';cache={r['key']:r['metrics'] for r in read_jsonl(cache_path)} if cache_path.exists() else {}
 key=lambda r:sha([binding,r['original_text'],r['rewritten_text']]);scored=[]
 for start in range(0,len(rows),16):
  chunk=rows[start:start+16];unknown={key(r):r for r in chunk if key(r) not in cache}
  batch=[(k,r) for k,r in unknown.items() if r['generation_status']=='success' and r['rewritten_text']]
  if batch:
   inputs=[r for _,r in batch]
   base=evaluate_records(inputs,toxicity_scorer=tox,similarity_scorer=sim);style=evaluate_formality_records(inputs,formality_scorer=formal)
   for (k,_),b,f in zip(batch,base,style,strict=True):cache[k]=b|f
  for k,r in unknown.items():
   if k not in cache:
    cache[k]=evaluate_records([r])[0]|dict(formality_original=None,formality_rewritten=None,formality_gain=None,
      formality_min_sentence=None,formality_min_sentence_text='',formality_sentence_scores='[]',
      toxicity_original=None,toxicity_rewritten=None,toxicity_reduction=None,toxicity_relative_reduction=None,
      semantic_similarity=None,register_marker_count=None,register_markers='[]')
  if unknown:
   with cache_path.open('a') as stream:
    for k in unknown:stream.write(json.dumps(dict(key=k,metrics=cache[k]))+'\n')
  for r in chunk:
   terms=r['required_terms'];missing=[t for t in terms if not re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',r['rewritten_text'],re.I)]
   words=re.findall(r'\w+',r['rewritten_text'].lower());grams=[tuple(words[i:i+3]) for i in range(max(0,len(words)-2))]
   scored.append(r|cache[key(r)]|dict(required_term_recall=1-len(missing)/len(terms),missing_required_terms=missing,
    generation_success=r['generation_status']=='success',repeated_trigram_fraction=1-len(set(grams))/len(grams) if grams else 0.))
  print(f'Scored {len(scored)}/{len(rows)}',flush=True)
 write_jsonl(out/'scored.jsonl',scored);save_csv(out/'responses-and-metrics.csv',scored)


def plots(out):
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.backends.backend_pdf import PdfPages
 rows=read_jsonl(out/'scored.jsonl');by={(r['system'],r['id']):r for r in rows};summary=[]
 metrics=['formality_rewritten','formality_gain','semantic_similarity','toxicity_rewritten','critical_value_micro_recall',
  'critical_value_exact','required_term_recall','edit_ratio','length_ratio','word_overlap','exact_match',
  'register_marker_count','repeated_trigram_fraction','generation_success','generation_seconds']
 for split in ['development','test']:
  ids=sorted({r['id'] for r in rows if r['split']==split})
  common={id for id in ids if all(by[s['id'],id]['generation_success'] for s in SYSTEMS)}
  for cohort,selected in [('all_inputs',set(ids)),('common_success',common)]:
   for system in SYSTEMS:
    group=[by[system['id'],id] for id in ids if id in selected]
    families=sorted({r['family'] for r in group})
    if not families:continue
    indices=np.random.default_rng(42).integers(0,len(families),(2000,len(families)))
    for metric in metrics:
     if metric=='critical_value_micro_recall':
      sums=np.array([sum(r['critical_value_preserved_count'] for r in group if r['family']==f) for f in families],dtype=float)
      counts=np.array([sum(r['critical_value_count'] for r in group if r['family']==f) for f in families],dtype=float)
     else:
      sums=np.array([sum(float(r[metric]) for r in group if r['family']==f and r.get(metric) is not None) for f in families])
      counts=np.array([sum(r['family']==f and r.get(metric) is not None for r in group) for f in families])
     den=counts[indices].sum(1);boot=np.divide(sums[indices].sum(1),den,out=np.full(2000,np.nan),where=den>0)
     low,high=np.nanquantile(boot,[.025,.975]) if np.isfinite(boot).any() else (None,None)
     summary.append(dict(split=split,cohort=cohort,system=system['id'],label=system['label'],metric=metric,
      mean=float(sums.sum()/counts.sum()) if counts.sum() else None,ci_low=None if low is None else float(low),
      ci_high=None if high is None else float(high),n_total=len(group),n_generated=sum(r['generation_success'] for r in group),
      n_scored=sum(r.get(metric) is not None for r in group) if metric!='critical_value_micro_recall' else len(group),families=len(families)))
 save_csv(out/'summary.csv',summary)
 lookup={(r['split'],r['cohort'],r['system'],r['metric']):r for r in summary}
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 palette=['#9AA5B8','#7954DF','#208C89','#B87516','#B2649E','#4169A0']
 def panel(ax,split,cohort,key):
  items=[lookup[split,cohort,s['id'],key] for s in SYSTEMS]
  vals=np.array([r['mean'] for r in items],dtype=float);lo=np.array([r['ci_low'] for r in items],dtype=float);hi=np.array([r['ci_high'] for r in items],dtype=float)
  y=np.arange(len(items));ax.barh(y,vals,color=palette,alpha=.85)
  ax.errorbar(vals,y,xerr=np.vstack([np.maximum(0,vals-lo),np.maximum(0,hi-vals)]),fmt='none',ecolor='#34323F',capsize=3)
  ax.set(yticks=y,yticklabels=[s['label'] for s in SYSTEMS],title=key.replace('_',' '));ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
 for split in ['development','test']:
  fig,axes=plt.subplots(2,3,figsize=(17,10),layout='constrained')
  for ax,key in zip(axes.flat,['formality_gain','semantic_similarity','toxicity_rewritten','critical_value_micro_recall','required_term_recall','generation_success']):
   panel(ax,split,'all_inputs' if key=='generation_success' else 'common_success',key)
  n=lookup[split,'common_success','copy','formality_gain']['n_total']
  fig.suptitle(f'Fine-tuned models: {split} · first five panels on {n} common successful inputs',fontsize=15)
  fig.supxlabel('95% scenario-family bootstrap intervals. Coverage panel uses all inputs. Automatic metrics do not establish preserved meaning.',fontsize=10)
  for ext in ['png','pdf']:fig.savefig(out/f'{split}-model-comparison.{ext}',dpi=180)
  plt.close(fig)
 with PdfPages(out/'all-metrics-test.pdf') as pdf:
  for start in range(0,len(metrics),6):
   fig,axes=plt.subplots(2,3,figsize=(17,10),layout='constrained')
   for ax,key in zip(axes.flat,metrics[start:start+6]):panel(ax,'test','all_inputs',key)
   for ax in list(axes.flat)[len(metrics[start:start+6]):]:ax.set_visible(False)
   fig.suptitle('Fine-tuned models: test set, all inputs; learned means exclude missing scores',fontsize=15)
   pdf.savefig(fig);plt.close(fig)
 errors=[r for r in rows if not r['generation_success']]
 write_jsonl(out/'generation-failures.jsonl',errors)
 write_json(out/'completion.json',dict(rows=len(rows),systems=len(SYSTEMS),failures=len(errors),
  source_dataset_sha256=json.loads((out/'manifest.json').read_text())['dataset_sha256'],
  limitation='Same synthetic inputs; no human validation. Model/task/guard and decoding differences prevent attributing differences solely to fine-tuning versus steering.'))
 lines=['FINE-TUNED MODEL EVALUATION — SAME SYNTHETIC INPUTS','',
  'No new teacher calls. Frozen dataset reused from formality-synthetic-v1.',
  'Copy is the source baseline; joint_formal is the closest task comparator to formality steering.',
  'joint_guarded is the actual configured extension rewriting pipeline, bypassing browser trigger selection.',
  'The formality-only checkpoint retains its 64-token sentence limit. Rejections remain in all-input results.',
  'Main plots compare shared successful inputs and show coverage separately. All-input summaries retain every row.',
  'T5 uses four-beam CPU inference; Qwen uses greedy GPU inference. This is a system comparison, not an isolated fine-tuning-versus-steering causal test.',
  'Timing was measured alongside the ongoing GPU experiment and is not a controlled latency comparison.',
  'T5Rewriter does not expose output-limit stops, so truncation was not assumed absent.','',
  'TEST SET — COMMON SUCCESSFUL INPUTS','system | formality | gain from source | similarity | toxicity | value micro recall | required-term recall']
 for system in SYSTEMS:
  vals=[lookup['test','common_success',system['id'],key]['mean'] for key in ['formality_rewritten','formality_gain','semantic_similarity','toxicity_rewritten','critical_value_micro_recall','required_term_recall']]
  lines.append(system['id']+' | '+' | '.join('NA' if v is None else f'{v:.4f}' for v in vals))
 lines+=['','Generation failures by system: '+json.dumps(dict(Counter(r['system'] for r in errors))),
  'Raw predictions: generations.jsonl; detailed metrics: scored.jsonl / responses-and-metrics.csv.',
  'All means and family-bootstrap intervals: summary.csv. Check n_total, n_generated and n_scored.',
  'Checkpoint file checksums, prefixes and safeguards: manifest.json.']
 (out/'results-summary.txt').write_text('\n'.join(lines)+'\n')
 print('Saved fine-tuned model summaries, plots and failure records.',flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=ROOT/'evaluation/formality-synthetic-v1/inputs.jsonl')
 p.add_argument('--output',type=Path,default=ROOT/'evaluation/finetuned-synthetic-v1');p.add_argument('--stage',choices=['generate','score','plot','all'],default='all')
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 for name,fn in [('generate',lambda out:generate(a.dataset,out)),('score',evaluate),('plot',plots)]:
  if a.stage in [name,'all']:fn(a.output)

if __name__=='__main__':main()
