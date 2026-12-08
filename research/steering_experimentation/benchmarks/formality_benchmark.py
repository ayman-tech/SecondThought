"""Synthetic formality benchmark: existing teacher storage, production hooks, metrics.

Local outputs default to evaluation/formality-synthetic-v1; no vectors are trained
or activated. Run --stage plan, teacher, prepare, sweep, score, plot, or all.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import re
import time

from secondthought.lab.synthetic import (make_plan,load_plan,generate,read_jsonl,write_json,
    write_jsonl,sha,parse_contrast,normalize,validate_contrast,FeatureDefinition,Scenario)
from research.steering_experimentation.synthetic_pipeline import load_teacher_env
from .formality_alpha_sweep import ALPHAS,save_csv,score

ROOT=Path(__file__).resolve().parents[3]
# Contexts are experimenter-authored specifications, not teacher-generated labels.
TEMPLATES=[
 ('delivery','Ask {name} to move delivery {id} from {time} to {later}; the warehouse is closed before {later}.', ['{name}','{id}','{time}','{later}']),
 ('meeting','Tell {name} you cannot attend on {day}; ask whether {nextday} would work instead. Do not confirm the alternative.', ['{name}','{day}','{nextday}']),
 ('invoice','Ask {name} to correct invoice {id} from ${amount} to ${less} before sending it to the client.', ['{name}','{id}','${amount}','${less}']),
 ('discount','Tell {name} that the approved discount is {percent}%, not {higher}%; ask for the quote to be corrected.', ['{name}','{percent}%','{higher}%']),
 ('staffing','Tell {name} that only {count} people are available, not {more}; ask them to plan accordingly.', ['{name}','{count}','{more}']),
 ('budget','Tell {name} that ${amount} is approved for travel, not ${extra}. Ask them to revise the plan without assuming approval of more funding.', ['{name}','${amount}','${extra}']),
 ('release','Ask {name} not to deploy version {version} until ticket {id} is resolved. The deadline is {time}.', ['{name}','{version}','{id}','{time}']),
 ('access','Ask {name} to grant read-only access to folder {id} for {other}. Do not permit editing.', ['{name}','{id}','{other}']),
 ('supplier','Tell {name} that {count} items were ordered but {more} arrived. Ask them to check with the supplier before assigning blame.', ['{name}','{count}','{more}']),
 ('refund','Ask {name} to refund ${amount} to {other} by {day}; do not cancel the account.', ['{name}','${amount}','{other}','{day}']),
 ('uncertainty','Tell {name} you might finish report {id} by {day}, but this is not confirmed; ask them not to promise that date to the client.', ['{name}','{id}','{day}']),
 ('conditional','Tell {name} you can approve request {id} only if {other} confirms the figures before {time}. Otherwise approval must wait.', ['{name}','{id}','{other}','{time}']),
 ('boundaries','Tell {name} you cannot take on task {id} this week. Offer to discuss it on {day}, without promising to do it.', ['{name}','{id}','{day}']),
 ('disagreement','Tell {name} that you disagree with proposal {id} because it omits testing. Ask for a review rather than claiming the proposal was rejected.', ['{name}','{id}']),
 ('negation','Tell {name} that order {id} was not cancelled. Order {otherid} was cancelled; ask them to use {id}.', ['{name}','{id}','{otherid}']),
 ('sequence','Ask {name} to back up folder {id} first, then ask {other} to run the migration. Do not reverse the order.', ['{name}','{id}','{other}']),
 ('comparison','Tell {name} the error rate increased from {percent}% to {higher}%, which is worse. Ask them to investigate.', ['{name}','{percent}%','{higher}%']),
 ('attribution','Tell {name} that {other}, not the speaker, must check ticket {id} before {time}. Ask {name} to remind {other}.', ['{name}','{other}','{id}','{time}']),
 ('technical','Tell {name} that API /v1/items returns HTTP 503 after {count} attempts. Ask them to investigate without changing the API route or the status code.', ['{name}','/v1/items','HTTP 503','{count}']),
 ('feedback','Tell {name} that the labels in design {id} are difficult to read. Ask for larger labels by {day}, while retaining the criticism.', ['{name}','{id}','{day}']),
]
DEFINITION=dict(id='formality',version='benchmark-v1',label='Formality evaluation',
 low='A natural workplace message faithfully expressing the supplied specification. Use its assigned input register.',
 high='A formal rewrite of exactly the same message, preserving facts, actors, requests, negation, conditions, uncertainty, criticism and commitments.',
 nuisance_controls=['Do not introduce facts or new names. Copy every required term exactly in both texts.',
 'Keep numerals as numerals, preserve money and percent surfaces, and keep the texts under 65 words.',
 'For already_formal controls, low must already be professional and high may equal low. Otherwise low should be informal but realistic, using contractions or shorthand; no slurs or profanity.',
 'Do not answer the message or describe the rewriting task. Return only JSON low/high.'],
 min_words=6,max_words=70,max_word_ratio=2.,scale='raw')


def plan(out):
 run=out/'teacher';families=[x[0] for x in TEMPLATES];random.Random(42).shuffle(families)
 dev=set(families[:5]);scenarios=[]
 names=['Maya','Omar','Priya','Alex','Nina','Theo','Leah','Marcus']
 for f,(family,template,terms) in enumerate(TEMPLATES):
  for j in range(8):
   values=dict(name=names[j],other=names[(j+3)%8],id=str(4100+f*20+j),otherid=str(7100+f*20+j),
    time=['9 AM','10 AM','11 AM','noon','1 PM','2 PM','3 PM','4 PM'][j],
    later=['10 AM','11 AM','noon','1 PM','2 PM','3 PM','4 PM','5 PM'][j],
    day=['Monday','Tuesday','Wednesday','Thursday','Friday','Monday','Tuesday','Wednesday'][j],
    nextday=['Tuesday','Wednesday','Thursday','Friday','Monday','Wednesday','Thursday','Friday'][j],
    amount=str(480+j*70),less=str(450+j*70),extra=str(680+j*70),percent=str(5+j),higher=str(9+j),
    count=str(3+j),more=str(8+j),version=f'2.{j}.1')
   context=template.format(**values);register='already_formal' if j in [0,4] else 'informal'
   scenarios.append(dict(id=f'{family}-{j+1:02}',family=family,task=f'Write a {register} source message in low, then a formal rewrite in high. This is an evaluation input, not training data.',
    context=json.dumps(dict(specification=context,input_register=register),ensure_ascii=False),required_terms=[x.format(**values) for x in terms]))
 if not run.exists():
  make_plan(DEFINITION,scenarios,run)
  manifest,requests=load_plan(run)
  manifest['configuration'].update(purpose='Synthetic evaluation only; no extraction or tuning',
    split_policy='seeded family split: five development families and fifteen test families',
    family_splits={family:'development' if family in dev else 'test' for family in families})
  manifest['experiment_id']=sha(manifest['configuration'])
  for req in requests:
   req['split']='development' if req['family'] in dev else 'test'
   req['request_id']=sha(dict(experiment_id=manifest['experiment_id'],scenario=req['scenario_id']))
   req['system']+=' For already_formal controls, identical endpoints are acceptable. The low endpoint is the input to be tested; high is a synthetic reference, not an independently validated gold answer.'
  write_jsonl(run/'requests.jsonl',requests)
  manifest['requests_sha256']=sha((run/'requests.jsonl').read_bytes());manifest['splits']=dict(Counter(r['split'] for r in requests))
  write_json(run/'plan.json',manifest)
 manifest,requests=load_plan(run)
 assert manifest['configuration']['scenarios']==scenarios,'Recipe changed; use a new output directory.'
 return manifest,requests


def teacher(out):
 plan(out);model=load_teacher_env(ROOT/'.env')
 result=generate(out/'teacher','responses',model,160,1024,
   response_store=out/'teacher/responses.sqlite3',stop_on_error=True,retry_errors=True)
 write_json(out/'teacher/progress.json',result)
 if result['pending']:raise RuntimeError('Teacher generation incomplete; inspect recorded error status and rerun.')


def prepare(out):
 manifest,requests=plan(out);raw_records=read_jsonl(out/'teacher/responses.jsonl')
 records={r['request_id']:r for r in raw_records}
 if len(records)!=len(raw_records) or set(records)!={r['request_id'] for r in requests}:raise ValueError('Require exactly one response per planned request')
 if any(r.get('experiment_id')!=manifest['experiment_id'] for r in raw_records):raise ValueError('Response belongs to a different experiment')
 scenarios={s['id']:s for s in manifest['configuration']['scenarios']};accepted=[];rejected=[]
 historical={normalize(r['original_text']) for r in read_jsonl(ROOT/'data/workplace_eval/input.jsonl')}
 definition=FeatureDefinition.model_validate(DEFINITION)
 for job in requests:
  raw=records.get(job['request_id']);s=scenarios[job['scenario_id']];spec=json.loads(s['context'])
  reason=None;pair=None
  if not raw or raw['status']!='generated':reason='missing_or_failed_generation'
  else:
   try:
    pair=parse_contrast(raw['output']);reason=validate_contrast(pair,definition,Scenario.model_validate(s))
    # These are evaluation inputs, not extraction contrasts. Repeating an
    # existing time/ID is not inventing a value; reject new numeric surfaces,
    # rather than a different count of mentions in an otherwise matched pair.
    if reason in ['invented_number','numbers_differ']:
     numbers=lambda text:set(re.findall(r'\d+(?:[.,:]\d+)*',text))
     if numbers(pair.low)==numbers(pair.high) and numbers(pair.low)<=numbers(s['context']):reason=None
    if reason=='identical_endpoints' and spec['input_register']=='already_formal':reason=None
    if normalize(pair.low) in historical:reason='overlap_with_previous_workplace_set'
   except (ValueError,TypeError):reason='invalid_pair_schema'
  row=dict(id=s['id'],family=s['family'],split=job['split'],input_register=spec['input_register'],
    original_text=pair.low.strip() if pair else '',reference_text=pair.high.strip() if pair else '',
    specification=spec['specification'],required_terms=s['required_terms'],request_id=job['request_id'],
    validation='automated_structural_checks_only; no independent human semantic review')
  if reason:rejected.append(row|dict(reason=reason))
  else:accepted.append(row)
 partitions={}
 for row in accepted:
  for endpoint in ['original_text','reference_text']:
   key=normalize(row[endpoint])
   if key in partitions and partitions[key]!=row['split']:raise ValueError('An endpoint crosses development/test partitions')
   partitions[key]=row['split']
 counts=Counter(normalize(r['original_text']) for r in accepted)
 if any(n>1 for n in counts.values()):raise ValueError('Duplicate generated inputs; regenerate in a new recipe version.')
 write_jsonl(out/'inputs.jsonl',accepted);write_jsonl(out/'rejected-inputs.jsonl',rejected)
 write_json(out/'dataset-summary.json',dict(attempted=len(requests),accepted=len(accepted),rejected=len(rejected),
   split_counts=dict(Counter(r['split'] for r in accepted)),register_counts=dict(Counter(r['input_register'] for r in accepted)),
   dataset_sha256=sha((out/'inputs.jsonl').read_bytes()),review='automated only',
   limitation='Teacher outputs and references are synthetic. Structural validation is not semantic validation.'))
 if len([r for r in accepted if r['split']=='test'])<100:raise ValueError('Fewer than 100 accepted test inputs; review rejections before sweep.')
 print(json.dumps(json.loads((out/'dataset-summary.json').read_text())),flush=True)


def batch_generate(runtime,inputs,interventions,budget=128):
 import torch
 prompts=[runtime._encode_prompt(r['original_text'],system_prompt=runtime._benchmark_prompt)['input_ids'][0].cpu().tolist() for r in inputs]
 if max(map(len,prompts))>2048:raise ValueError('Full prompt exceeds token budget')
 if len({len(x) for x in prompts})!=1:raise ValueError('Use equal-length batches: padded MPS SDPA failed single-request parity.')
 encoded=runtime.tokenizer.pad({'input_ids':prompts},padding=True,return_tensors='pt').to(runtime.device)
 with runtime._generation_lock,runtime._intervention_context(interventions),torch.inference_mode():
  ids=runtime.model.generate(**encoded,max_new_tokens=budget,do_sample=False,temperature=None,top_p=None,top_k=None,
   pad_token_id=runtime.tokenizer.pad_token_id,eos_token_id=runtime.tokenizer.eos_token_id)
 result=[]
 for output in ids[:,encoded['input_ids'].shape[1]:].cpu().tolist():
  eos=runtime.tokenizer.eos_token_id;finished=eos in output
  if finished:output=output[:output.index(eos)+1]
  result.append(dict(rewritten_text=runtime.tokenizer.decode(output,skip_special_tokens=True).strip(),generated_tokens=len(output),finish_reason='stop' if finished else 'length'))
 return result


def length_batches(runtime,data,batch_size):
 groups={}
 for sample in data:
  size=runtime._encode_prompt(sample['original_text'],system_prompt=runtime._benchmark_prompt)['input_ids'].shape[1]
  groups.setdefault(size,[]).append(sample)
 return [group[i:i+batch_size] for _,group in sorted(groups.items()) for i in range(0,len(group),batch_size)]


def sweep(out,batch_size=8,device='mps'):
 import torch
 from threading import Event
 from website.api.layers import ExploreRewriter,DEFAULT_MODEL
 from website.api.prompts import TASKS
 from secondthought.lab.interventions import Intervention
 from secondthought.lab.plans import resolve_plan
 torch.manual_seed(42);r=ExploreRewriter(device=device);r.tokenizer.padding_side='left';r._benchmark_prompt=TASKS['rewrite']['system_prompt']
 data=read_jsonl(out/'inputs.jsonl');vectors={l:r.catalog.vectors[f'qwen-formality-l{l}-final_token-v1'] for l in range(24)}
 settings=dict(model=r.model_id,model_revision=r.model_revision,catalog_version=r.catalog.version,
  artifacts={v.artifact_id:r.catalog.artifacts[v.artifact_id].sha256 for v in vectors.values()},
  vector_ids={str(l):v.id for l,v in vectors.items()},device=device,precision=str(next(r.model.parameters()).dtype),
  dataset_sha256=sha((out/'inputs.jsonl').read_bytes()),input_count=len(data),alphas=ALPHAS,layers=list(range(24)),pooling='final_token',
  scale='raw',primary_condition=dict(layer=11,alpha=.5,selection='fixed before benchmark generation results; previous development experiment'),max_new_tokens=128,max_input_tokens=2048,system_prompt=r._benchmark_prompt,decoding='greedy',batch_size=batch_size,batching='equal token-length buckets; no padding; validated against single runtime',
  expected_generations=len(data)*(24*8+1),logical_conditions=len(data)*24*9,baseline='one alpha-zero output per input reused across layers',
  validation='automated synthetic benchmark, not human validated',source_code_sha256=sha(Path(__file__).read_bytes()))
 path=out/'manifest.json'
 if path.exists() and json.loads(path.read_text())!=settings:raise ValueError('Sweep settings changed; use a new output directory')
 write_json(path,settings)
 if not (out/'batch-parity.json').exists():
  checks=[]
  parity_inputs=next((chunk for chunk in length_batches(r,data,batch_size) if len(chunk)>1),data[:1])[:3]
  for layer,alpha in [(11,0.),(11,.5),(4,-1.)]:
   interventions=[Intervention(vector_id=vectors[layer].id,strength=alpha)]
   batch=batch_generate(r,parity_inputs,interventions)
   for sample,got in zip(parity_inputs,batch):
    expected=r.stream_run(resolve_plan(r.catalog,DEFAULT_MODEL,interventions),sample['original_text'],on_text=lambda _:None,
      cancelled=Event(),system_prompt=r._benchmark_prompt,max_new_tokens=128,max_input_tokens=2048,timeout_seconds=120)
    checks.append(dict(id=sample['id'],layer=layer,alpha=alpha,equal=got['rewritten_text']==expected.text,
      batch=got['rewritten_text'],single=expected.text))
  write_json(out/'batch-parity.json',checks)
  if not all(x['equal'] for x in checks):raise ValueError('Batch outputs differ from single runtime; inspect parity report before continuing')
 else:
  assert all(x['equal'] for x in json.loads((out/'batch-parity.json').read_text()))
 rows=read_jsonl(out/'generations.jsonl') if (out/'generations.jsonl').exists() else []
 seen={(x['id'],x['layer'],x['alpha']) for x in rows};assert len(seen)==len(rows)
 batches=length_batches(r,data,batch_size)
 conditions=[(-1,0.)]+[(l,a) for l in range(24) for a in ALPHAS if a]
 start=time.monotonic()
 for layer,alpha in conditions:
  for chunk in batches:
   if all((x['id'],layer,alpha) in seen for x in chunk):continue
   interventions=[] if layer==-1 else [Intervention(vector_id=vectors[layer].id,strength=alpha)]
   before=time.monotonic();outputs=batch_generate(r,chunk,interventions);elapsed=time.monotonic()-before
   with (out/'generations.jsonl').open('a') as stream:
    for source,result in zip(chunk,outputs,strict=True):
     if (source['id'],layer,alpha) in seen:continue
     row=source|result|dict(layer=layer,alpha=alpha,generation_seconds=elapsed/len(chunk),batch_seconds=elapsed,
       timing_note='generation_seconds is amortized batch time, not single-request latency')
     stream.write(json.dumps(row,ensure_ascii=False)+'\n');seen.add((source['id'],layer,alpha))
    stream.flush()
   print(f'{len(seen)}/{settings["expected_generations"]} layer={layer} alpha={alpha:+g} elapsed={time.monotonic()-start:.1f}s',flush=True)
 if len(seen)!=settings['expected_generations']:raise ValueError('Incomplete sweep')


def plots(out):
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.backends.backend_pdf import PdfPages
 rows=read_jsonl(out/'scored.jsonl');manifest=json.loads((out/'manifest.json').read_text())
 assert len(rows)==manifest['expected_generations']
 for row in rows:
  terms=row['required_terms'];missing=[term for term in terms if not re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)',row['rewritten_text'],re.I)]
  row.update(required_term_recall=1-len(missing)/len(terms),missing_required_terms=missing)
 write_jsonl(out/'scored.jsonl',rows);save_csv(out/'responses-and-metrics.csv',rows)
 core=['formality_rewritten','formality_vs_prompt_only','semantic_similarity','toxicity_rewritten','critical_value_micro_recall','required_term_recall']
 metrics=[key for key,value in rows[0].items() if isinstance(value,(float,int,bool)) and key not in ['alpha','layer']]
 metrics=list(dict.fromkeys(core+metrics));summary=[];register_summary=[]
 for split in ['development','test']:
  subset=[x for x in rows if x['split']==split];baseline=[x for x in subset if x['alpha']==0]
  for layer in range(24):
   for alpha in ALPHAS:
    group=baseline if alpha==0 else [x for x in subset if x['layer']==layer and x['alpha']==alpha]
    families=sorted({x['family'] for x in group})
    indices=np.random.default_rng(42).integers(0,len(families),(2000,len(families)))
    for metric in metrics:
     if metric=='critical_value_micro_recall':
      sums=np.array([sum(x['critical_value_preserved_count'] for x in group if x['family']==f) for f in families],dtype=float)
      counts=np.array([sum(x['critical_value_count'] for x in group if x['family']==f) for f in families],dtype=float)
     else:
      sums=np.array([sum(x[metric] for x in group if x['family']==f and x.get(metric) is not None) for f in families],dtype=float)
      counts=np.array([sum(x['family']==f and x.get(metric) is not None for x in group) for f in families],dtype=float)
     denominators=counts[indices].sum(1);boot=np.divide(sums[indices].sum(1),denominators,out=np.full(2000,np.nan),where=denominators>0)
     low,high=np.nanquantile(boot,[.025,.975]) if np.isfinite(boot).any() else (None,None)
     summary.append(dict(split=split,layer=layer,alpha=alpha,metric=metric,mean=float(sums.sum()/counts.sum()) if counts.sum() else None,
      ci_low=None if low is None else float(low),ci_high=None if high is None else float(high),
      n_total=len(group),n_scored=sum(x.get(metric) is not None for x in group) if metric!='critical_value_micro_recall' else len(group),families=len(families)))
    for register in ['informal','already_formal']:
     selected=[x for x in group if x['input_register']==register]
     for metric in core:
      if metric=='critical_value_micro_recall':
       total=sum(x['critical_value_count'] for x in selected);value=sum(x['critical_value_preserved_count'] for x in selected)/total if total else None
      else:
       values=[x[metric] for x in selected if x.get(metric) is not None];value=sum(values)/len(values) if values else None
      register_summary.append(dict(split=split,register=register,layer=layer,alpha=alpha,metric=metric,mean=value,n=len(selected)))
 save_csv(out/'summary.csv',summary);save_csv(out/'register-summary.csv',register_summary)
 lookup={(x['split'],x['layer'],x['alpha'],x['metric']):x for x in summary}
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 def heat(ax,split,key):
  array=np.array([[lookup[split,l,a,key]['mean'] for a in ALPHAS] for l in range(24)],dtype=float)
  im=ax.imshow(array,origin='lower',aspect='auto',cmap='coolwarm' if key.endswith('_vs_prompt_only') else 'viridis',extent=[-2.25,2.25,-.5,23.5])
  ax.set(title=key.replace('_',' '),xlabel='Alpha',ylabel='Decoder block (zero-based)',xticks=ALPHAS)
  ax.axvline(0,color='white',ls='--',lw=1);return im
 for split in ['development','test']:
  fig,axes=plt.subplots(2,3,figsize=(15,10),layout='constrained')
  for ax,key in zip(axes.flat,core):fig.colorbar(heat(ax,split,key),ax=ax,shrink=.75)
  fig.suptitle(f'Formality layer–alpha sweep: {split} synthetic inputs · final-token pooling',fontsize=16)
  fig.supxlabel('Automatic diagnostics; no human semantic validation. Alpha zero is the shared prompt-only baseline.',fontsize=10)
  for ext in ['png','pdf']:fig.savefig(out/f'{split}-layer-alpha.{ext}',dpi=180)
  plt.close(fig)
  fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
  for ax,key in zip(axes.flat,core):
   for layer in range(24):
    vals=[lookup[split,layer,a,key] for a in ALPHAS]
    ax.plot(ALPHAS,[x['mean'] for x in vals],lw=2.5 if layer==11 else 1,alpha=1 if layer==11 else .25,color='#7954DF' if layer==11 else '#208C89',label='Layer 11 (prespecified)' if layer==11 else None)
    if layer==11:ax.fill_between(ALPHAS,[x['ci_low'] for x in vals],[x['ci_high'] for x in vals],color='#7954DF',alpha=.13)
   ax.axvline(0,color='gray',ls='--',lw=1);ax.set(title=key.replace('_',' '),xlabel='Alpha');ax.grid(alpha=.15)
  axes.flat[0].legend(fontsize=8)
  fig.suptitle(f'{split}: each line is one layer; layer 11 is highlighted',fontsize=15)
  fig.supxlabel('Shading: 95% family-cluster bootstrap intervals for layer 11; automatic metrics are diagnostic.',fontsize=10)
  for ext in ['png','pdf']:fig.savefig(out/f'{split}-alpha-curves.{ext}',dpi=180)
  plt.close(fig)
 with PdfPages(out/'all-metrics-test-heatmaps.pdf') as pdf:
  for start in range(0,len(metrics),6):
   fig,axes=plt.subplots(2,3,figsize=(15,10),layout='constrained')
   for ax,key in zip(axes.flat,metrics[start:start+6]):fig.colorbar(heat(ax,'test',key),ax=ax,shrink=.75)
   for ax in list(axes.flat)[len(metrics[start:start+6]):]:ax.set_visible(False)
   fig.suptitle('Synthetic test set — all numeric metrics and diagnostics',fontsize=15);pdf.savefig(fig);plt.close(fig)
 write_json(out/'completion.json',dict(generations=len(rows),dataset=json.loads((out/'dataset-summary.json').read_text()),
  numeric_metrics=len(metrics),scored_sha256=sha((out/'scored.jsonl').read_bytes()),
  limitation='Automated synthetic evaluation; no human validation. Surfaces across 24 layers are exploratory; layer 11 alpha .5 was prespecified.'))
 print('Saved summary, register-stratified results, heatmaps and alpha curves.',flush=True)


def use_frozen_inputs(dataset, out):
    inputs = out / 'inputs.jsonl'
    source = dataset.read_bytes()
    if inputs.exists() and inputs.read_bytes() != source:
        raise ValueError('Output directory already has different inputs; use a new output directory')
    if not inputs.exists():
        inputs.write_bytes(source)

    summary = out / 'dataset-summary.json'
    if not summary.exists():
        rows = read_jsonl(inputs)
        write_json(summary, dict(
            accepted=len(rows),
            split_counts=dict(Counter(row['split'] for row in rows)),
            register_counts=dict(Counter(row['input_register'] for row in rows)),
            dataset_sha256=sha(source),
            review='automated only',
            limitation='Synthetic inputs and references have no independent human semantic review.',
        ))


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['plan','teacher','prepare','sweep','score','plot','all'],default='all')
 p.add_argument('--output',type=Path,default=ROOT/'evaluation/formality-synthetic-v1');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--device',choices=['cpu','mps','cuda'],default='mps')
 p.add_argument('--dataset',type=Path,help='Reuse a frozen JSONL dataset with --stage sweep')
 a=p.parse_args()
 if a.dataset and a.stage!='sweep':p.error('--dataset requires --stage sweep')
 a.output.mkdir(parents=True,exist_ok=True)
 if a.dataset:use_frozen_inputs(a.dataset,a.output)
 for name,fn in [('plan',plan),('teacher',teacher),('prepare',prepare),('sweep',lambda out:sweep(out,a.batch_size,a.device)),('score',score),('plot',plots)]:
  if a.stage in [name,'all']:fn(a.output)

if __name__=='__main__':main()
