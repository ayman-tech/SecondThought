"""Synthetic experiment CLI. Planning/import/preparation are offline by default."""
import argparse
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys

from secondthought.lab.synthetic import make_plan,read_jsonl,load_plan,generate,prepare


def load_teacher_env(path):
    """Read only teacher settings from a simple .env file; never execute shell text."""
    allowed = {'OPENAI_API_KEY','SYNTHETIC_TEACHER_MODEL'}
    if path and Path(path).exists():
        for index,line in enumerate(Path(path).read_text().splitlines(),1):
            line=line.strip().removeprefix('export ')
            if not line or line.startswith('#') or '=' not in line:continue
            key,value=line.split('=',1)
            if key.strip() not in allowed:continue
            try:parts=shlex.split(value,comments=True)
            except ValueError:raise ValueError(f'Invalid .env syntax on line {index}') from None
            if len(parts)>1:raise ValueError(f'Quote the .env value on line {index}')
            os.environ[key.strip()]=parts[0] if parts else ''
    if not os.environ.get('OPENAI_API_KEY','').strip():raise ValueError('Set OPENAI_API_KEY in .env or your environment.')
    model=os.environ.get('SYNTHETIC_TEACHER_MODEL','').strip()
    if not model:raise ValueError('Set SYNTHETIC_TEACHER_MODEL to your accessible teacher model ID.')
    return model


def quick_empathy(args):
    from research.steering_experimentation.empathy.controlled_pairs import quick_plan,prepare_quick
    from secondthought.lab.synthetic_store import sync_empathy_store
    manifest,_=quick_plan(args.run)
    if args.command=='empathy-generate':
        # Fail before paid calls if the extractor's external diagnostic split is missing.
        from research.steering_experimentation.extract_lab_vectors import load_prepared_pairs,validate_split
        train,heldout,_=load_prepared_pairs(args.base_pairs,'empathy')
        validate_split(train,heldout)
        model=load_teacher_env(args.env_file)
        storage=sync_empathy_store(args.run.parent)
        result=generate(args.run,'responses',model,args.max_requests,1024,response_store=storage['path'],stop_on_error=True,retry_errors=True)
        print(json.dumps(result,indent=2))
        if result['pending']:
            print('Fix the teacher error, then rerun this command. Failed requests will be retried; successful pairs are skipped.' if result.get('failed_requests') else 'Rerun this same command to finish generation. Successful pairs are skipped.')
            return 0
        pairs,summary=prepare_quick(args.run,args.base_pairs,'synthetic')
        print(json.dumps(summary,indent=2));print('Prepared extractor input:',pairs)
        return 0
    pairs,summary=prepare_quick(args.run,args.base_pairs,args.mode)
    print(json.dumps(summary,indent=2))
    import torch
    device=args.device
    if device=='auto':device='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    output=args.run/'vectors'/args.mode
    artifact=output/f'qwen2_5_0_5b_empathy_all_layers_{manifest["configuration"]["feature"]["version"]}.pt'
    if not artifact.exists():
        subprocess.run([sys.executable,'-m','research.steering_experimentation.extract_lab_vectors',
            '--prepared-pairs',str(pairs),'--feature-id','empathy',
            '--artifact-version',manifest['configuration']['feature']['version'],
            '--output',str(output),'--device',device,'--batch-size',str(args.batch_size),
            '--max-length','256'],check=True)
    data=torch.load(artifact,map_location='cpu',weights_only=True)
    from secondthought.lab.synthetic import sha
    if data['provenance']['pairs_sha256']!=sha(pairs.read_bytes()) or data['provenance']['experiment_id']!=manifest['experiment_id']:
        raise ValueError('Saved artifact differs from prepared data; use a new run.')
    from secondthought.lab.experiments import publish_experiment,activate_experiment
    from secondthought.lab.catalog import Catalog,ARTIFACT_ROOT,DEFAULT_MANIFEST
    base=Catalog.load(DEFAULT_MANIFEST,ARTIFACT_ROOT)
    if args.activate:
        print(json.dumps(activate_experiment(args.run,artifact,base),indent=2))
        print('Restart the website and reload Explore. Empathy now uses these 48 vectors.')
    else:
        destination=args.run/('serving-'+args.mode)
        if not destination.exists():print(json.dumps(publish_experiment(args.run,artifact,destination,base),indent=2))
        else:
            catalog=Catalog.load(destination/'catalog/qwen2_5_0_5b.json',destination)
            if catalog.issues:raise ValueError('Existing experiment catalog is unavailable.')
            vectors=[v for v in catalog.spec.vectors if v.feature_id=='empathy']
            if len(vectors)!=48 or any(catalog.artifacts[v.artifact_id].sha256!=sha(artifact.read_bytes()) for v in vectors):
                raise ValueError('Existing serving snapshot differs; use a new run.')
        print('Isolated catalog:',destination/'catalog/qwen2_5_0_5b.json')
        print('Use --activate to switch the normal website to this artifact.')
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    plan=commands.add_parser('plan');plan.add_argument('--definition',type=Path,required=True)
    plan.add_argument('--scenarios',type=Path,required=True);plan.add_argument('--run',type=Path,required=True)
    plan.add_argument('--seed',type=int,default=42);plan.add_argument('--variants',type=int,default=1)
    gen=commands.add_parser('generate');gen.add_argument('--run',type=Path,required=True)
    gen.add_argument('--provider',choices=['responses','chat'],required=True);gen.add_argument('--model',required=True)
    gen.add_argument('--base-url');gen.add_argument('--max-requests',type=int,required=True)
    gen.add_argument('--max-output-tokens',type=int,default=512)
    prep=commands.add_parser('prepare');prep.add_argument('--run',type=Path,required=True)
    prep.add_argument('--responses',type=Path);prep.add_argument('--output',type=Path)
    prep.add_argument('--approvals',type=Path,help='Optional JSON list of human-accepted request IDs')
    extract=commands.add_parser('extract');extract.add_argument('--run',type=Path,required=True)
    extract.add_argument('--dataset',type=Path);extract.add_argument('--device',choices=['cpu','mps','cuda'],default='mps')
    extract.add_argument('--batch-size',type=int,default=8);extract.add_argument('--max-length',type=int,default=256)
    publish=commands.add_parser('publish');publish.add_argument('--run',type=Path,required=True)
    publish.add_argument('--artifact',type=Path);publish.add_argument('--destination',type=Path)
    root=Path(__file__).resolve().parents[2]
    quickgen=commands.add_parser('empathy-generate',help='Generate 100 original/empathy pairs and prepare extractor input')
    quickextract=commands.add_parser('empathy-extract',help='Extract all 48 empathy vectors; optionally activate them')
    for quick in (quickgen,quickextract):
        quick.add_argument('--run',type=Path,default=root/'data/synthetic/empathy-quick-100-v1')
        quick.add_argument('--base-pairs',type=Path,default=root/'data/lab_features/empathy_pairs.jsonl')
    quickgen.add_argument('--env-file',type=Path,default=root/'.env')
    quickgen.add_argument('--max-requests',type=int,default=100)
    quickextract.add_argument('--mode',choices=['synthetic','mixed'],default='synthetic')
    quickextract.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    quickextract.add_argument('--batch-size',type=int,default=8)
    quickextract.add_argument('--activate',action='store_true')
    args=parser.parse_args()
    if args.command.startswith('empathy-'):return quick_empathy(args)
    if args.command=='plan':
        result=make_plan(json.loads(args.definition.read_text()),read_jsonl(args.scenarios),args.run,args.seed,args.variants)
    elif args.command=='generate':
        result=generate(args.run,args.provider,args.model,args.max_requests,args.max_output_tokens,args.base_url)
    elif args.command=='prepare':
        result=prepare(args.run,args.responses,args.output,args.approvals)
        print(json.dumps(result,indent=2));return 0 if result['ready_for_extraction'] else 2
    else:
        manifest,_=load_plan(args.run);feature=manifest['configuration']['feature']
        name=f'qwen2_5_0_5b_{feature["id"]}_all_layers_{feature["version"]}.pt'
        if args.command=='extract':
            dataset=args.dataset or args.run/'dataset/pairs.jsonl'
            subprocess.run([sys.executable,'-m','research.steering_experimentation.extract_lab_vectors',
                '--prepared-pairs',str(dataset),'--feature-id',feature['id'],'--artifact-version',feature['version'],
                '--output',str(args.run/'vectors'),'--device',args.device,'--batch-size',str(args.batch_size),
                '--max-length',str(args.max_length)],check=True)
            return 0
        from secondthought.lab.experiments import publish_experiment
        result=publish_experiment(args.run,args.artifact or args.run/'vectors'/name,args.destination or args.run/'serving')
    print(json.dumps(result,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
