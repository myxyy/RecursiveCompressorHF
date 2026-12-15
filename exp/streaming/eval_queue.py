"""Continue the same evaluation protocol on a shared GPU queue.

Existing evaluator processes are adopted by PID and never restarted. Only the
coordinator writes indexes. Saved weights, data seeds and evaluator source stay
unchanged. An adopted process's exit code is unknown; its output is independently
audited before completion is recorded.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from .audit import audit_result
from .campaign import write
from .eval_campaign import alive, digest, state_hash


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve()
    torch.set_num_threads(1)
    handover=json.loads((root/'queue-handover.json').read_text())
    plan=json.loads((root/'plan.json').read_text())
    for name in ('evaluation-manifest.json','queue-manifest.json'):
        manifest=json.loads((root/name).read_text())
        for relative,expected in manifest['files'].items():
            assert digest(root/relative)==expected, relative
    jobs=[];indexes={};shared={}
    for task in plan['tasks']:
        for arch in plan['architectures']:
            for seed in plan['seeds']:
                run=root/'runs'/f'{task}-{arch}-seed{seed}'
                best=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
                final=torch.load(run/'final.pt',map_location='cpu',weights_only=False)
                same=best['model'].keys()==final['model'].keys() and all(torch.equal(v,final['model'][k]) for k,v in best['model'].items())
                shared[str(run)]=same
                indexes[str(run)]=dict(exact_best_final_weights_equal=same,checkpoints={
                    name:dict(step=saved['step'],model_sha256=state_hash(saved['model']),file_sha256=digest(run/f'{name}.pt'))
                    for name,saved in [('best',best),('final',final)]},results={c:{} for c in plan['checkpoints']})
                del best,final
                for checkpoint in (['best'] if same else plan['checkpoints']):
                    for mode in plan['evaluation_modes']:
                        output=run/f'evaluation-{checkpoint}-{mode}.json'
                        jobs.append(dict(run=str(run),task=task,arch=arch,seed=seed,checkpoint=checkpoint,
                                         mode=mode,output=str(output),complete=False,verified=False))
    jobs.sort(key=lambda j:(j['task']!='dialogue',j['arch']!='logkv',j['checkpoint']!='best',j['seed'],j['mode']))
    running={};processes={};handles={}
    for previous in handover['evaluators']:
        job=next(j for j in jobs if j['output']==previous['output'])
        job.update(pid=previous['pid'],gpu=previous['gpu'],adopted=True)
        running[previous['gpu']]=job
    status=dict(scheduler='shared-gpu-queue-v3',supervisor_pid=os.getpid(),complete=False,
                expected_unique_jobs=len(jobs),verified_jobs=0,jobs=jobs)

    def publish():
        status['verified_jobs']=sum(j['verified'] for j in jobs)
        write(root/'evaluation-status.json',status)

    def accept(job):
        output=Path(job['output']);run=Path(job['run'])
        audited=audit_result(output)
        audit_path=output.with_name(output.stem+'-audit.json')
        write(audit_path,audited)
        item=dict(result=output.name,audit=audit_path.name)
        index=indexes[job['run']]
        index['results'][job['checkpoint']][job['mode']]=item
        if shared[job['run']]:
            index['results']['final'][job['mode']]=dict(**item,reused_from='best',reason='exact model tensor equality')
        index['complete']=all(len(index['results'][c])==len(plan['evaluation_modes']) for c in plan['checkpoints'])
        write(run/'evaluation-index.json',index)
        job.update(complete=True,verified=True)

    try:
        publish()
        # Reuse completed outputs only after recounting their raw traces.
        for job in jobs:
            if 'pid' not in job and Path(job['output']).exists():
                accept(job)
                publish()
        while not all(j['complete'] for j in jobs):
            for gpu,job in list(running.items()):
                process=processes.get(gpu)
                if process is not None:
                    code=process.poll()
                    if code is None:continue
                    job['process_exit_code']=code
                    if code:raise RuntimeError(f'Evaluation failed: {job}')
                else:
                    if alive(job['pid']):continue
                    job['process_exit_code']=None
                if not Path(job['output']).exists():
                    raise RuntimeError(f'Evaluator exited without a result: {job}')
                accept(job)
                del running[gpu]
                if gpu in handles:handles.pop(gpu).close()
                processes.pop(gpu,None)
                publish()
            for gpu in range(6):
                if gpu in running:continue
                job=next((j for j in jobs if not j['complete'] and 'pid' not in j),None)
                if job is None:continue
                output=Path(job['output']);run=Path(job['run'])
                if output.exists():
                    accept(job);publish();continue
                if output.with_suffix('.jsonl').exists():
                    raise RuntimeError(f'Unowned partial trace; refusing to restart: {output}')
                log_path=output.with_suffix('.log')
                if log_path.exists() and log_path.stat().st_size==0:
                    archive=root/'handover-v3'/f'{run.name}-{log_path.name}.empty'
                    archive.parent.mkdir(exist_ok=True)
                    log_path.rename(archive)
                log=log_path.open('x')
                command=[sys.executable,'-m','exp.streaming.evaluate','--checkpoint',str(run/f'{job["checkpoint"]}.pt'),
                         '--output',str(output),'--mode',job['mode'],'--length',str(plan['evaluation_length']),
                         '--replicas',str(plan['evaluation_replicas'])]
                process=subprocess.Popen(command,cwd=root/'evaluation-source',stdout=log,stderr=subprocess.STDOUT,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                job.update(pid=process.pid,gpu=gpu,adopted=False,command=command)
                running[gpu]=job;processes[gpu]=process;handles[gpu]=log
                publish()
            time.sleep(2)
        assert not running and all(index['complete'] for index in indexes.values())
        status['complete']=True
        publish()
    except Exception as exc:
        status['error']=repr(exc);publish();raise


if __name__=='__main__':
    main()
