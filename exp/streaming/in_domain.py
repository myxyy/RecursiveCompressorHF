"""Measure semantic GET accuracy separately from easy OK/EOT predictions."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .eval_campaign import alive
from .evaluate import load_checkpoint
from .tasks import Grammar, batch
from .train import save_json


def data(task, length):
    batches=[]
    for i in range(4):
        x,y=batch(task,length,8,random.Random(30000+i))
        legal=None
        if task=='pcfg':
            legal=torch.zeros(8,length,64,dtype=torch.bool)
            for r, tokens in enumerate(y.tolist()):
                grammar=Grammar()
                for pos,token in enumerate(tokens):
                    legal[r,pos,list(grammar.distribution())]=True
                    assert grammar.accept(token)
        batches.append((x,y,legal))
    return batches


def measure(model, batches, device):
    counts=dict(nll_sum=0.,tokens=0,token_correct=0,get_count=0,get_correct=0,
                complete_get_count=0,complete_get_correct=0,illegal_probability_sum=0.)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for x,y,legal in batches:
            x,y=x.to(device),y.to(device)
            logits=model(x).logits.float()
            prediction=logits.argmax(-1)
            mask=y!=-100
            counts['nll_sum']+=float(F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum'))
            counts['tokens']+=int(mask.sum())
            counts['token_correct']+=int(((prediction==y)&mask).sum())
            if legal is not None:
                counts['illegal_probability_sum']+=float((logits.softmax(-1)*(~legal.to(device))).sum())
            else:
                get=(y>=24)&(y<40)
                complete=get[:,:-1]&(y[:,1:]==5)
                exact=(prediction[:,:-1]==y[:,:-1])&(prediction[:,1:]==5)
                counts['get_count']+=int(get.sum())
                counts['get_correct']+=int(((prediction==y)&get).sum())
                counts['complete_get_count']+=int(complete.sum())
                counts['complete_get_correct']+=int((exact&complete).sum())
    counts['nll']=counts['nll_sum']/counts['tokens']
    counts['get_accuracy']=counts['get_correct']/counts['get_count'] if counts['get_count'] else None
    counts['complete_get_accuracy']=counts['complete_get_correct']/counts['complete_get_count'] if counts['complete_get_count'] else None
    counts['illegal_probability']=counts['illegal_probability_sum']/counts['tokens'] if batches[0][2] is not None else None
    return counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    while True:
        state=json.loads((args.root/'training-status.json').read_text())
        if state.get('complete'):
            break
        if 'exit_codes' in state or not alive(state['supervisor_pid']):
            if json.loads((args.root/'training-status.json').read_text()).get('complete'):
                break
            raise RuntimeError('Training stopped before all runs completed')
        time.sleep(10)
    plan=json.loads((args.root/'plan.json').read_text())
    rows=[]
    for task in plan['tasks']:
        datasets={length:data(task,length) for length in (256,2048)}
        for arch in plan['architectures']:
            for seed in plan['seeds']:
                run=args.root/'runs'/f'{task}-{arch}-seed{seed}'
                for name in plan['checkpoints']:
                    path=run/f'{name}.pt'
                    model,saved=load_checkpoint(path,args.device)
                    for length,batches in datasets.items():
                        row=dict(task=task,arch=arch,seed=seed,checkpoint=name,step=saved['step'],
                                 length=length,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 **measure(model,batches,args.device))
                        rows.append(row)
                        print(json.dumps(row),flush=True)
                        save_json(args.output,dict(complete=False,rows=rows))
                    del model,saved
    assert len(rows)==48
    save_json(args.output,dict(complete=True,rows=rows,validation_seeds=list(range(30000,30004)),
                              sequences_per_cell=32,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__=='__main__':
    main()
