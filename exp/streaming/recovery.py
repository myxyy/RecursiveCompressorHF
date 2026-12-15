"""Describe recovery events without treating end-of-run accuracy as recovery."""
import argparse
import json
from pathlib import Path

import torch

from .audit import Parser
from .train import save_json


def first_valid_end(history, after):
    parser=Parser()
    valid=True
    for position,token in enumerate(history[1:],1):
        valid &= parser.feed(token)
        if token==41:
            if valid and position>after:
                return position
            valid=True
    return None


def pcfg_events(free,corrupt):
    a=torch.load(Path(free['source']).with_suffix('.pt'),map_location='cpu',weights_only=True)['history']
    b=torch.load(Path(corrupt['source']).with_suffix('.pt'),map_location='cpu',weights_only=True)['history']
    events=[]
    for replica,(x,y) in enumerate(zip(a,b)):
        control=first_valid_end(x.tolist(),4096)
        recovery=first_valid_end(y.tolist(),4096)
        events.append(dict(replica=replica,injection_position=4096,
                           paired_prefix_equal=torch.equal(x[:4096],y[:4096]),
                           first_valid_end=recovery,tokens_until_valid_end=recovery-4096 if recovery else None,
                           control_first_valid_end=control,censored=recovery is None))
    return events


def dialogue_events(free,corrupt):
    controls={}
    for line in Path(free['source']).with_suffix('.jsonl').open():
        row=json.loads(line);controls[(row['replica'],row['turn'])]=row
    events={}
    prefix_equal={}
    for line in Path(corrupt['source']).with_suffix('.jsonl').open():
        row=json.loads(line);r=row['replica']
        control=controls.get((r,row['turn']))
        if control is not None:
            assert control['prompt']==row['prompt'] and control['target']==row['target']
        if row['injected_error']:
            assert r not in events
            events[r]=dict(replica=r,key=row['key'],turn=row['turn'],position=row['start'],
                           paired_prefix_equal=prefix_equal.get(r,True),
                           pre_injection_value_correct=row['prediction'][0]==row['target'][0],
                           control_full_answer_correct=control['correct'] if control is not None else None,
                           target=row['target'],forced_answer=row['fed'],outcome='no_same_key_event_before_end')
        elif r not in events:
            prefix_equal[r]=prefix_equal.get(r,True) and control is not None and control['fed']==row['fed']
        else:
            event=events[r]
            if event['outcome']=='no_same_key_event_before_end' and row['key']==event['key']:
                if row['operation']=='set':
                    event.update(outcome='overwritten_before_requery',next_turn=row['turn'])
                else:
                    event.update(outcome='requeried_before_overwrite',next_turn=row['turn'],
                                 tokens_until_requery=row['start']-event['position'],
                                 answer_correct=row['correct'],answer=row['prediction'],
                                 control_answer_correct=control['correct'] if control is not None else None)
    assert len(events)==4
    return list(events.values())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=json.loads(args.results.read_text());assert report['complete']
    rows=[]
    for task in ('pcfg','dialogue'):
        for arch in ('transformer','logkv'):
            for seed in range(3):
                for checkpoint in ('best','final'):
                    def cell(mode):
                        return next(c for c in report['cells'] if
                                    (c['task'],c['arch'],c['seed'],c['checkpoint'],c['mode'])==(task,arch,seed,checkpoint,mode))
                    fn=pcfg_events if task=='pcfg' else dialogue_events
                    events=fn(cell('free'),cell('corrupt'))
                    rows.append(dict(task=task,arch=arch,seed=seed,checkpoint=checkpoint,events=events))
    save_json(args.output,dict(complete=True,rows=rows,
              note='A correct sentence or answer is an operational recovery event, not proof of future stability.'))


if __name__=='__main__':
    main()
