"""Per-stream diversity and periodic loops, compared with the PCFG oracle."""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np
import torch

from .train import save_json


def periodic_span(tokens, max_period=16):
    x=np.asarray(tokens)
    best=dict(span=0,period=None,start=None)
    for period in range(1,min(max_period,len(x)//8)+1):
        equal=x[period:]==x[:-period]
        stops=np.r_[-1,np.flatnonzero(~equal),len(equal)]
        runs=np.diff(stops)-1
        index=int(runs.argmax())
        span=int(runs[index])+period
        if span>=8*period and span>best['span']:
            best=dict(span=span,period=period,start=int(stops[index]+1))
    return best


def local_stats(tokens):
    counts=collections.Counter(tokens)
    n=len(tokens)
    grams=collections.Counter(tuple(tokens[i:i+4]) for i in range(max(0,n-3)))
    return dict(tokens=n,entropy_bits=-sum((v/n)*math.log2(v/n) for v in counts.values()),
                distinct_4=len(grams)/max(1,n-3),
                most_common_4_fraction=max(grams.values(),default=0)/max(1,n-3),
                **{f'periodic_{k}':v for k,v in periodic_span(tokens).items()})


def analyze(history):
    result=[]
    for replica,tensor in enumerate(history):
        tokens=tensor.tolist()[1:]  # omit BOS
        windows=[dict(end_position=end,**local_stats(tokens[end-4096:end])) for end in range(4096,len(tokens)+1,4096)]
        tail=periodic_span(tokens[32768:])
        example=None
        if tail['start'] is not None:
            start=32768+tail['start']
            example=tokens[start:start+min(64,tail['span'])]
        result.append(dict(replica=replica,windows=windows,late_periodic=tail,periodic_example_ids=example))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=json.loads(args.results.read_text());assert report['complete']
    rows=[]
    for cell in report['cells']:
        if cell['task']!='pcfg':
            continue
        trace=torch.load(Path(cell['source']).with_suffix('.pt'),map_location='cpu',weights_only=True)
        rows.append(dict(**{k:cell[k] for k in ('arch','seed','checkpoint','mode')},
                         replicas=analyze(trace['history'])))
    save_json(args.output,dict(complete=True,rows=rows,
              note='4-gram diversity uses separate 4096-token windows per stream; periodic spans require at least 8 cycles, period 1..16. Gold histories are the oracle reference.'))


if __name__=='__main__':
    main()
