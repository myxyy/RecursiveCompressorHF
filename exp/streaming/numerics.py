"""Compare trained full/chunked/tokenwise distributions beyond training length."""
import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .models import build
from .tasks import batch
from .train import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--length', type=int, default=16385)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    blob = args.checkpoint.read_bytes()
    saved = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=False)
    config = saved['config']
    model = build(config['arch'], config['seed'], config['width'], config['layers']).to(args.device).eval()
    model.load_state_dict(saved['model'])
    x, y = batch(config['task'], args.length, 1, random.Random(777))
    x, y = x.to(args.device), y.to(args.device)
    result = dict(checkpoint=str(args.checkpoint), checkpoint_step=saved['step'],
                  checkpoint_sha256=hashlib.sha256(blob).hexdigest(), arch=config['arch'],
                  length=args.length, comparisons={})
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        reference = model(x).logits.float()
        result['reference_nll'] = float(F.cross_entropy(reference.flatten(0,1),y.flatten()))
        for mode in ('step','predict'):
            state, pieces = None, []
            if mode == 'step':
                for start in range(0,args.length,1024):
                    logits, state = model.step(x[:,start:start+1024],state)
                    pieces.append(logits.float())
                actual = torch.cat(pieces,1)
            else:
                for pos,token in enumerate(x.T):
                    logits, state = model.predict(token,state)
                    pieces.append(logits.float())
                    if pos % 4096 == 0:
                        print(json.dumps(dict(mode=mode,position=pos)),flush=True)
                actual = torch.stack(pieces,1)
            assert torch.isfinite(actual).all()
            differences = (actual-reference).abs()
            kl = F.kl_div(actual.log_softmax(-1),reference.softmax(-1),reduction='none').sum(-1)
            windows=[]
            for start in range(0,args.length,2048):
                end = min(args.length,start+2048)
                windows.append(dict(start=start,end=end,kl=float(kl[:,start:end].mean()),
                                    mean_abs=float(differences[:,start:end].mean()),
                                    max_abs=float(differences[:,start:end].max())))
            result['comparisons'][mode] = dict(kl=float(kl.mean()),max_kl=float(kl.max()),
                    mean_abs=float(differences.mean()),max_abs=float(differences.max()),
                    argmax_agreement=float((actual.argmax(-1)==reference.argmax(-1)).float().mean()),
                    nll=float(F.cross_entropy(actual.flatten(0,1),y.flatten())),windows=windows)
            assert max(w['kl'] for w in windows) < .001, result['comparisons'][mode]
    result['passed'] = True
    save_json(args.output,result)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
