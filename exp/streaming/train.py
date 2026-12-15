"""Single GPU, paired online datasets and next-token language modeling."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .models import build
from .tasks import batch


def save_json(path, obj):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--task', choices=['pcfg', 'dialogue'], required=True)
    parser.add_argument('--arch', choices=['transformer', 'logkv'], required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--max-length', type=int, default=2048)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--eval-interval', type=int, default=500)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    model = build(args.arch, args.seed, args.width, args.layers)
    config = {**vars(args), 'run_dir': str(args.run_dir),
              'parameters': sum(p.numel() for p in model.parameters()),
              'initial_state_sha256': state_hash(model), 'loss': 'next-token CE',
              'loss_mask': 'all' if args.task == 'pcfg' else 'assistant only',
              'position': 'RoPE theta=10000' if args.arch == 'transformer' else 'none',
              'logkv_config': model.config.to_dict()}
    save_json(args.run_dir / 'config.json', config)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    rng = random.Random(10000 + args.seed)
    length_rng = random.Random(20000 + args.seed)
    lengths = [n for n in (256, 512, 1024, 2048) if n <= args.max_length]
    if not lengths:
        lengths = [args.max_length]
    validation = [batch(args.task, args.max_length, 8, random.Random(30000+i)) for i in range(4)]
    started, tokens, supervised_tokens, best = time.monotonic(), 0, 0, float('inf')
    data_hash = hashlib.sha256()
    log = (args.run_dir / 'train.jsonl').open('x', buffering=1)
    running_loss, running_weight = 0., 0

    def checkpoint(name, step, val):
        destination = args.run_dir / (name + '.pt')
        temp = destination.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        config=config, step=step, validation=val, tokens=tokens,
                        data_rng=rng.getstate(), length_rng=length_rng.getstate(),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()
                        if args.device.startswith('cuda') else None), temp)
        temp.replace(destination)

    for step in range(1, args.steps+1):
        model.train()
        length = length_rng.choice(lengths)
        x, y = batch(args.task, length, args.batch_size, rng)
        data_hash.update(x.numpy().tobytes())
        data_hash.update(y.numpy().tobytes())
        weight = int((y != -100).sum())
        tokens += x.numel()
        supervised_tokens += weight
        x, y = x.to(args.device), y.to(args.device)
        decay = .1 + .9 * .5 * (1 + math.cos(math.pi * max(0, step-args.warmup) / max(1, args.steps-args.warmup)))
        lr = args.lr * min(1., step / args.warmup) * decay
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.device.startswith('cuda')):
            loss = model(x, labels=y).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite loss at {step}')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        running_loss += loss.item() * weight
        running_weight += weight
        if step % 50 == 0 or step == args.steps:
            record = dict(step=step, train_nll=running_loss/running_weight, tokens=tokens,
                          supervised_tokens=supervised_tokens, lr=lr, grad_norm=float(grad_norm),
                          seconds=time.monotonic()-started, data_sha256=data_hash.hexdigest())
            log.write(json.dumps(record)+'\n')
            print(json.dumps(record), flush=True)
            running_loss, running_weight = 0., 0
        if step % args.eval_interval == 0 or step == args.steps:
            model.eval()
            total_loss, correct, count = 0., 0, 0
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.device.startswith('cuda')):
                for vx, vy in validation:
                    vx, vy = vx.to(args.device), vy.to(args.device)
                    logits = model(vx).logits.float()
                    mask = vy != -100
                    total_loss += F.cross_entropy(logits.flatten(0, 1), vy.flatten(), reduction='sum').item()
                    correct += int(((logits.argmax(-1) == vy) & mask).sum())
                    count += int(mask.sum())
            val = dict(nll=total_loss/count, token_accuracy=correct/count, count=count)
            record = dict(step=step, validation=val, seconds=time.monotonic()-started)
            log.write(json.dumps(record)+'\n')
            print(json.dumps(record), flush=True)
            if val['nll'] < best:
                best = val['nll']
                checkpoint('best', step, val)
            checkpoint('latest', step, val)
    checkpoint('final', args.steps, val)
    save_json(args.run_dir / 'complete.json', dict(steps=args.steps, tokens=tokens,
              supervised_tokens=supervised_tokens, data_sha256=data_hash.hexdigest(),
              seconds=time.monotonic()-started, best_validation_nll=best,
              final_validation=val, peak_cuda_bytes=torch.cuda.max_memory_allocated()
              if args.device.startswith('cuda') else 0))
    log.close()


if __name__ == '__main__':
    main()
