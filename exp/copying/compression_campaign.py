"""Fixed-M10 next-query/mean-key experiment, with an isolated frozen source.

Run --phase prepare in the working tree, then use the printed source directory
for preflight and run. Each task owns one GPU and a separate checkpoint tree.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

BASE = Path('/mnt/raid0/RecursiveCompressor/experiments/logkv-causal-conv-20260914')
TASKS = ('copying', 'selective-copying')
NAME = 'next-mean-amplify'


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        assert sha(root / name) == digest, name


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[2]
    for folder in ('models', 'exp'):
        shutil.copytree(repo / folder, root / 'source' / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('pyproject.toml', 'uv.lock'):
        shutil.copy2(repo / name, root / 'source' / name)
    shutil.copytree(BASE / 'initial_model', root / 'initial_model')
    baseline = repo / 'doc/experiments/logkv-causal-conv-20260914/results/metrics.json'
    shutil.copy2(baseline, root / 'baseline-metrics.json')
    files = {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file()}
    save(root / 'manifest.json', dict(files=files,
         base_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
         initial_source=str(BASE / 'initial_model'), prepared_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print(root / 'source', flush=True)


def task_module(mode):
    from exp.copying import task as copying
    from exp.selective_copying import task as selective
    return copying if mode == 'copying' else selective


def training(root, mode, steps, name, fullsize=False, *,
             compression_query='next', compression_key='mean', level_amplify=True):
    import torch
    from safetensors.torch import load_file
    from exp.copying import train
    task = task_module(mode)
    run = root / 'exp' / mode / name
    if run.exists():
        raise FileExistsError(run)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    original = train.LogKVLM
    initial = load_file(root / 'initial_model/model.safetensors')

    class Initialized(original):
        def __init__(self, config):
            super().__init__(config)
            assert config.compression_query == compression_query and config.compression_key == compression_key
            assert config.level_amplify == level_amplify and not config.phase_emb
            assert not config.no_level_bias and not config.learnable_decay
            self.load_state_dict(initial, strict=True)
            assert all(torch.equal(v, initial[k]) for k, v in self.state_dict().items())
            save(run / 'initialization.json', dict(shared_initial_sha256=sha(root / 'initial_model/model.safetensors'),
                 task=mode, parameters=sum(p.numel() for p in self.parameters()),
                 compression_query=compression_query, compression_key=compression_key,
                 level_amplify=level_amplify))

    train.LogKVLM = Initialized
    sys.argv = ['train', '--run-name', name, '--arch', 'logkv', '--device', '0',
                '--steps', str(steps), '--t-dist', 'loguniform', '--phase-levels', '2',
                '--compression-query', compression_query, '--compression-key', compression_key]
    if level_amplify:
        sys.argv.append('--level-amplify')
    if fullsize:
        from models.logkv.configuration import LogKVConfig
        cfg = LogKVConfig(vocab_size=task.VOCAB_SIZE, d_model=512, d_ff=1024, num_heads=8,
                          num_layers=2, chunk_size=4, conv_kernel_size=4, self_slot=True,
                          gated_attention=True, compression_query=compression_query,
                          compression_key=compression_key, level_amplify=level_amplify)
        model = original(cfg).cuda()
        ids, labels = task.make_batch(2028, 64, generator=torch.Generator().manual_seed(0), device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(ids, labels=labels).loss
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        del model, ids, labels, loss
        torch.cuda.empty_cache()
    started = time.monotonic()
    train.main(task=task)
    torch.cuda.synchronize()
    save(run / 'timing.json', dict(seconds=time.monotonic()-started, steps=steps,
         peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(0)))


def evaluation(root, mode, name, smoke=False):
    import torch
    from models.logkv.modeling import LogKVLM
    from exp.copying import evaluate
    task = task_module(mode)
    run = root / 'exp' / mode / name
    for checkpoint, directory in [('best', 'model_best'), ('final', 'model')]:
        destination = run / f'evaluation-{checkpoint}.json'
        if destination.exists():
            raise FileExistsError(destination)
        model = LogKVLM.from_pretrained(run / directory).to(device='cuda', dtype=torch.bfloat16).eval()
        generator = torch.Generator().manual_seed(12345)
        results = {}
        for horizon in ([3, 16, 65] if smoke else evaluate.build_t_grid(17)):
            observations = []
            def score(logits, labels):
                pred, target = logits[:, -10:].argmax(-1).cpu(), labels[:, -10:].cpu()
                observations.extend(dict(target=t, prediction=p) for t, p in zip(target.tolist(), pred.tolist()))
                return task.score_logits(logits, labels)
            observer = SimpleNamespace(MEMORY_LEN=task.MEMORY_LEN, make_batch=task.make_batch, score_logits=score)
            samples = 8 if smoke else 256
            token, string = evaluate.eval_horizon(model, horizon, samples, generator, torch.device('cuda'), True, observer)
            correct = sum(sum(a == b for a, b in zip(r['target'], r['prediction'])) for r in observations)
            exact = sum(r['target'] == r['prediction'] for r in observations)
            assert len(observations) == samples and correct / (samples*10) == token and exact/samples == string
            results[str(horizon)] = dict(token_acc=token, string_acc=string, n=samples,
                                        token_correct=correct, string_correct=exact, observations=observations)
            print(f'{mode} {checkpoint} T={horizon}: {exact}/{samples}, token={token:.6f}', flush=True)
            save(destination, dict(task=mode, checkpoint=checkpoint, results=results,
                 checkpoint_sha256=sha(run / directory / 'model.safetensors'), complete=False))
        save(destination, dict(task=mode, checkpoint=checkpoint, results=results,
             checkpoint_sha256=sha(run / directory / 'model.safetensors'), complete=True))
        del model
        torch.cuda.empty_cache()


def workers(root, phase, timeout):
    processes, logs = [], []
    try:
        for gpu, mode in enumerate(TASKS):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), DATA_DIR=str(root),
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1',
                       CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
            log = (root / f'{phase}-{mode}.log').open('x')
            logs.append(log)
            processes.append(subprocess.Popen([sys.executable, '-m', 'exp.copying.compression_campaign',
                  '--root', str(root), '--phase', phase, '--task', mode], cwd=root / 'source', env=env,
                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        deadline = time.monotonic() + timeout
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError('Task worker failed; see logs')
            if time.monotonic() > deadline:
                raise TimeoutError('Experiment time limit')
            time.sleep(5)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError('Task worker failed')
    finally:
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepare', 'preflight', 'run'], required=True)
    parser.add_argument('--task', choices=TASKS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.phase == 'prepare':
        return prepare(root)
    verify(root)
    if args.task:
        name = 'preflight' if args.phase == 'preflight' else NAME
        training(root, args.task, 300 if args.phase == 'preflight' else 50000, name,
                 fullsize=args.phase == 'preflight')
        evaluation(root, args.task, name, smoke=args.phase == 'preflight')
        return
    state = root / f'{args.phase}.json'
    if state.exists():
        raise FileExistsError(state)
    start = time.time()
    timeout = 1800
    if args.phase == 'run':
        preflight = json.loads((root / 'preflight.json').read_text())
        assert preflight['state'] == 'complete' and preflight['estimated_hours'] < 7.5
        timeout = preflight['started_unix'] + 7.5*3600 - start
        assert timeout > preflight['estimated_hours']*3600, 'Insufficient remaining time; review before launch'
    record = dict(state='running', started_unix=start, pid=os.getpid(), tasks=list(TASKS))
    save(state, record)
    try:
        workers(root, args.phase, timeout)
        verify(root)
        if args.phase == 'preflight':
            seconds = [json.loads((root/'exp'/m/'preflight/timing.json').read_text())['seconds'] for m in TASKS]
            record['estimated_hours'] = max(seconds)*50000/300*1.15/3600+1
        record['state'] = 'complete'
    except BaseException as error:
        record.update(state='failed', error=str(error))
        raise
    finally:
        record['elapsed_seconds'] = time.time()-start
        save(state, record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
