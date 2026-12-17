"""Do SET and GET produce different movement at the identical ASSISTANT token?"""
import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

import torch

from exp.ablate_logkv.transfer import sha
from exp.independent_assoc import clocks
from exp.multihead_assoc.evaluate import store
from exp.streaming import tasks
from exp.sync_logkv.train import digest
from . import factory


@torch.inference_mode()
def probe(model, x):
    model.cpu().float().eval()
    # SET key value EOT ASSISTANT, or GET key EOT ASSISTANT.
    at = x == tasks.ASSISTANT
    row, col = at.nonzero(as_tuple=True)
    assert (col >= 4).all() and x[row, col-1].eq(tasks.EOT).all()
    get = x[row, col-3] == tasks.GET
    assert torch.equal(~get, x[row, col-4] == tasks.SET)
    histories = [[] for _ in model.blocks]
    mask = None

    def capture(i):
        def hook(mem, args):
            histories[i].append(mem.velocities(mem.pre(args[0]))[mask])
        return hook

    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            stack.callback(block.memory.register_forward_pre_hook(capture(i)).remove)
        state, order = None, []
        for start in range(0, x.size(1), 512):
            mask = at[:, start:start+512]
            order.append(get[(col >= start) & (col < start+512)])
            _, state = model.step(x[:, start:start+512], state)
    choose = torch.cat(order)
    layers = []
    for layer, trace in enumerate(histories):
        v = torch.cat(trace).double()
        actions = torch.cat((v, (1-v.sum(-1, keepdim=True)).clamp_min(0)), -1)
        a = actions[~choose].mean(0)
        b = actions[choose].mean(0)
        tv = (a-b).abs().sum(-1) / 2
        layers.append(dict(layer=layer, mean_tv=float(tv.mean()), heads=[
            dict(head=h, set=a[h].tolist(), get=b[h].tolist(), tv=float(tv[h]))
            for h in range(model.heads)]))
    assert layers[0]["mean_tv"] < 1e-6
    return dict(set_count=int((~get).sum()), get_count=int(get.sum()), layers=layers)


def run(root, dest, modes, seeds):
    torch.set_num_threads(2)
    x = clocks.examples("dialogue")[0][:, :2048]
    out = dict(shape=list(x.shape), inputs_sha256=sha(x), results={}, summary={})
    for mode in modes:
        runs = []
        for seed in seeds:
            path = factory.path(root, "dialogue", mode, seed, "phase")
            row = probe(factory.load(root, "dialogue", mode, seed), x)
            row.update(weights_sha256=digest(path), mode=mode, seed=seed)
            runs.append(row)
        out["results"][mode] = runs
        out["summary"][mode] = [mean(r["layers"][i]["mean_tv"] for r in runs)
                                for i in range(int(mode[1:]))]
        print(mode, out["summary"][mode], flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    store(dest / "commands.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=factory.ROOT)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--modes", choices=factory.MODES, nargs="+", default=factory.MODES)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    run(**vars(p.parse_args()))
