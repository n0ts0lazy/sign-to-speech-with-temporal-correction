"""Disposable A/B timing on identical real batches. Never writes model weights."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
import time
import torch
from torch.nn import functional as F

from .mvit_fast import configure
from .mvit_optimized import compatible_backbone
from .mvit_pilot import data, device_batch, fetch, training_objects
from .v1_paths import RESULTS
from .wlasl_train_model import freeze_backbone_until_epoch


def measure(mode, samples, rows, names, phase=1, steps=12):
    torch.manual_seed(42)
    path = Path(torch.hub.get_dir()) / "checkpoints/mvit_v2_s-ae3be167.pth"
    model = configure(compatible_backbone(path, len(names)), mode)
    freeze_backbone_until_epoch(model, phase)
    loss_fn, opt = training_objects(model, rows, names)
    torch.cuda.reset_peak_memory_stats()

    def step(batch, update=True):
        x, y = device_batch(batch, True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(x)
            loss = loss_fn(output, y)
        loss.backward()
        if update:
            opt.step()
        return output.detach(), loss.detach()

    model.eval()
    out, loss = step(samples[0], False)
    grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    signature = (out.float().flatten().cpu(), grad.cpu())
    del grad
    model.train()
    for batch in samples[:4]:
        step(batch)
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(steps):
            _, loss = step(samples[i % len(samples)])
        torch.cuda.synchronize()
        times.append(steps*6/(time.perf_counter()-start))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
    return signature, dict(rates=times, median=median(times),
                           peak_gib=torch.cuda.max_memory_allocated()/2**30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=[1,21], default=1)
    parser.add_argument("--modes", nargs="+", default=["indices", "layout", "sdpa", "compact", "fused"])
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    parts, names = data()
    rows = parts["train"]
    gen = torch.Generator().manual_seed(72)
    selected = [rows[i] for i in torch.randperm(len(rows), generator=gen)[:72]]
    samples = [fetch(selected[i:i+6]) for i in range(0, len(selected), 6)]
    results = {}
    for mode in ("stock", *args.modes):
        gc.collect()
        torch.cuda.empty_cache()
        print("Benchmark:", mode, flush=True)
        try:
            sig, stats = measure(mode, samples, rows, names, args.phase, args.steps)
            if mode == "stock":
                reference = sig
            stats["relative_deltas"] = [float((x-y).norm()/y.norm()) for x,y in zip(sig, reference)]
            stats["cosines"] = [float(F.cosine_similarity(x.double(),y.double(),dim=0)) for x,y in zip(sig, reference)]
            print(mode, stats, flush=True)
            results[mode] = stats
        except RuntimeError as error:
            if mode == "stock":
                raise
            print(mode, str(error)[:300])
        (RESULTS / f"mvit_speed_phase{args.phase}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
