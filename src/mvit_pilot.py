"""Single-pass CUDA benchmark. No epoch loop, resume, or automatic continuation."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from tqdm import tqdm

from .classifier_map import read_map, training_labels, write_map
from .v1_paths import PROJECT, VIDEO, WLASL, RESULTS
from .video_model_definition import create_mvit_model
from .wlasl_train_model import TransferTrial, freeze_backbone_until_epoch, lr_with_warmup_and_cosine
from .wlasl_dataset_loader import read_cached_frames


def limits():
    import win32api
    import win32job as jobs
    job = jobs.CreateJobObject(None, "")
    key = jobs.JobObjectExtendedLimitInformation
    info = jobs.QueryInformationJobObject(job, key)
    basic = info["BasicLimitInformation"]
    basic["LimitFlags"] = jobs.JOB_OBJECT_LIMIT_AFFINITY | jobs.JOB_OBJECT_LIMIT_JOB_MEMORY
    basic["Affinity"] = ((1 << os.cpu_count()) - 1) & ~3
    info["JobMemoryLimit"] = 48 * 2**30
    jobs.SetInformationJobObject(job, key, info)
    jobs.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This pilot requires CUDA and BF16")
    free, total = torch.cuda.mem_get_info()
    budget = min(total - 2 * 2**30, free)
    torch.cuda.set_per_process_memory_fraction(budget / total)
    print(torch.cuda.get_device_name(), "BF16 | 22 CPUs | 48 GiB commit |",
          f"{budget/2**30:.2f} GiB allocator ceiling")
    return job


def data():
    entries = json.loads((WLASL / "WLASL_v0.3.json").read_text())
    index = json.loads((VIDEO / "cache_index.json").read_text())
    parts = {"train": [], "val": [], "test": []}
    for item in entries:
        for row in item["instances"]:
            vid = row["video_id"]
            parts[row["split"]].append((vid, item["gloss"].strip().lower()))
    names = training_labels(parts["train"])
    if len(names) != 2000 or names != read_map(PROJECT / "config/labels_wlasl.json"):
        raise ValueError("Mismatch between classifier and runtime vocabulary")
    lookup = {v: i for i, v in enumerate(names)}
    if len(index) != 21083 or sum(map(len, parts.values())) != len(index):
        raise ValueError("Incomplete cache")
    for split, rows in parts.items():
        parts[split] = [(VIDEO / "mvit_cache" / index[vid], lookup[g]) for vid, g in rows]
        print(split, len(rows), "clips")
    return parts, names


def fetch(rows):
    pixels = torch.empty((len(rows), 3, 16, 224, 224), dtype=torch.uint8, pin_memory=True)
    labels = torch.empty(len(rows), dtype=torch.long, pin_memory=True)
    for i, (path, label) in enumerate(rows):
        frames = read_cached_frames(path, pixels=True)
        if frames is None:
            raise ValueError(f"Invalid cached video {path}")
        pixels[i].copy_(frames.transpose(0, 1))
        labels[i] = label
    return pixels, labels


def batches(rows, pool, size=6):
    # Bound pinned memory and overlap cached reads with GPU work.
    pending = deque()
    for i in range(0, len(rows), size):
        pending.append(pool.submit(fetch, rows[i:i+size]))
        if len(pending) >= 24:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def device_batch(batch, buffered):
    x, y = batch
    return x.cuda(non_blocking=buffered).float().div_(255), y.cuda(non_blocking=buffered)


def initialize(width):
    model = create_mvit_model(width, pretrained=False)
    # Preserve V1's partial PyTorchVideo transfer using only the local cached tensors.
    path = Path(torch.hub.get_dir()) / "checkpoints/MVIT_B_16x4.pyth"
    src = torch.load(path, map_location="cpu", weights_only=True)["model_state"]
    dst = model.state_dict()
    matches = {k: v for k, v in src.items() if k in dst and v.shape == dst[k].shape}
    if not matches or model.head[1].out_features != width:
        raise ValueError("Unexpected model or classifier")
    model.load_state_dict(matches, strict=False)
    print(f"V1 partial transfer: {len(matches)}/{len(dst)} tensors. Head width {width}")
    freeze_backbone_until_epoch(model, 1)
    return model.cuda()


@torch.inference_mode()
def evaluate(model, rows, pool, split):
    model.eval()
    start = time.perf_counter()
    correct = torch.zeros((), device="cuda", dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in tqdm(batches(rows, pool), total=math.ceil(len(rows)/6),
                          desc=split, dynamic_ncols=True, mininterval=1):
            x, y = device_batch(batch, True)
            logits = model(x)
            correct += logits.argmax(1).eq(y).sum()
    hits = correct.item()
    print(f"{split}: {hits}/{len(rows)}, {time.perf_counter()-start:.2f}s")
    return hits


def training_objects(model, rows, names):
    counts = np.bincount([y for _, y in rows], minlength=len(names))
    weights = np.where(counts <= 2, 0.5, 1.).astype(np.float32)
    weights *= len(weights) / weights.sum()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights).cuda())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_with_warmup_and_cosine(3e-4, 1, 400),
                                  weight_decay=1e-3, fused=True)
    return loss_fn, optimizer


def train_epoch(model, rows, optimizer, loss_fn, out, pool, epoch=1, buffered=None, epochs=1):
    trial = TransferTrial()
    if buffered is not None:
        trial.buffered = buffered
    n = math.ceil(len(rows)/6)
    train = [rows[i] for i in torch.randperm(len(rows)).tolist()]
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    total = correct = 0
    loss_sum = 0.
    pending = []
    model.train()
    with torch.enable_grad():
        desc = f"Train {epoch}/{epochs}"
        with tqdm(total=n, desc=desc, dynamic_ncols=True, mininterval=1) as bar:
            for step, batch in enumerate(batches(train, pool), 1):
                x, y = device_batch(batch, trial.buffered)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = loss_fn(logits, y)
                loss.backward()
                optimizer.step()
                total += y.numel()
                pending.append(torch.stack((loss.detach(), logits.detach().argmax(1).eq(y).sum())))
                if not trial.buffered or step % 8 == 0 or step == n:
                    loss_delta, hits = torch.stack(pending).sum(0).tolist()
                    pending.clear()
                    if not math.isfinite(loss_delta):
                        raise FloatingPointError("Non-finite training loss")
                    correct += int(hits)
                    loss_sum += loss_delta
                    if buffered is None:
                        trial.observe(step, total)
                    bar.set_postfix(loss=f"{loss_sum/step:.4f}", acc=f"{100*correct/total:.2f}%", refresh=False)
                bar.update()
                if step % 100 == 0 or step == n:
                    (out / "progress.txt").write_text(f"{step}/{n} | {total} clips | {time.perf_counter()-start:.2f}s")
                if buffered is None and step == trial.required_batches:
                    (out / "trial.json").write_text(json.dumps(trial.rates))
        seconds = time.perf_counter()-start
        assert total == len(rows)
        metrics = dict(epoch=epoch, train_acc=100*correct/total, loss=loss_sum/n,
                       train_seconds=seconds, clips_per_second=total/seconds,
                       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                       buffered=trial.buffered, blocks=trial.rates)
        if buffered is None:
            print(metrics)
        return metrics


def main():
    job = limits()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    parts, names = data()
    out = RESULTS / datetime.now().strftime("mvit_pilot_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    write_map(out / "labels_wlasl.json", names)
    model = initialize(len(names))
    rows = parts["train"]
    loss_fn, optimizer = training_objects(model, rows, names)
    with ThreadPoolExecutor(10) as pool:
        metrics = train_epoch(model, rows, optimizer, loss_fn, out, pool)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        classes=names, epoch=1), out / "pilot.pt")
        hits = evaluate(model, parts["val"], pool, "Validation")
        metrics["val_acc"] = 100*hits/len(parts["val"])
        test_hits = evaluate(model, parts["test"], pool, "Legacy pool supplement")
        metrics["pooled_acc"] = 100*(hits+test_hits)/(len(parts["val"])+len(parts["test"]))
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(metrics)
        print("Single epoch complete. Full training disabled.")


if __name__ == "__main__":
    main()
