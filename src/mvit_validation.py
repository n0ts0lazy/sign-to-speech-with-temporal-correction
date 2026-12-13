"""Standalone validation, including a second score excluding train clip matches."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tqdm import tqdm

from .mvit_pilot import batches, data, device_batch, limits
from .video_model_definition import create_mvit_model
from .classifier_map import run_map


@torch.inference_mode()
def validation(model, parts, names, pool, *, loss_fn=None, epoch=1, epochs=1):
    start = time.perf_counter()
    seen = {path for path, _ in parts["train"]}
    rows = parts["val"]
    model.eval()
    predictions, losses = [], []
    loss_fn = loss_fn if loss_fn is not None else torch.nn.CrossEntropyLoss()
    steps = (len(rows)+5)//6
    hits = torch.zeros((), device="cuda", dtype=torch.long)
    count = 0
    with torch.autocast("cuda", dtype=torch.bfloat16), tqdm(
            total=steps, desc=f"Validation {epoch}/{epochs}", mininterval=1, dynamic_ncols=True) as bar:
        for step, batch in enumerate(batches(rows, pool), 1):
            x, y = device_batch(batch, True)
            logits = model(x)
            if logits.shape != (len(y), len(names)):
                raise ValueError("Validation classifier width mismatch")
            losses.append(loss_fn(logits, y))
            predictions.append(logits.argmax(1))
            hits += predictions[-1].eq(y).sum()
            count += len(y)
            if step % 16 == 0 or step == steps:
                avg, correct = torch.stack((torch.stack(losses).mean(), hits)).tolist()
                bar.set_postfix(loss=f"{avg:.4f}", acc=f"{100*correct/count:.2f}%", refresh=False)
            bar.update()
    predicted = torch.cat(predictions).tolist()
    matches = [guess == y for guess, (_, y) in zip(predicted, rows, strict=True)]
    unique = [hit for hit, (path, _) in zip(matches, rows) if path not in seen]
    return dict(val_loss=avg, val_seconds=time.perf_counter()-start,
                val_acc=100*sum(matches)/len(rows), val_hits=sum(matches),
                val_size=len(rows), nonoverlap_acc=100*sum(unique)/len(unique),
                nonoverlap_hits=sum(unique), nonoverlap_size=len(unique))


def audit(folder):
    job = limits()
    torch.set_num_threads(1)
    parts, names = data()
    saved = torch.load(folder / "pilot.pt", map_location="cpu", weights_only=True)
    if saved["classes"] != names or run_map(folder) != names:
        raise ValueError("Pilot classifier map mismatch")
    model = create_mvit_model(len(names), pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    model.cuda()
    with ThreadPoolExecutor(10) as pool:
        report = validation(model, parts, names, pool)
    print(report)
    (folder / "validation_audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
