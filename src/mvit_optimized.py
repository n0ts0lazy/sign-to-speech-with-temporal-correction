"""Opt-in standalone training using measured pilot settings. No automatic start."""
import argparse
import csv
import os
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path

import torch

from .classifier_map import run_map, write_map
from .model_snapshots import Snapshots
from .mvit_fast import configure
from .mvit_pilot import data, initialize, training_objects, train_epoch
from .mvit_validation import validation
from .video_model_definition import create_mvit_model
from .v1_paths import RESULTS
from .wlasl_train_model import freeze_backbone_until_epoch, lr_with_warmup_and_cosine, set_lr

EPOCHS = 500
FIELDS = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "train_seconds",
          "val_seconds", "clips_per_second", "nonoverlap_acc", "lr", "patience_counter",
          "best_epoch", "paper_epoch")


def log_epoch(path, row=None):
    with path.open("x" if row is None else "a", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if row is None:
            writer.writeheader()
        else:
            writer.writerow({key: row[key] for key in FIELDS})
        stream.flush()
        os.fsync(stream.fileno())


def load_settings(pilot, names):
    metrics = json.loads((pilot / "metrics.json").read_text())
    audit = json.loads((pilot / "validation_audit.json").read_text())
    if (metrics["epoch"] != 1 or not isinstance(metrics["buffered"], bool)
            or audit["val_size"] != 3916
            or metrics["clips_per_second"] < 1.25 * 8328 / 481.2
            or run_map(pilot) != names):
        raise ValueError("Expected a completed and audited WLASL-2000 pilot")
    return metrics["buffered"]


def compatible_backbone(path, width):
    """Load the local torchvision K400 model, excluding only its old classifier."""
    from torchvision.models.video import MViT_V2_S_Weights
    prefix = Path(MViT_V2_S_Weights.DEFAULT.url).stem.rsplit("-", 1)[-1]
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if not digest.startswith(prefix):
        raise ValueError("Expected the installed torchvision MViT-v2-S Kinetics checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = create_mvit_model(width, pretrained=False)
    for key in ("head.1.weight", "head.1.bias"):
        state[key] = model.state_dict()[key]
    model.load_state_dict(state, strict=True)
    # The cached clips are RGB in [0, 1]. Match K400 normalization on the GPU.
    model.register_forward_pre_hook(lambda module, inputs: (inputs[0].sub(0.45).div_(0.225),))
    print("Loaded all 395 Kinetics backbone tensors. New classifier width:", width)
    return model.cuda()


def run(pilot, weights):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), "No process CPU, RAM or VRAM caps")
    parts, names = data()
    buffered = load_settings(pilot, names)
    out = RESULTS / datetime.now().strftime("mvit_full_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    write_map(out / "labels_wlasl.json", names)
    pair = Snapshots(out, "mvit", names)
    model = initialize(len(names)) if weights is None else compatible_backbone(weights, len(names))
    configure(model, "compact")
    print("GPU-cached positional indices | BF16 attention probabilities | batch 6")
    transform = dict(rgb=True, frames=16, size=224,
                     mean=0.45 if weights is not None else 0.,
                     std=0.225 if weights is not None else 1.)
    print(f"Full training | {EPOCHS} epochs max | validation every epoch | patience 50")
    csv_path = out / "training_log_mvit.csv"
    log_epoch(csv_path)
    print("CSV", csv_path)
    (out / "settings.json").write_text(json.dumps({
        "pilot": str(pilot), "buffered": buffered,
        "initialization": str(weights) if weights is not None else "historical_partial",
        "precision": "BF16 autocast", "attention": "compact", "batch_size": 6,
        "seed": 42, "input": transform, "epochs": EPOCHS, "eval_every": 1, "patience": 50
    }, indent=2))
    loss_fn, optimizer = training_objects(model, parts["train"], names)
    stale, best_acc, best_loss = 0, 0., float("inf")
    with ThreadPoolExecutor(10) as pool:
        for epoch in range(1, EPOCHS + 1):
            freeze_backbone_until_epoch(model, epoch)
            lr = lr_with_warmup_and_cosine(3e-4, epoch, EPOCHS)
            set_lr(optimizer, lr)
            row = train_epoch(model, parts["train"], optimizer, loss_fn, out,
                              pool, epoch=epoch, buffered=buffered, epochs=EPOCHS)
            row.update(train_loss=row["loss"], lr=lr)
            if row["train_acc"] > best_acc + .05 or row["loss"] < best_loss - 1e-4:
                stale, best_acc, best_loss = 0, row["train_acc"], row["loss"]
            else:
                stale += 1
            # Score every epoch for selection. The test pool has no role here.
            row.update(validation(model, parts, names, pool, loss_fn=loss_fn, epoch=epoch, epochs=EPOCHS))
            pair.consider(model.state_dict(), epoch, row["train_acc"], row["val_acc"],
                          training_state=dict(optimizer=optimizer.state_dict(), metrics=row, input=transform,
                                              attention="compact",
                                              patience_counter=stale, best_train_acc=best_acc,
                                              best_train_loss=best_loss, rng=torch.get_rng_state(),
                                              cuda_rng=torch.cuda.get_rng_state()))
            row.update(patience_counter=stale, best_epoch=pair.records["best"]["epoch"],
                       paper_epoch=pair.records["paper"]["epoch"])
            log_epoch(csv_path, row)
            print(f"Epoch {epoch}/{EPOCHS} | train {row['train_acc']:.3f}% loss {row['loss']:.4f} | "
                  f"val {row['val_acc']:.3f}% loss {row['val_loss']:.4f} | patience {stale}/50")
            print(f"Best epoch {row['best_epoch']} | Paper epoch {row['paper_epoch']} | "
                  f"{row['clips_per_second']:.2f} clips/s")
            if stale >= 50:
                print(f"Early stopping at epoch {epoch}")
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-run-after-review", action="store_true", required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--kinetics-weights", type=Path)
    source.add_argument("--historical-partial", action="store_true")
    args = parser.parse_args()
    run(args.pilot, args.kinetics_weights)
