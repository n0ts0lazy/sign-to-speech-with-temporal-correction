"""Track the paper's training peak separately from standalone validation."""
import json
import math
import os
from pathlib import Path

import torch

from .classifier_map import read_map
from .v1_paths import PROJECT, RESULTS, CHECKPOINTS


TARGETS = {"resnet": 100.0, "mvit": 73.04}


def atomic_save(payload, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class Snapshots:
    """Only evaluated epochs compete for best. Test scores are never used."""
    def __init__(self, directory, architecture, classes):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.arch = architecture
        self.classes = list(classes)
        self.target = TARGETS[architecture]
        self.index = self.root / "selection.json"
        self.records = json.loads(self.index.read_text()) if self.index.exists() else {}
        filename = "labels_asl.json" if architecture == "resnet" else "labels_wlasl.json"
        if self.classes != read_map(PROJECT / "config" / filename):
            raise ValueError("Checkpoint classes differ from runtime label order")

    def consider(self, state, epoch, train_acc, val_acc, *, training_state=None):
        head = "fc.weight" if self.arch == "resnet" else "head.1.weight"
        if state[head].shape[0] != len(self.classes):
            raise ValueError("Incompatible classifier")
        metrics = {"epoch": epoch, "train_acc": train_acc, "val_acc": val_acc}
        for acc in (train_acc, val_acc):
            if acc is not None and not 0 <= acc <= 100:
                raise ValueError("Invalid accuracy")
        scores = {"paper": -abs(train_acc - self.target), "best": val_acc}
        for role, score in scores.items():
            if score is None or score <= self.records.get(role, {}).get("score", -math.inf):
                continue
            entry = dict(metrics, role=role, architecture=self.arch, score=score,
                         paper_train_target=self.target, class_count=len(self.classes))
            payload = dict(entry, classes=self.classes, model=state)
            if training_state is not None:
                payload["training_state"] = training_state
            atomic_save(payload, self.root / (role + ".pt"))
            self.records[role] = entry
            tmp = self.index.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.records, indent=2))
            os.replace(tmp, self.index)


def package_resnet():
    latest = torch.load(RESULTS / "resnet_latest.pt", map_location="cpu", weights_only=True)
    pair = Snapshots(CHECKPOINTS / "resnet_pair", "resnet", latest["classes"])
    previous = None
    for row in latest["history"]:
        name = row["checkpoint"]
        if name != previous:
            weights = torch.load(CHECKPOINTS / name, map_location="cpu", weights_only=True)
            pair.consider(weights, row["epoch"], row["train_acc"], row["val_acc"])
        previous = name
    row = latest["history"][-1]
    pair.consider(latest["model"], row["epoch"], row["train_acc"], row["val_acc"])
    print(pair.records)


if __name__ == "__main__":
    package_resnet()
