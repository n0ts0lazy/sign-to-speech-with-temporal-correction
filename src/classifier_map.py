import json
from pathlib import Path


def training_labels(samples):
    names = sorted({label.strip().lower() for _, label in samples})
    if not names or not names[0]:
        raise ValueError("Invalid training vocabulary")
    return names


def write_map(path, names):
    Path(path).write_text(json.dumps(dict(enumerate(names)), indent=2), encoding="utf8")


def read_map(path):
    mapping = json.loads(Path(path).read_text(encoding="utf8"))
    names = [mapping[str(i)] for i in range(len(mapping))]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Empty or duplicate labels in {path}")
    return names


def predict_label(logits, names):
    if logits.shape != (1, len(names)):
        raise ValueError(f"Classifier {logits.shape} incompatible with {len(names)} labels")
    return names[int(logits[0].argmax())]


def run_map(folder):
    """Check archived runs against the shared map when their copies were deduplicated."""
    import hashlib
    local = Path(folder) / "labels_wlasl.json"
    if local.exists():
        return read_map(local)
    shared = Path(__file__).resolve().parents[1] / "config" / local.name
    hashes = json.loads((local.parent.parent / "label_hashes.json").read_text())
    digest = hashlib.sha256(shared.read_text(encoding="utf8").encode("utf8")).hexdigest()
    if hashes[local.parent.name] != digest:
        raise ValueError("The shared vocabulary has changed since training")
    return read_map(shared)
