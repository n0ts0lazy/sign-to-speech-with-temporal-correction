# Configuration file for paths, hyperparameters, etc.
import os, json
from torchvision import datasets

if __package__:
    from .v1_paths import LABELED, VIDEO, WLASL
    from .classifier_map import training_labels, write_map
    from .wlasl_dataset_loader import WLASLDataset
else:
    from v1_paths import LABELED, VIDEO, WLASL
    from classifier_map import training_labels, write_map
    from wlasl_dataset_loader import WLASLDataset

def generate_asl_labels():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    train_dir = LABELED / "train"
    config_dir = os.path.join(project_root, "config")
    os.makedirs(config_dir, exist_ok=True)

    # Load ASL dataset structure
    train_dataset = datasets.ImageFolder(root=train_dir)
    label_map = {i: cls for i, cls in enumerate(train_dataset.classes)}

    out_path = os.path.join(config_dir, "labels_asl.json")
    json.dump(label_map, open(out_path, "w"), indent=2)
    print(f"✅ Saved ASL label map to {out_path}")
    print(f"Classes ({len(label_map)}): {list(label_map.values())[:10]}...")


def generate_wlasl_labels():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    config_dir = os.path.join(project_root, "config")
    os.makedirs(config_dir, exist_ok=True)

    names = training_labels(WLASLDataset(WLASL / "WLASL_v0.3.json", WLASL / "videos").samples)
    if len(names) != 2000:
        raise ValueError("Incomplete WLASL-2000 training vocabulary")

    out_path = os.path.join(config_dir, "labels_wlasl.json")
    write_map(out_path, names)
    print(f"✅ Saved WLASL label map to {out_path}")
    print(f"Classes ({len(names)}): {names[:10]}...")


if __name__ == "__main__":
    generate_asl_labels()
    generate_wlasl_labels()
