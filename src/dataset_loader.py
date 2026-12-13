import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

if __package__:
    from .v1_paths import LABELED
else:
    from v1_paths import LABELED


def get_dataloaders(batch_size=32, num_workers=2, image_size=224,
                    val_workers=None, prefetch=4):
    train_dir = LABELED / "train"
    val_dir = LABELED / "val"

    # --- Sanity checks ---
    for path_name, path_value in {
        "Train directory": train_dir,
        "Validation directory": val_dir
    }.items():
        if not os.path.exists(path_value):
            raise FileNotFoundError(
                f"{path_name} not found at: {path_value}\n"
                "Prepare the V1 image split with force_train_split.py."
            )

    # --- Normalization (ImageNet mean/std for pretrained models)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # --- Transforms
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # --- Datasets
    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)

    # --- Dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=prefetch if num_workers else None,
        persistent_workers=num_workers > 0
    )

    if val_workers is None:
        val_workers = num_workers
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_workers,
        persistent_workers=val_workers > 0,
        pin_memory=True
    )

    class_names = train_dataset.classes

    # --- Summary printout ---
    print(f" Dataset paths resolved:")
    print(f"   Image split      : {LABELED}")
    print(f"   Train directory  : {train_dir}")
    print(f"   Validation dir   : {val_dir}")
    print(f"\nLoaded {len(class_names)} classes.")
    print(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    print(f"Classes: {class_names}")

    return train_loader, val_loader, class_names
