import os
import sys
import time
import argparse
import platform
import torch
import pandas as pd
from torch import nn, optim
from tqdm import tqdm

# Ensure project root is importable
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.dataset_loader import get_dataloaders
from src.model_definitions import make_resnet18
from src.v1_paths import RESULTS

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def set_seed(seed=42):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_model(model_name, num_classes):
    name = model_name.lower()
    if name in ["resnet", "resnet18"]:
        return make_resnet18(num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def save_checkpoint(model, accuracy, model_name, out_dir=None):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if out_dir is None:
        out_dir = os.path.join(project_root, "results", "windows", "checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{model_name}_{accuracy:.2f}_{timestamp}.pth"
    path = os.path.join(out_dir, filename)
    torch.save(model.state_dict(), path)
    print(f"Saved checkpoint: {path}")
    return filename, path


def train_model(model, model_name, train_loader, val_loader, device, num_epochs=200, lr=1e-4, patience=8):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    patience_counter = 0
    log_data = []

    log_dir = RESULTS
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"training_log_{model_name}.csv")

    print(f"\nModel Selected: {model_name}")
    print(f"Training for up to {num_epochs} epochs (early stop patience = {patience})\n")

    start_time = time.time()
    last_checkpoint_name = None

    for epoch in range(num_epochs):
        epoch_start = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}",
                                   unit="batch", dynamic_ncols=True):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        train_acc = 100 * correct / total
        avg_loss = running_loss / total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100 * val_correct / val_total
        epoch_time = time.time() - epoch_start

        print(f"Epoch [{epoch+1}/{num_epochs}] | "
              f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | "
              f"Loss: {avg_loss:.4f} | Time: {epoch_time:.2f}s")

        checkpoint_filename = None
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_filename, _ = save_checkpoint(model, val_acc, model_name)
            last_checkpoint_name = checkpoint_filename
            patience_counter = 0
        else:
            patience_counter += 1

        log_data.append({
            "epoch": epoch + 1,
            "model": model_name,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "loss": avg_loss,
            "epoch_time_sec": round(epoch_time, 2),
            "checkpoint": checkpoint_filename or last_checkpoint_name
        })
        # Keep the full training state separate from inference-only best weights.
        latest = log_dir / f"{model_name}_latest.pt"
        temp = latest.with_suffix(".pt.tmp")
        torch.save({
            "epoch": epoch + 1, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "best_val_acc": best_val_acc,
            "patience_counter": patience_counter, "patience": patience,
            "classes": train_loader.dataset.classes, "history": log_data,
        }, temp)
        os.replace(temp, latest)
        pd.DataFrame(log_data).to_csv(log_path + ".tmp", index=False)
        os.replace(log_path + ".tmp", log_path)
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs\n")
            break

    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time/60:.2f} minutes")

    print(f"Training log saved at: {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train model on labeled dataset")
    parser.add_argument("--model", type=str.lower, default="resnet", choices=["resnet", "resnet18"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--val_workers", type=int)
    parser.add_argument("--prefetch", type=int, default=4)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_cuda and device != "cuda":
        parser.error("CUDA required for this run. No GPU detected.")

    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        print("CUDA available:", torch.cuda.is_available())
        print(f"Using GPU: {gpu_name}")
    else:
        cpu_info = platform.processor() or platform.machine()
        print("CUDA available:", torch.cuda.is_available())
        print(f"Using CPU: {cpu_info}")

    set_seed(42)
    train_loader, val_loader, class_names = get_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers,
        val_workers=args.val_workers, prefetch=args.prefetch
    )
    model = build_model(args.model, num_classes=len(class_names)).to(device)

    train_model(model, args.model, train_loader, val_loader, device,
                num_epochs=args.epochs, lr=args.lr, patience=args.patience)

    print("\nTraining complete. Program exiting cleanly.")
