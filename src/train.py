import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score

from model import LungLens3DNet


class NodulePatchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, patches_dir: str, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.patches_dir = patches_dir
        self.augment = augment
        self.rng = np.random.default_rng(42)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        patch_path = os.path.join(self.patches_dir, row["patch_file"])
        patch = np.load(patch_path).astype(np.float32)  # (D, H, W)

        if self.augment:
            # Random 3D axis flips
            for axis in (0, 1, 2):
                if self.rng.random() > 0.5:
                    patch = np.flip(patch, axis=axis).copy()
            # Random 90-degree axial rotation
            k = int(self.rng.integers(0, 4))
            if k > 0:
                patch = np.rot90(patch, k=k, axes=(1, 2)).copy()

        tensor = torch.from_numpy(patch).unsqueeze(0)  # (1, D, H, W)
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return tensor, label


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_model(
    data_dir: str = "data/processed",
    model_dir: str = "models",
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-3,
):
    os.makedirs(model_dir, exist_ok=True)
    meta_path = os.path.join(data_dir, "dataset_metadata.csv")
    patches_dir = os.path.join(data_dir, "patches")

    df = pd.read_csv(meta_path)
    if len(df) < 4:
        raise ValueError("Not enough patches to split into train/val. Run preprocess.py first.")

    train_df, val_df = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df["label"]
    )

    train_ds = NodulePatchDataset(train_df, patches_dir, augment=True)
    val_ds = NodulePatchDataset(val_df, patches_dir, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = get_device()
    print(f"Training LungLens3DNet on device: {device} | Train: {len(train_ds)}, Val: {len(val_ds)}")

    model = LungLens3DNet(in_channels=1, dropout=0.3).to(device)

    # Handle class imbalance dynamically
    num_pos = max(int((train_df["label"] == 1).sum()), 1)
    num_neg = max(int((train_df["label"] == 0).sum()), 1)
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_metrics = {}
    best_model_path = os.path.join(model_dir, "lunglens_3d.pth")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_ds)
        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        all_probs, all_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.extend(probs.tolist())
                all_targets.extend(y.cpu().numpy().tolist())

        val_loss /= len(val_ds)
        preds = [1 if p >= 0.5 else 0 for p in all_probs]
        acc = accuracy_score(all_targets, preds)
        sens = recall_score(all_targets, preds, zero_division=0)
        prec = precision_score(all_targets, preds, zero_division=0)
        try:
            auc = roc_auc_score(all_targets, all_probs)
        except ValueError:
            auc = 0.5

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_metrics = {
                "best_epoch": epoch,
                "val_loss": round(val_loss, 4),
                "accuracy": round(float(acc), 4),
                "sensitivity_recall": round(float(sens), 4),
                "precision": round(float(prec), 4),
                "auc_roc": round(float(auc), 4),
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
            }
            torch.save(model.state_dict(), best_model_path)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Acc: {acc:.2f} | Sens: {sens:.2f} | AUC: {auc:.3f}"
            )

    metrics_path = os.path.join(model_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"\nSaved best model weights -> {best_model_path}")
    print(f"Saved validation metrics -> {metrics_path}")
    print("Best Metrics:", best_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LungLens 3D CNN.")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_model(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
