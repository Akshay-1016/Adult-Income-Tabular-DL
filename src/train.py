from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import Config
from src.preprocess import load_and_preprocess
from src.model import ModelConfig, TabularIncomeNet


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).long()
    return (preds == y).float().mean().item()


def main() -> None:
    cfg = Config()
    set_seed(cfg.RANDOM_SEED)

    # 1) Load preprocessed arrays
    data = load_and_preprocess()

    # 2) Convert to torch tensors
    Xn_tr = torch.tensor(data.X_num_train, dtype=torch.float32)
    Xc_tr = torch.tensor(data.X_cat_train, dtype=torch.long)
    y_tr = torch.tensor(data.y_train, dtype=torch.float32)

    Xn_va = torch.tensor(data.X_num_val, dtype=torch.float32)
    Xc_va = torch.tensor(data.X_cat_val, dtype=torch.long)
    y_va = torch.tensor(data.y_val, dtype=torch.float32)

    # 3) Dataloaders
    train_ds = TensorDataset(Xn_tr, Xc_tr, y_tr)
    val_ds = TensorDataset(Xn_va, Xc_va, y_va)

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False)

    # 4) Model
    mcfg = ModelConfig(
        cat_cardinalities=data.cat_cardinalities,
        num_numeric=Xn_tr.shape[1],
        hidden_sizes=[128, 64],
        dropout=0.2,
    )
    model = TabularIncomeNet(mcfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 5) Loss + optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

    # 6) Training loop
    best_val_acc = -1.0
    models_dir = Path(cfg.PROJECT_ROOT) / "models"
    models_dir.mkdir(exist_ok=True)
    best_path = models_dir / "best.pt"

    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        train_losses = []
        train_accs = []

        for x_num, x_cat, y in train_loader:
            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x_num, x_cat)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_accs.append(accuracy_from_logits(logits.detach(), y.long()))

        # Validation
        model.eval()
        val_losses = []
        val_accs = []

        with torch.no_grad():
            for x_num, x_cat, y in val_loader:
                x_num = x_num.to(device)
                x_cat = x_cat.to(device)
                y = y.to(device)

                logits = model(x_num, x_cat)
                loss = criterion(logits, y)

                val_losses.append(loss.item())
                val_accs.append(accuracy_from_logits(logits, y.long()))

        avg_tr_loss = float(np.mean(train_losses))
        avg_tr_acc = float(np.mean(train_accs))
        avg_va_loss = float(np.mean(val_losses))
        avg_va_acc = float(np.mean(val_accs))

        print(
            f"Epoch {epoch:02d}/{cfg.EPOCHS} | "
            f"train loss {avg_tr_loss:.4f} acc {avg_tr_acc:.4f} | "
            f"val loss {avg_va_loss:.4f} acc {avg_va_acc:.4f}"
        )

        # Save best model
        if avg_va_acc > best_val_acc:
            best_val_acc = avg_va_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": mcfg.__dict__,
                    "cat_cardinalities": data.cat_cardinalities,
                    "num_numeric": int(Xn_tr.shape[1]),
                },
                best_path,
            )
            print(f"✅ Saved best model to {best_path} (val acc={best_val_acc:.4f})")

    print(f"Training complete. Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()