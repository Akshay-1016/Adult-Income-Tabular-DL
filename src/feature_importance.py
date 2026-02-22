from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.config import Config
from src.preprocess import load_and_preprocess


@torch.no_grad()
def evaluate_auc(model, Xn, Xc, y):
    logits = model(Xn, Xc)
    probs = torch.sigmoid(logits).cpu().numpy()
    return roc_auc_score(y, probs)


@torch.no_grad()
def main():
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load preprocessed data
    data = load_and_preprocess()

    # Import here to avoid circular imports / keep file simple
    from src.model import ModelConfig, TabularIncomeNet

    Xn = torch.tensor(data.X_num_test, dtype=torch.float32).to(device)
    Xc = torch.tensor(data.X_cat_test, dtype=torch.long).to(device)
    y = data.y_test.astype(np.int64)

    # Load trained model
    ckpt_path = Path(cfg.PROJECT_ROOT) / "models" / "best.pt"
    ckpt = torch.load(ckpt_path, map_location=device)

    mcfg_dict = ckpt["model_config"]
    mcfg = ModelConfig(
        cat_cardinalities=ckpt["cat_cardinalities"],
        num_numeric=ckpt["num_numeric"],
        emb_dim_max=mcfg_dict.get("emb_dim_max", 32),
        hidden_sizes=mcfg_dict.get("hidden_sizes", [128, 64]),
        dropout=mcfg_dict.get("dropout", 0.2),
    )

    model = TabularIncomeNet(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Baseline AUC
    baseline_auc = evaluate_auc(model, Xn, Xc, y)
    print(f"Baseline ROC-AUC: {baseline_auc:.4f}\n")

    results = []

    # Numeric features: use names from preprocess output (not scaler.feature_names_in_)
    for i, col in enumerate(data.numeric_cols):
        Xn_perm = Xn.clone()
        perm = torch.randperm(Xn_perm.size(0))
        Xn_perm[:, i] = Xn_perm[perm, i]

        auc = evaluate_auc(model, Xn_perm, Xc, y)
        drop = baseline_auc - auc
        results.append((col, drop))

    # Categorical features
    for j, col in enumerate(data.categorical_cols):
        Xc_perm = Xc.clone()
        perm = torch.randperm(Xc_perm.size(0))
        Xc_perm[:, j] = Xc_perm[perm, j]

        auc = evaluate_auc(model, Xn, Xc_perm, y)
        drop = baseline_auc - auc
        results.append((col, drop))

    # Sort by importance
    results.sort(key=lambda x: x[1], reverse=True)

    print("Permutation Feature Importance (by AUC drop):")
    for name, drop in results:
        print(f"{name:20s}  AUC drop: {drop:.4f}")


if __name__ == "__main__":
    main()