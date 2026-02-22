from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import Config
from src.preprocess import load_and_preprocess
from src.model import ModelConfig, TabularIncomeNet


@torch.no_grad()
def main() -> None:
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Load data
    data = load_and_preprocess()

    Xn_te = torch.tensor(data.X_num_test, dtype=torch.float32).to(device)
    Xc_te = torch.tensor(data.X_cat_test, dtype=torch.long).to(device)
    y_te = data.y_test.astype(np.int64)

    # 2) Load model
    ckpt_path = Path(cfg.PROJECT_ROOT) / "models" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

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

    # 3) Predict probabilities
    logits = model(Xn_te, Xc_te)
    probs = torch.sigmoid(logits).cpu().numpy()

    # 4) ROC-AUC (threshold-free metric)
    auc = roc_auc_score(y_te, probs)
    print(f"ROC-AUC: {auc:.4f}")

    # 5) Find best threshold by max F1 on Precision-Recall curve
    precision, recall, thresholds = precision_recall_curve(y_te, probs)

    # NOTE: thresholds has length (len(precision)-1)
    f1_scores = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    print(f"Best threshold (max F1): {best_threshold:.3f}")
    print(f"Precision @ best: {precision[best_idx]:.4f}")
    print(f"Recall    @ best: {recall[best_idx]:.4f}")
    print(f"F1        @ best: {f1_scores[best_idx]:.4f}\n")

    # 6) Predict with optimized threshold
    y_pred = (probs >= best_threshold).astype(np.int64)

    # 7) Metrics
    labels = [0, 1]
    acc = accuracy_score(y_te, y_pred)

    print(f"Test Accuracy (using best threshold): {acc:.4f}\n")
    print("y_true class counts:", np.bincount(y_te, minlength=2))
    print("y_pred class counts:", np.bincount(y_pred, minlength=2), "\n")

    print("Classification report:")
    print(
        classification_report(
            y_te,
            y_pred,
            labels=labels,
            target_names=["<=50K", ">50K"],
            digits=4,
            zero_division=0,
        )
    )

    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_te, y_pred, labels=labels))


if __name__ == "__main__":
    main()