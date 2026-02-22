from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.config import Config
from src.model import ModelConfig, TabularIncomeNet
from src.preprocess import load_and_preprocess


def rates_from_cm(cm: np.ndarray):
    # cm = [[TN, FP],[FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn + 1e-12)  # recall / sensitivity
    fpr = fp / (fp + tn + 1e-12)  # false positive rate
    return tn, fp, fn, tp, tpr, fpr


@torch.no_grad()
def main():
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_and_preprocess()

    # tensors
    Xn_te = torch.tensor(data.X_num_test, dtype=torch.float32).to(device)
    Xc_te = torch.tensor(data.X_cat_test, dtype=torch.long).to(device)
    y_te = data.y_test.astype(np.int64)

    # load model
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

    # probs + global auc
    logits = model(Xn_te, Xc_te)
    probs = torch.sigmoid(logits).cpu().numpy()
    auc = roc_auc_score(y_te, probs)
    print(f"Global ROC-AUC: {auc:.4f}")

    # Use the tuned threshold you found earlier
    threshold = 0.300
    y_pred = (probs >= threshold).astype(np.int64)
    print(f"Using threshold: {threshold:.3f}\n")

    def audit_group(group_name: str, group_values: np.ndarray):
        # Clean leading/trailing spaces for display
        group_values = np.array([str(x).strip() for x in group_values])

        print(f"===== Fairness audit by {group_name} =====")
        unique = sorted(list(set(group_values.tolist())))

        rows = []
        for g in unique:
            idx = np.where(group_values == g)[0]
            yt = y_te[idx]
            yp = y_pred[idx]

            cm = confusion_matrix(yt, yp, labels=[0, 1])
            tn, fp, fn, tp, tpr, fpr = rates_from_cm(cm)

            acc = (tp + tn) / (tp + tn + fp + fn + 1e-12)
            base_rate = yt.mean()  # fraction of >50K in this group

            rows.append((g, len(idx), base_rate, acc, tpr, fpr, tn, fp, fn, tp))

        print("group | n | base_rate(>50K) | acc | TPR(recall) | FPR | TN FP FN TP")
        for r in rows:
            g, n, br, acc, tpr, fpr, tn, fp, fn, tp = r
            print(
                f"{g:>20} | {n:5d} | {br:14.4f} | {acc:4.3f} | "
                f"{tpr:10.3f} | {fpr:5.3f} | {tn:4d} {fp:4d} {fn:4d} {tp:4d}"
            )

        tprs = [r[4] for r in rows]
        fprs = [r[5] for r in rows]
        print(f"\nTPR gap (max-min): {max(tprs) - min(tprs):.3f}")
        print(f"FPR gap (max-min): {max(fprs) - min(fprs):.3f}\n")

    audit_group("sex", data.test_sex)
    audit_group("race", data.test_race)


if __name__ == "__main__":
    main()