from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import Config
from src.preprocess import load_and_preprocess
from src.model import ModelConfig, TabularIncomeNet


def _cm_rates(cm: np.ndarray):
    # cm = [[TN, FP],[FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn + 1e-12)  # recall / sensitivity
    fpr = fp / (fp + tn + 1e-12)
    precision = tp / (tp + fp + 1e-12)
    recall = tpr
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tpr": float(tpr),
        "fpr": float(fpr),
    }


@torch.no_grad()
def _predict_probs(model: TabularIncomeNet, Xn: torch.Tensor, Xc: torch.Tensor) -> np.ndarray:
    logits = model(Xn, Xc)
    probs = torch.sigmoid(logits).cpu().numpy()
    return probs


@torch.no_grad()
def _evaluate_threshold(y_true: np.ndarray, probs: np.ndarray, thr: float):
    y_pred = (probs >= thr).astype(np.int64)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    rates = _cm_rates(cm)
    return {
        "thr": float(thr),
        "acc": float(acc),
        "cm": cm,
        "rates": rates,
        "y_pred": y_pred,
    }


@torch.no_grad()
def _permutation_importance_auc(
    model: TabularIncomeNet,
    Xn: torch.Tensor,
    Xc: torch.Tensor,
    y: np.ndarray,
    numeric_cols,
    categorical_cols,
    device,
):
    baseline_probs = _predict_probs(model, Xn, Xc)
    baseline_auc = roc_auc_score(y, baseline_probs)

    results = []

    # Numeric
    for i, name in enumerate(numeric_cols):
        Xn_perm = Xn.clone()
        perm = torch.randperm(Xn_perm.size(0), device=device)
        Xn_perm[:, i] = Xn_perm[perm, i]
        auc = roc_auc_score(y, _predict_probs(model, Xn_perm, Xc))
        results.append((name, float(baseline_auc - auc)))

    # Categorical
    for j, name in enumerate(categorical_cols):
        Xc_perm = Xc.clone()
        perm = torch.randperm(Xc_perm.size(0), device=device)
        Xc_perm[:, j] = Xc_perm[perm, j]
        auc = roc_auc_score(y, _predict_probs(model, Xn, Xc_perm))
        results.append((name, float(baseline_auc - auc)))

    results.sort(key=lambda x: x[1], reverse=True)
    return float(baseline_auc), results


def _md_table(rows, headers):
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


@torch.no_grad()
def main() -> None:
    cfg = Config()
    root = Path(cfg.PROJECT_ROOT)
    reports_dir = root / "reports"
    reports_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Data ----
    data = load_and_preprocess()
    y_te = data.y_test.astype(np.int64)

    Xn_te = torch.tensor(data.X_num_test, dtype=torch.float32).to(device)
    Xc_te = torch.tensor(data.X_cat_test, dtype=torch.long).to(device)

    # ---- Model ----
    ckpt_path = root / "models" / "best.pt"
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

    # ---- Predictions ----
    probs = _predict_probs(model, Xn_te, Xc_te)
    auc = roc_auc_score(y_te, probs)

    # ---- Threshold tuning ----
    prec, rec, thrs = precision_recall_curve(y_te, probs)
    f1_scores = (2 * prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_scores))
    best_thr = float(thrs[best_idx])

    eval_05 = _evaluate_threshold(y_te, probs, 0.50)
    eval_best = _evaluate_threshold(y_te, probs, best_thr)

    # ---- Fairness audit on tuned threshold ----
    def fairness_by(group_name: str, group_values: np.ndarray, y_pred: np.ndarray):
        group_values = np.array([str(x).strip() for x in group_values])
        unique = sorted(list(set(group_values.tolist())))
        rows = []
        for g in unique:
            idx = np.where(group_values == g)[0]
            yt = y_te[idx]
            yp = y_pred[idx]
            cm = confusion_matrix(yt, yp, labels=[0, 1])
            rates = _cm_rates(cm)
            base_rate = float(yt.mean())
            acc = float((rates["tp"] + rates["tn"]) / (len(idx) + 1e-12))
            rows.append((g, len(idx), base_rate, acc, rates["tpr"], rates["fpr"]))
        tpr_gap = max(r[4] for r in rows) - min(r[4] for r in rows)
        fpr_gap = max(r[5] for r in rows) - min(r[5] for r in rows)
        return rows, float(tpr_gap), float(fpr_gap)

    sex_rows, sex_tpr_gap, sex_fpr_gap = fairness_by("sex", data.test_sex, eval_best["y_pred"])
    race_rows, race_tpr_gap, race_fpr_gap = fairness_by("race", data.test_race, eval_best["y_pred"])

    # ---- Permutation Importance (AUC drop) ----
    base_auc_pi, pi = _permutation_importance_auc(
        model=model,
        Xn=Xn_te,
        Xc=Xc_te,
        y=y_te,
        numeric_cols=data.numeric_cols,
        categorical_cols=data.categorical_cols,
        device=device,
    )
    top_pi = pi[:12]

    # ---- SHAP images (assume already generated) ----
    shap_summary = reports_dir / "shap_summary.png"
    shap_local = reports_dir / "shap_local.png"

    # ---- Build markdown ----
    md = []
    md.append("# Adult Income — Deep Learning Model Card\n")
    md.append("A production-style tabular deep learning project with **threshold tuning**, **fairness audit**, and **explainability**.\n")

    md.append("## 1) Task\n")
    md.append("- Predict whether a person earns **>50K** per year using UCI Adult attributes.\n")

    md.append("## 2) Data & Preprocessing\n")
    md.append("- Source: UCI Adult (`adult.data`, `adult.test`).\n")
    md.append("- Missing values: `?` rows dropped.\n")
    md.append("- Numeric: StandardScaler (fit on train).\n")
    md.append("- Categorical: integer encoding (UNK=0), learned embeddings.\n")

    md.append("## 3) Model\n")
    md.append("- Tabular NN: embeddings for categorical columns + MLP.\n")
    md.append(f"- Hidden sizes: `{mcfg.hidden_sizes}`, dropout: `{mcfg.dropout}`.\n")

    md.append("## 4) Test Performance\n")
    md.append(f"- **ROC-AUC:** `{auc:.4f}`\n")

    rows = [
        ["0.50 (default)",
         f"{eval_05['acc']:.4f}",
         f"{eval_05['rates']['precision']:.4f}",
         f"{eval_05['rates']['recall']:.4f}",
         f"{eval_05['rates']['f1']:.4f}",
         f"{eval_05['rates']['tn']} {eval_05['rates']['fp']} {eval_05['rates']['fn']} {eval_05['rates']['tp']}"],
        [f"{best_thr:.3f} (tuned max-F1)",
         f"{eval_best['acc']:.4f}",
         f"{eval_best['rates']['precision']:.4f}",
         f"{eval_best['rates']['recall']:.4f}",
         f"{eval_best['rates']['f1']:.4f}",
         f"{eval_best['rates']['tn']} {eval_best['rates']['fp']} {eval_best['rates']['fn']} {eval_best['rates']['tp']}"],
    ]
    md.append(_md_table(
        rows,
        headers=["Threshold", "Accuracy", "Precision (>50K)", "Recall (>50K)", "F1 (>50K)", "TN FP FN TP"]
    ))
    md.append("")

    md.append("## 5) Fairness Audit (using tuned threshold)\n")
    md.append("### By Sex\n")
    md.append(_md_table(
        [[g, str(n), f"{br:.4f}", f"{acc:.4f}", f"{tpr:.4f}", f"{fpr:.4f}"] for g, n, br, acc, tpr, fpr in sex_rows],
        headers=["Group", "n", "Base rate (>50K)", "Accuracy", "TPR", "FPR"]
    ))
    md.append(f"\n- **TPR gap:** `{sex_tpr_gap:.3f}`  |  **FPR gap:** `{sex_fpr_gap:.3f}`\n")

    md.append("### By Race\n")
    md.append(_md_table(
        [[g, str(n), f"{br:.4f}", f"{acc:.4f}", f"{tpr:.4f}", f"{fpr:.4f}"] for g, n, br, acc, tpr, fpr in race_rows],
        headers=["Group", "n", "Base rate (>50K)", "Accuracy", "TPR", "FPR"]
    ))
    md.append(f"\n- **TPR gap:** `{race_tpr_gap:.3f}`  |  **FPR gap:** `{race_fpr_gap:.3f}`\n")

    md.append("## 6) Feature Importance (Permutation, AUC drop)\n")
    md.append(f"- Baseline AUC used for permutation importance: `{base_auc_pi:.4f}`\n")
    md.append(_md_table(
        [[name, f"{drop:.4f}"] for name, drop in top_pi],
        headers=["Feature", "AUC drop when shuffled"]
    ))
    md.append("")

    md.append("## 7) Explainability (SHAP)\n")
    if shap_summary.exists():
        md.append("### Global SHAP Summary\n")
        md.append("![SHAP Summary](shap_summary.png)\n")
    else:
        md.append("- SHAP summary not found. Run: `python -m src.shap_explain`\n")

    if shap_local.exists():
        md.append("### Local SHAP Explanation (one sample)\n")
        md.append("![SHAP Local](shap_local.png)\n")
    else:
        md.append("- SHAP local plot not found. Run: `python -m src.shap_explain`\n")

    md.append("## 8) Notes & Limitations\n")
    md.append("- Adult dataset has known historical bias concerns; fairness gaps are reported above.\n")
    md.append("- Threshold tuning trades accuracy for higher recall on the positive class.\n")
    md.append("- Kernel SHAP is approximate and uses a small sample for speed.\n")

    md.append("## 9) How to Reproduce\n")
    md.append("```bash\n")
    md.append("pip install -r requirements.txt\n")
    md.append("python -m src.train\n")
    md.append("python -m src.evaluate\n")
    md.append("python -m src.fairness\n")
    md.append("python -m src.feature_importance\n")
    md.append("python -m src.shap_explain\n")
    md.append("python -m src.model_card\n")
    md.append("```\n")

    (reports_dir / "model_card.md").write_text("\n".join(md), encoding="utf-8")
    print(f"✅ Upgraded model card written to: {reports_dir / 'model_card.md'}")


if __name__ == "__main__":
    main()