from pathlib import Path

import numpy as np
import torch
import shap
import matplotlib.pyplot as plt

from src.config import Config
from src.preprocess import load_and_preprocess
from src.model import ModelConfig, TabularIncomeNet


def main() -> None:
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_and_preprocess()

    # ---- Load model checkpoint ----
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

    # ---- Prepare data for SHAP (KernelExplainer is slow, use small samples) ----
    Xn = data.X_num_test.astype(np.float32)
    Xc = data.X_cat_test.astype(np.int64)

    # Combine numeric + categorical into one matrix for SHAP
    X_all = np.concatenate([Xn, Xc.astype(np.float32)], axis=1)
    feature_names = data.numeric_cols + data.categorical_cols

    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_all), size=200, replace=False)  # background
    ex_idx = rng.choice(len(X_all), size=50, replace=False)   # explain these points

    X_bg = X_all[bg_idx]
    X_ex = X_all[ex_idx]

    # Wrapper: returns probability of >50K (shape [N, 1])
    def predict_proba(x_np: np.ndarray) -> np.ndarray:
        x_np = x_np.astype(np.float32)

        x_num = torch.tensor(
            x_np[:, : len(data.numeric_cols)],
            dtype=torch.float32
        ).to(device)

        x_cat = torch.tensor(
            x_np[:, len(data.numeric_cols):].astype(np.int64),
            dtype=torch.long
        ).to(device)

        with torch.no_grad():
            logits = model(x_num, x_cat)
            probs = torch.sigmoid(logits).cpu().numpy()

        return probs.reshape(-1, 1)

    # ---- SHAP KernelExplainer ----
    explainer = shap.KernelExplainer(predict_proba, X_bg)

    shap_values = explainer.shap_values(X_ex, nsamples=200)

    # shap_values format differs by version:
    # - sometimes list with one array
    # - sometimes array
    if isinstance(shap_values, list):
        sv = shap_values[0]
    else:
        sv = shap_values

    # Ensure sv is shape [N, num_features] (some versions might give [N, num_features, 1])
    sv = np.array(sv)
    if sv.ndim == 3 and sv.shape[-1] == 1:
        sv = sv[:, :, 0]

    # Output folder
    out_dir = Path(cfg.PROJECT_ROOT) / "reports"
    out_dir.mkdir(exist_ok=True)

    # ---- Global summary plot ----
    shap.summary_plot(sv, X_ex, feature_names=feature_names, show=False)
    summary_path = out_dir / "shap_summary.png"
    plt.tight_layout()
    plt.savefig(summary_path, dpi=200)
    plt.close()
    print(f"✅ Saved global SHAP summary to: {summary_path}")

    # ---- Local explanation (waterfall) for ONE sample ----
    i = 0  # choose 0..49

    base = explainer.expected_value
    # expected_value may be array-like; convert to scalar
    if isinstance(base, (list, np.ndarray)):
        base_val = float(np.array(base).reshape(-1)[0])
    else:
        base_val = float(base)

    # Make sure values are 1D length = num_features
    values_1d = np.array(sv[i]).reshape(-1)
    data_1d = np.array(X_ex[i]).reshape(-1)

    exp = shap.Explanation(
        values=values_1d,
        base_values=base_val,
        data=data_1d,
        feature_names=feature_names,
    )

    shap.plots.waterfall(exp, max_display=12, show=False)

    local_path = out_dir / "shap_local.png"
    plt.tight_layout()
    plt.savefig(local_path, dpi=200)
    plt.close()
    print(f"✅ Saved local SHAP explanation to: {local_path}")


if __name__ == "__main__":
    main()