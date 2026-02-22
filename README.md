Adult Income Prediction — Tabular Deep Learning
(PyTorch)

A production-style machine learning project on the UCI Adult dataset to predict whether income is
greater than 50K. This project includes threshold tuning, fairness auditing, feature importance, SHAP
explainability, and an auto-generated model card report.


What’s inside (why this project is strong)

1 Tabular neural network with categorical embeddings + MLP (PyTorch)

2 Correct preprocessing with train / validation / test split (no data leakage)

3 Threshold tuning using the Precision–Recall curve (best F1)

4 Fairness audit across sensitive groups (sex, race) with TPR/FPR gaps

5 Permutation feature importance (AUC drop when shuffled)

6 SHAP explainability (global and local explanations)

7 Model card report generated 
automatically

8 One-command reproducible pipeline


Project Structure

data/: adult.data, adult.test

models/: best.pt

reports/: model_card.md, shap_summary.
png, shap_local.png

src/: training, evaluation, fairness, explainability, pipeline scripts


Quickstart

1. Install dependencies: pip install 
-r requirements.txt

2. Place dataset files in the data folder

3. Run the full pipeline: python -m src.pipeline


Outputs
Best model checkpoint, full model card report, and SHAP explainability plots are generated
automatically.


What I Learned

1 Handling mixed tabular data (numeric + categorical)

2 Using embedding layers for categorical variables

3 Training and saving best models using validation performance

4 Threshold tuning using Precision–Recall curves

5 Measuring fairness using group-wise TPR and FPR

6 Explaining deep learning models with SHAP

7 Writing a production-style model card


Notes
The Adult dataset has known historical bias concerns. This project includes fairness analysis and
documentation to encourage responsible model evaluation.


License
MIT