import subprocess
import sys


def run(cmd: str):
    print(f"\n🚀 Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Failed at step: {cmd}")
        sys.exit(1)


def main():
    print("🔥 Starting FULL Adult Income DL Pipeline 🔥")

    run("python -m src.train")
    run("python -m src.evaluate")
    run("python -m src.fairness")
    run("python -m src.feature_importance")
    run("python -m src.shap_explain")
    run("python -m src.model_card")

    print("\n✅ Pipeline completed successfully!")
    print("📄 Check the `reports/` folder for outputs.")


if __name__ == "__main__":
    main()