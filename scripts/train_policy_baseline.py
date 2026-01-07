import os
import pandas as pd

from src.preprocessing import normalize
from src.model import train_tfidf_logreg, save_bundle

DATA_PATH = "data/ads_policy_dataset.csv"
OUT_DIR = "artifacts"
MODEL_PATH = os.path.join(OUT_DIR, "policy_baseline.joblib")

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing {DATA_PATH}. Run: python -m scripts.build_policy_dataset")

    df = pd.read_csv(DATA_PATH)
    df["text"] = df["text"].astype(str).apply(normalize)
    df["label"] = df["label"].astype(str)

    bundle = train_tfidf_logreg(
        texts=df["text"].tolist(),
        y=df["label"].tolist(),
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    save_bundle(bundle, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")
    print("Labels:", bundle.labels)

if __name__ == "__main__":
    main()
