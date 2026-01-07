import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from sklearn.model_selection import train_test_split

from src.preprocessing import normalize
from src.model import train_tfidf_logreg

DATA_PATH = "data/ads_policy_dataset.csv"

def stratified_split(df, label_col="label", test_size=0.15, val_size=0.15, seed=42):
    X = df["text"].tolist()
    y = df[label_col].tolist()

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    val_frac_of_trainval = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_frac_of_trainval, random_state=seed, stratify=y_trainval
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def save_confusion_matrix_png(cm: np.ndarray, labels: list, out_path: str) -> None:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7, 6))
    ax = plt.gca()
    im = ax.imshow(cm, interpolation="nearest")
    plt.colorbar(im)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix (Test)",
    )
    for tick in ax.get_xticklabels():
        tick.set_rotation(30)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing {DATA_PATH}. Run: python -m scripts.build_policy_dataset")

    df = pd.read_csv(DATA_PATH)
    df["text"] = df["text"].astype(str).apply(normalize)
    df["label"] = df["label"].astype(str)

    print(f"Rows: {len(df):,}")
    print("Label distribution:")
    print(df["label"].value_counts())

    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(df)

    bundle = train_tfidf_logreg(texts=X_train, y=y_train)
    labels = bundle.labels
    print("\nModel label order:", labels)

    for name, X, y in [("VAL", X_val, y_val), ("TEST", X_test, y_test)]:
        pred = bundle.predict(X)
        acc = accuracy_score(y, pred)
        f1_macro = f1_score(y, pred, average="macro")
        f1_weighted = f1_score(y, pred, average="weighted")

        print("\n" + "=" * 80)
        print(f"{name} METRICS")
        print("=" * 80)
        print(f"Accuracy:     {acc:.4f}")
        print(f"F1 macro:     {f1_macro:.4f}")
        print(f"F1 weighted:  {f1_weighted:.4f}")
        print("\nClassification report:")
        print(classification_report(y, pred, digits=4))

        if name == "TEST":
            cm = confusion_matrix(y, pred, labels=labels)
            out_png = "artifacts/policy_confusion_matrix_test.png"
            save_confusion_matrix_png(cm, labels, out_png)
            print(f"\nSaved confusion matrix to: {out_png}")

if __name__ == "__main__":
    main()
