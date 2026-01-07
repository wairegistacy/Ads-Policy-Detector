import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

from src.preprocessing import normalize
from src.model import train_tfidf_logreg


DATA_PATH = "data/ads_policy_dataset.csv"
OUT_DIR = "artifacts"
OUT_PARAMS = os.path.join(OUT_DIR, "policy_calibration.txt")
OUT_RELIABILITY = os.path.join(OUT_DIR, "policy_reliability_val.png")


# -----------------------------
# Split
# -----------------------------
def stratified_split(
    texts: List[str],
    labels: List[str],
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
):
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    val_frac_of_trainval = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_frac_of_trainval,
        random_state=seed,
        stratify=y_trainval,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# -----------------------------
# Calibration (Temperature Scaling)
# -----------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, class_to_idx: Dict[str, int]) -> np.ndarray:
    oh = np.zeros((len(y), len(class_to_idx)), dtype=np.float64)
    for i, label in enumerate(y):
        oh[i, class_to_idx[label]] = 1.0
    return oh


@dataclass
class TemperatureScaler:
    T: float

    def proba_from_logits(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits / self.T)


def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: List[str],
    labels: List[str],
    T_grid: np.ndarray = None,
) -> TemperatureScaler:
    """
    Grid-search temperature scaling minimizing NLL on validation.
    No extra deps, stable on Windows.
    """
    if T_grid is None:
        T_grid = np.linspace(0.5, 5.0, 91)  # 0.5..5.0 step 0.05

    class_to_idx = {c: i for i, c in enumerate(labels)}
    y = np.array(y_true)
    y_oh = one_hot(y, class_to_idx)

    best_T = 1.0
    best_nll = float("inf")
    eps = 1e-12

    for T in T_grid:
        p = softmax(logits / T)
        nll = -np.mean(np.sum(y_oh * np.log(np.clip(p, eps, 1.0)), axis=1))
        if nll < best_nll:
            best_nll = nll
            best_T = float(T)

    return TemperatureScaler(T=best_T)


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        avg_conf = conf[mask].mean()
        ece += mask.mean() * abs(acc - avg_conf)
    return float(ece)


def save_reliability_plot(conf: np.ndarray, correct: np.ndarray, out_path: str, n_bins: int = 10) -> None:
    import matplotlib.pyplot as plt

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_conf, bin_acc = [], []

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        bin_conf.append(conf[mask].mean())
        bin_acc.append(correct[mask].mean())

    fig = plt.figure(figsize=(7, 6))
    ax = plt.gca()
    ax.plot([0, 1], [0, 1])
    ax.plot(bin_conf, bin_acc, marker="o")
    ax.set_xlabel("Average predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability Diagram (Top-1) — Validation")
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


# -----------------------------
# Threshold tuning (dual threshold)
# -----------------------------
def tune_threshold_for_class(
    y_true: List[str],
    proba: np.ndarray,
    labels: List[str],
    target_class: str,
    target_precision: float,
) -> Dict[str, float]:
    """
    Select threshold tau that maximizes coverage while meeting precision >= target_precision
    for selecting target_class when p(target_class) >= tau.
    """
    idx = labels.index(target_class)
    p = proba[:, idx]
    y_true = np.array(y_true)

    thresholds = np.linspace(0.0, 1.0, 401)  # step 0.0025
    best = {"threshold": 1.0, "precision": 0.0, "coverage": 0.0}

    for tau in thresholds:
        selected = p >= tau
        if selected.sum() == 0:
            continue
        precision = float((y_true[selected] == target_class).mean())
        coverage = float(selected.mean())
        if precision >= target_precision and coverage > best["coverage"]:
            best = {"threshold": float(tau), "precision": precision, "coverage": coverage}

    # If none meet target precision, choose best precision (tie-break by coverage)
    if best["coverage"] == 0.0:
        for tau in thresholds:
            selected = p >= tau
            if selected.sum() == 0:
                continue
            precision = float((y_true[selected] == target_class).mean())
            coverage = float(selected.mean())
            if (precision > best["precision"]) or (np.isclose(precision, best["precision"]) and coverage > best["coverage"]):
                best = {"threshold": float(tau), "precision": precision, "coverage": coverage}

    return best


def apply_dual_threshold_policy(
    proba: np.ndarray,
    labels: List[str],
    tau_approve: float,
    tau_disapprove: float,
    approve_label: str = "Approved",
    disapprove_label: str = "Disapproved",
    review_label: str = "Needs Review",
) -> List[str]:
    """
    Decisioning:
      if P(Approved) >= tau_approve -> Approved
      elif P(Disapproved) >= tau_disapprove -> Disapproved
      else -> Needs Review
    """
    idx_a = labels.index(approve_label)
    idx_d = labels.index(disapprove_label)

    out = []
    for i in range(proba.shape[0]):
        if proba[i, idx_a] >= tau_approve:
            out.append(approve_label)
        elif proba[i, idx_d] >= tau_disapprove:
            out.append(disapprove_label)
        else:
            out.append(review_label)
    return out


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing {DATA_PATH}. Run: python -m scripts.build_policy_dataset")

    df = pd.read_csv(DATA_PATH)
    df["text"] = df["text"].astype(str).apply(normalize)
    df["label"] = df["label"].astype(str)

    print(f"Rows: {len(df):,}")
    print(df["label"].value_counts())

    texts = df["text"].tolist()
    y = df["label"].tolist()

    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(texts, y)

    # Train baseline
    bundle = train_tfidf_logreg(X_train, y_train)
    labels = bundle.labels
    print("\nModel label order:", labels)

    # --- Validation logits and proba ---
    Xv = bundle.vectorizer.transform(X_val)
    logits_val = bundle.clf.decision_function(Xv)  # (n, k)

    # Raw probs + raw top-1 correctness
    proba_val_raw = bundle.clf.predict_proba(Xv)
    pred_val_raw = bundle.clf.predict(Xv).tolist()
    conf_raw = np.max(proba_val_raw, axis=1)
    correct_raw = (np.array(pred_val_raw) == np.array(y_val))
    ece_raw = expected_calibration_error(conf_raw, correct_raw, n_bins=15)

    # Fit temperature scaler on VAL and compute calibrated probs
    scaler = fit_temperature_scaling(logits_val, y_val, labels)
    proba_val_cal = scaler.proba_from_logits(logits_val)

    # Calibrated top-1 correctness + calibrated confidence
    pred_val_cal = [labels[i] for i in np.argmax(proba_val_cal, axis=1)]
    correct_cal = (np.array(pred_val_cal) == np.array(y_val))
    conf_cal = np.max(proba_val_cal, axis=1)
    ece_cal = expected_calibration_error(conf_cal, correct_cal, n_bins=15)
    print(f"\nBest temperature T: {scaler.T:.3f}")
    print(f"VAL ECE before: {ece_raw:.4f}")
    print(f"VAL ECE after : {ece_cal:.4f}")

    # --- Threshold tuning on VAL ---
    approve_target_precision = 0.99
    disapprove_target_precision = 0.95

    best_a = tune_threshold_for_class(y_val, proba_val_cal, labels, "Approved", approve_target_precision)
    best_d = tune_threshold_for_class(y_val, proba_val_cal, labels, "Disapproved", disapprove_target_precision)

    print("\nThreshold tuning on VAL (calibrated probabilities):")
    print(f"Approved target precision:    {approve_target_precision:.2f}")
    print(f"  tau_approve: {best_a['threshold']:.3f} | precision={best_a['precision']:.4f} | coverage={best_a['coverage']*100:.2f}%")
    print(f"Disapproved target precision: {disapprove_target_precision:.2f}")
    print(f"  tau_disapprove: {best_d['threshold']:.3f} | precision={best_d['precision']:.4f} | coverage={best_d['coverage']*100:.2f}%")

    # --- Evaluate the dual-threshold policy decision on VAL ---
    policy_pred_val = apply_dual_threshold_policy(
        proba_val_cal, labels, tau_approve=best_a["threshold"], tau_disapprove=best_d["threshold"]
    )
    print("\nVAL decisioning metrics (dual-threshold policy):")
    print(f"Accuracy:    {accuracy_score(y_val, policy_pred_val):.4f}")
    print(f"Macro F1:    {f1_score(y_val, policy_pred_val, average='macro'):.4f}")
    print(f"Weighted F1: {f1_score(y_val, policy_pred_val, average='weighted'):.4f}")
    print(classification_report(y_val, policy_pred_val, digits=4))

    # --- Test evaluation using same T and thresholds ---
    Xt = bundle.vectorizer.transform(X_test)
    logits_test = bundle.clf.decision_function(Xt)
    proba_test_cal = scaler.proba_from_logits(logits_test)

    policy_pred_test = apply_dual_threshold_policy(
        proba_test_cal, labels, tau_approve=best_a["threshold"], tau_disapprove=best_d["threshold"]
    )

    print("\nTEST decisioning metrics (dual-threshold policy):")
    print(f"Accuracy:    {accuracy_score(y_test, policy_pred_test):.4f}")
    print(f"Macro F1:    {f1_score(y_test, policy_pred_test, average='macro'):.4f}")
    print(f"Weighted F1: {f1_score(y_test, policy_pred_test, average='weighted'):.4f}")
    print(classification_report(y_test, policy_pred_test, digits=4))

    # Reliability plot (VAL)
    os.makedirs(OUT_DIR, exist_ok=True)
    save_reliability_plot(conf_cal, correct_raw.astype(float), OUT_RELIABILITY)
    print(f"\nSaved reliability plot to: {OUT_RELIABILITY}")

    # Save calibration params for later use in app
    with open(OUT_PARAMS, "w", encoding="utf-8") as f:
        f.write(f"T={scaler.T}\n")
        f.write(f"tau_approve={best_a['threshold']}\n")
        f.write(f"tau_disapprove={best_d['threshold']}\n")
        f.write(f"approve_target_precision={approve_target_precision}\n")
        f.write(f"disapprove_target_precision={disapprove_target_precision}\n")
    print(f"Saved calibration params to: {OUT_PARAMS}")


if __name__ == "__main__":
    main()
