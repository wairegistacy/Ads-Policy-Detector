import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.model import TextClassifierBundle, load_bundle
from src.preprocessing import normalize


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def load_params(path: str) -> Dict[str, float]:
    params: Dict[str, float] = {}
    if not os.path.exists(path):
        return params

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            params[k.strip()] = float(v.strip())
    return params


@dataclass
class PolicyDecision:
    decision: str                 # Approved / Disapproved / Needs Review
    probs: Dict[str, float]       # per-class probabilities
    confidence: float             # max prob
    used_temperature: float
    tau_approve: float
    tau_disapprove: float
    rationale: List[str]


def predict_proba(bundle: TextClassifierBundle, text: str, T: float = 1.0) -> Tuple[np.ndarray, List[str]]:
    """
    Returns (proba, labels) for a single text.
    Uses decision_function + softmax so temperature scaling is well-defined.
    """
    x = bundle.vectorizer.transform([text])
    logits = bundle.clf.decision_function(x)  # shape (1, K)
    proba = softmax(logits / float(T))[0]     # shape (K,)
    return proba, bundle.labels


def decide(
    bundle: TextClassifierBundle,
    raw_text: str,
    params_path: str = "artifacts/policy_calibration.txt",
    override_T: Optional[float] = None,
    override_tau_approve: Optional[float] = None,
    override_tau_disapprove: Optional[float] = None,
) -> PolicyDecision:
    params = load_params(params_path)

    # Logistic Regression is often already well-calibrated; if temperature scaling doesn't help,
# default to no scaling (T=1.0)
    T = float(override_T) if override_T is not None else 1.0

    tau_approve = float(override_tau_approve) if override_tau_approve is not None else float(params.get("tau_approve", 0.9))
    tau_disapprove = float(override_tau_disapprove) if override_tau_disapprove is not None else float(params.get("tau_disapprove", 0.9))

    text = normalize(raw_text)

    proba, labels = predict_proba(bundle, text, T=T)
    probs = {labels[i]: float(proba[i]) for i in range(len(labels))}

    p_approve = probs.get("Approved", 0.0)
    p_disapprove = probs.get("Disapproved", 0.0)

    # Decision logic
    if p_approve >= tau_approve:
        decision = "Approved"
        rationale = [
            f"P(Approved)={p_approve:.3f} ≥ τ_approve={tau_approve:.3f}",
            "Auto-approve triggered at high precision threshold."
        ]
    elif p_disapprove >= tau_disapprove:
        decision = "Disapproved"
        rationale = [
            f"P(Disapproved)={p_disapprove:.3f} ≥ τ_disapprove={tau_disapprove:.3f}",
            "Auto-disapprove triggered at high precision threshold."
        ]
    else:
        decision = "Needs Review"
        rationale = [
            f"P(Approved)={p_approve:.3f} < τ_approve={tau_approve:.3f}",
            f"P(Disapproved)={p_disapprove:.3f} < τ_disapprove={tau_disapprove:.3f}",
            "Ambiguous case routed to human review."
        ]

    confidence = float(np.max(proba))
    return PolicyDecision(
        decision=decision,
        probs=probs,
        confidence=confidence,
        used_temperature=T,
        tau_approve=tau_approve,
        tau_disapprove=tau_disapprove,
        rationale=rationale,
    )
