import os
import streamlit as st

from src.model import load_bundle
from src.policy_decider import decide

MODEL_PATH = "artifacts/policy_baseline.joblib"
PARAMS_PATH = "artifacts/policy_calibration.txt"

st.set_page_config(page_title="Ads Policy Moderation Console", layout="wide")
st.title("Ads Policy Moderation Console")
st.caption("Auto-Approve / Auto-Disapprove / Needs Review using calibrated thresholds")

with st.sidebar:
    st.header("Model & Thresholds")

    if not os.path.exists(MODEL_PATH):
        st.error("Missing model artifact. Run: python -m scripts.train_policy_baseline")
        st.stop()

    bundle = load_bundle(MODEL_PATH)
    st.write("**Model labels:**")
    st.write(bundle.labels)

    use_params = st.checkbox("Load thresholds from artifacts/policy_calibration.txt", value=True)

    # Default to your tuned values if params exist
    tau_approve = None
    tau_disapprove = None
    T = None

    if use_params and os.path.exists(PARAMS_PATH):
        st.success("Loaded policy_calibration.txt ✅")
        # We still allow overrides via sliders below
    else:
        st.warning("Using manual thresholds (no params loaded).")

    st.subheader("Overrides (optional)")
    override_T = st.checkbox("Override temperature (T)", value=False)
    if override_T:
        T = st.slider("Temperature T", min_value=0.5, max_value=5.0, value=1.0, step=0.05)

    override_tau = st.checkbox("Override thresholds", value=False)
    if override_tau:
        tau_approve = st.slider("τ_approve (Auto-Approve)", 0.0, 1.0, 0.568, 0.001)
        tau_disapprove = st.slider("τ_disapprove (Auto-Disapprove)", 0.0, 1.0, 0.893, 0.001)

text = st.text_area(
    "Enter ad text (headline/description/landing snippet):",
    height=180,
    placeholder="Example: WIN a FREE prize now! Click to claim your reward...",
)

run = st.button("Evaluate", type="primary", disabled=not text.strip())

if run:
    decision = decide(
        bundle=bundle,
        raw_text=text,
        params_path=PARAMS_PATH if use_params else "___missing___",
        override_T=T if override_T else None,
        override_tau_approve=tau_approve if override_tau else None,
        override_tau_disapprove=tau_disapprove if override_tau else None,
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Decision")
        if decision.decision == "Approved":
            st.success("✅ APPROVED (auto-approve)")
        elif decision.decision == "Disapproved":
            st.error("⛔ DISAPPROVED (auto-disapprove)")
        else:
            st.warning("👤 NEEDS REVIEW (human)")

        st.write("**Rationale:**")
        for r in decision.rationale:
            st.write(f"- {r}")

    with col2:
        st.subheader("Probabilities")
        st.metric("Top-1 confidence", f"{decision.confidence:.3f}")
        st.write(f"Temperature used: **{decision.used_temperature:.3f}**")
        st.write(f"τ_approve: **{decision.tau_approve:.3f}**")
        st.write(f"τ_disapprove: **{decision.tau_disapprove:.3f}**")

        # Display class probs
        for k, v in sorted(decision.probs.items(), key=lambda kv: -kv[1]):
            st.write(f"- **{k}**: {v:.3f}")
