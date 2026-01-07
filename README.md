# Ads Policy Detector & Moderation System

An end-to-end machine learning system for **automated ads policy moderation**, inspired by real-world Trust & Safety and Ads Policy workflows.

The system classifies ad text into:
- **Approved** (safe to auto-approve)
- **Disapproved** (policy-violating)
- **Needs Review** (ambiguous cases routed to humans)

It combines **NLP, machine learning, confidence calibration, and threshold-based decisioning** to safely automate decisions while controlling risk.

---

## 🚀 Key Features

- **TF-IDF + Logistic Regression baseline** (interpretable, production-friendly)
- **Real-world datasets** (policy violations, toxic language, benign content)
- **Stratified train / validation / test splits**
- **Confidence calibration (temperature scaling)**
- **Dual-threshold decision system**
  - Auto-Approve @ high precision
  - Auto-Disapprove @ high precision
  - Human review for uncertainty
- **Operational metrics** (coverage, precision, review rate)
- **Interactive Streamlit moderation console**

---

## 🧠 Why This Project Matters

In real Ads and Trust & Safety systems:
- False positives are costly
- Automation must be **safe and explainable**
- Human review capacity is limited

This project focuses on **decision quality**, not just raw accuracy, using calibration and threshold tuning to balance automation and risk.

---

## 📊 Dataset

The training dataset is built by combining multiple real-world sources:

| Source | Usage |
|------|------|
| Policy / toxicity datasets | Disapproved |
| Clean news + marketing text | Approved |
| Ambiguous content | Needs Review |

Final dataset size:

