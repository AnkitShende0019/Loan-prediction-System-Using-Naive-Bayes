"""Model loading, exact notebook schema definitions, and preview fallback."""

from __future__ import annotations

import io
import os
import pickle
from typing import Any, BinaryIO, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

# Exact filename created in Step 10 of Loan_pridetion_using_Naive_Bayes.ipynb
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Loan_pridetion_using_Naive_Bayes.pkl",
)

# Exact feature order used during GaussianNB.fit(x_train, y_train) in Step 5 & Step 7
FEATURE_COLUMNS = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "person_home_ownership",
    "loan_amnt",
    "loan_intent",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
    "previous_loan_defaults_on_file",
]

# Alphabetical LabelEncoder mappings verified against the notebook cell outputs
HOME_OWNERSHIP_MAP = {
    "MORTGAGE": 0,
    "OTHER": 1,
    "OWN": 2,
    "RENT": 3,
}

LOAN_INTENT_MAP = {
    "DEBTCONSOLIDATION": 0,
    "EDUCATION": 1,
    "HOMEIMPROVEMENT": 2,
    "MEDICAL": 3,
    "PERSONAL": 4,
    "VENTURE": 5,
}

PREVIOUS_DEFAULT_MAP = {
    "No": 0,
    "Yes": 1,
}

# Friendly labels for UI charts & tables
FEATURE_LABELS = {
    "person_age": "Age",
    "person_income": "Annual Income",
    "person_emp_exp": "Employment Exp.",
    "person_home_ownership": "Home Ownership",
    "loan_amnt": "Loan Amount",
    "loan_intent": "Loan Intent",
    "loan_int_rate": "Interest Rate (%)",
    "loan_percent_income": "Loan / Income Ratio",
    "cb_person_cred_hist_length": "Credit History (Yrs)",
    "credit_score": "Credit Score",
    "previous_loan_defaults_on_file": "Previous Defaults",
}

# Step 9 evaluation metrics reported inside Loan_pridetion_using_Naive_Bayes.ipynb
NOTEBOOK_METRICS = {
    "accuracy": 0.81,
    "test_samples": 9000,
    "train_samples": 36000,
    "class_0": {"label": "Not Approved (0)", "precision": 0.83, "recall": 0.96, "f1": 0.89, "support": 6990},
    "class_1": {"label": "Approved (1)", "precision": 0.66, "recall": 0.31, "f1": 0.42, "support": 2010},
    "macro_avg": {"precision": 0.75, "recall": 0.63, "f1": 0.65},
    "weighted_avg": {"precision": 0.79, "recall": 0.81, "f1": 0.78},
}


def _build_preview_demo_model() -> GaussianNB:
    """Create a synthetic GaussianNB preview model calibrated to the notebook's output stats.

    Used strictly when Loan_pridetion_using_Naive_Bayes.pkl has not yet been placed
    in the app folder or uploaded through the sidebar.
    """
    rng = np.random.default_rng(42)
    n_0, n_1 = 7800, 2200  # Matches class_prior_ [0.78, 0.22] in Step 7

    # Class 0 stats informed by notebook theta_ / var_ & correlation outputs
    age_0 = np.clip(rng.normal(27.81, np.sqrt(43.7), n_0), 20, 75)
    inc_0 = np.clip(rng.normal(86596.35, 42000.0, n_0), 8000, 300000)
    exp_0 = np.clip(rng.normal(5.44, np.sqrt(44.0), n_0).round(), 0, 50)
    home_0 = rng.choice([0, 1, 2, 3], size=n_0, p=[0.48, 0.01, 0.08, 0.43])
    loan_0 = np.clip(rng.normal(9200.0, 6100.0, n_0), 500, 35000)
    intent_0 = rng.choice([0, 1, 2, 3, 4, 5], size=n_0, p=[0.15, 0.22, 0.10, 0.17, 0.17, 0.19])
    rate_0 = np.clip(rng.normal(10.45, 2.75, n_0), 5.4, 20.0)
    pct_0 = np.clip(loan_0 / inc_0, 0.01, 0.65)
    hist_0 = np.clip(rng.normal(5.88, np.sqrt(22.1), n_0), 2, 30)
    score_0 = np.clip(rng.normal(632.8, np.sqrt(2540.0), n_0).round(), 390, 850)
    def_0 = rng.choice([0, 1], size=n_0, p=[0.35, 0.65])

    # Class 1 stats informed by notebook theta_ / var_ & correlation outputs
    age_1 = np.clip(rng.normal(27.51, np.sqrt(42.9), n_1), 20, 75)
    inc_1 = np.clip(rng.normal(59800.63, 28000.0, n_1), 8000, 220000)
    exp_1 = np.clip(rng.normal(5.17, np.sqrt(42.5), n_1).round(), 0, 50)
    home_1 = rng.choice([0, 1, 2, 3], size=n_1, p=[0.22, 0.01, 0.04, 0.73])
    loan_1 = np.clip(rng.normal(10800.0, 6500.0, n_1), 500, 35000)
    intent_1 = rng.choice([0, 1, 2, 3, 4, 5], size=n_1, p=[0.21, 0.17, 0.12, 0.22, 0.14, 0.14])
    rate_1 = np.clip(rng.normal(12.85, 2.95, n_1), 5.4, 20.0)
    pct_1 = np.clip(loan_1 / inc_1, 0.05, 0.65)
    hist_1 = np.clip(rng.normal(5.75, np.sqrt(22.5), n_1), 2, 30)
    score_1 = np.clip(rng.normal(632.02, np.sqrt(2520.0), n_1).round(), 390, 850)
    def_1 = np.zeros(n_1, dtype=int)  # theta_[1, 10] == 0.0 in Step 7

    X_0 = np.column_stack([age_0, inc_0, exp_0, home_0, loan_0, intent_0, rate_0, pct_0, hist_0, score_0, def_0])
    X_1 = np.column_stack([age_1, inc_1, exp_1, home_1, loan_1, intent_1, rate_1, pct_1, hist_1, score_1, def_1])
    X = pd.DataFrame(np.vstack([X_0, X_1]), columns=FEATURE_COLUMNS)
    y = np.concatenate([np.zeros(n_0, dtype=int), np.ones(n_1, dtype=int)])

    model = GaussianNB()
    model.fit(X, y)
    return model


def _unpickle_bytes(raw: bytes) -> Any:
    """Try loading a model with pickle first, then joblib."""
    try:
        return pickle.loads(raw)
    except Exception:
        return joblib.load(io.BytesIO(raw))


def validate_model(model: Any) -> Tuple[bool, str]:
    """Ensure the loaded object behaves like the trained 11-feature classifier."""
    if not hasattr(model, "predict"):
        return False, "Uploaded object does not implement a `.predict()` method."
    n_feat = getattr(model, "n_features_in_", None)
    if n_feat is not None and int(n_feat) != len(FEATURE_COLUMNS):
        return (
            False,
            f"Expected {len(FEATURE_COLUMNS)} features matching the notebook, but model expects {n_feat}.",
        )
    return True, "Model validated."


def load_model(uploaded_file: BinaryIO | None = None) -> Tuple[Any, str, str | None]:
    """Return `(model, source_mode, warning_message)`.

    `source_mode` is one of: `"uploaded"`, `"local_pkl"`, or `"demo_fallback"`.
    """
    if uploaded_file is not None:
        raw = uploaded_file.read()
        try:
            model = _unpickle_bytes(raw)
            ok, msg = validate_model(model)
            if ok:
                return model, "uploaded", None
            return _build_preview_demo_model(), "demo_fallback", msg
        except Exception as exc:
            return _build_preview_demo_model(), "demo_fallback", f"Could not load uploaded .pkl: {exc}"

    if os.path.exists(DEFAULT_MODEL_PATH):
        try:
            with open(DEFAULT_MODEL_PATH, "rb") as f:
                model = _unpickle_bytes(f.read())
            ok, msg = validate_model(model)
            if ok:
                return model, "local_pkl", None
            return _build_preview_demo_model(), "demo_fallback", msg
        except Exception as exc:
            return _build_preview_demo_model(), "demo_fallback", f"Found local .pkl but failed to load: {exc}"

    return (
        _build_preview_demo_model(),
        "demo_fallback",
        None,
    )


def build_feature_frame(
    *,
    person_age: float,
    person_income: float,
    person_emp_exp: int,
    home_ownership: str,
    loan_amnt: float,
    loan_intent: str,
    loan_int_rate: float,
    loan_percent_income: float,
    cb_person_cred_hist_length: float,
    credit_score: int,
    previous_default: str,
) -> pd.DataFrame:
    """Assemble a single-row DataFrame with exact column names & order for prediction."""
    row = {
        "person_age": float(person_age),
        "person_income": float(person_income),
        "person_emp_exp": int(person_emp_exp),
        "person_home_ownership": HOME_OWNERSHIP_MAP[home_ownership],
        "loan_amnt": float(loan_amnt),
        "loan_intent": LOAN_INTENT_MAP[loan_intent],
        "loan_int_rate": float(loan_int_rate),
        "loan_percent_income": float(loan_percent_income),
        "cb_person_cred_hist_length": float(cb_person_cred_hist_length),
        "credit_score": int(credit_score),
        "previous_loan_defaults_on_file": PREVIOUS_DEFAULT_MAP[previous_default],
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def compute_log_likelihood_deltas(model: Any, x_row: pd.DataFrame) -> pd.DataFrame | None:
    """Compute per-feature GaussianNB log-likelihood difference log P(x_i|1) - log P(x_i|0)."""
    if not (hasattr(model, "theta_") and hasattr(model, "var_")):
        return None
    if model.theta_.shape != (2, len(FEATURE_COLUMNS)):
        return None

    x = x_row[FEATURE_COLUMNS].to_numpy(dtype=float)[0]
    deltas = []
    for idx, col in enumerate(FEATURE_COLUMNS):
        mu0, mu1 = float(model.theta_[0, idx]), float(model.theta_[1, idx])
        v0 = max(float(model.var_[0, idx]), 1e-12)
        v1 = max(float(model.var_[1, idx]), 1e-12)
        ll0 = -0.5 * (np.log(2.0 * np.pi * v0) + ((x[idx] - mu0) ** 2) / v0)
        ll1 = -0.5 * (np.log(2.0 * np.pi * v1) + ((x[idx] - mu1) ** 2) / v1)
        deltas.append(
            {
                "feature": FEATURE_LABELS[col],
                "column": col,
                "delta": float(ll1 - ll0),
                "direction": "Favors Approval (1)" if (ll1 - ll0) >= 0 else "Favors Not Approved (0)",
            }
        )
    df = pd.DataFrame(deltas)
    df = df.reindex(df["delta"].abs().sort_values(ascending=True).index)
    return df
