"""Show what drift monitoring catches, and what it misses, on synthetic loan data.

Usage: python demo.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from drift import drift_report

NUMERIC = ["income", "debt_ratio", "age"]


def make_loans(rng, rows=5000, income=50_000, online=0.3, debt_effect=4.0):
    """Create loan applications and whether each one defaulted."""
    X = pd.DataFrame(
        {
            "income": rng.lognormal(np.log(income), 0.4, rows),
            "debt_ratio": rng.beta(2, 5, rows),
            "age": rng.integers(21, 70, rows),
            "channel": rng.choice(["online", "branch"], rows, p=[online, 1 - online]),
        }
    )
    logit = debt_effect * (X["debt_ratio"] - 0.3) - 1.5 * np.log(X["income"] / 50_000) - 1
    return X, rng.random(rows) < 1 / (1 + np.exp(-logit))


def main():
    rng = np.random.default_rng(42)
    X_train, y_train = make_loans(rng)
    model = make_pipeline(
        make_column_transformer((StandardScaler(), NUMERIC), (OneHotEncoder(), ["channel"])),
        LogisticRegression(),
    ).fit(X_train, y_train)

    scenarios = {
        "No change": {},
        "New customers": {"income": 35_000, "online": 0.7},
        "New behaviour": {"debt_effect": -4.0},
    }
    rows = []
    for name, changes in scenarios.items():
        X, y = make_loans(rng, **changes)
        report = drift_report(X_train, X)
        rows.append(
            {
                "Scenario": name,
                "Drifted columns": ", ".join(report.index[report["status"] == "drift"]) or "none",
                "Highest PSI": round(report["psi"].max(), 3),
                "Model ROC-AUC": round(roc_auc_score(y, model.predict_proba(X)[:, 1]), 3),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
