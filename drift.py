"""Compare production data with training data and report drifted columns.

Usage: python drift.py reference.csv current.csv

The exit code is 1 when any column has drifted, so a scheduled job or CI step
can fail on drift.
"""

import argparse
import sys

import numpy as np
import pandas as pd

BINS = 10
# Common rule of thumb: below 0.1 is stable, above 0.25 is a major shift.
WARNING, DRIFT = 0.1, 0.25
MISSING = "<missing>"


def shares(reference: pd.Series, current: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return the share of rows in each bin or category for both datasets."""
    if pd.api.types.is_numeric_dtype(reference) and not pd.api.types.is_bool_dtype(reference):
        # Bin edges come from the reference only; the open ends catch new extremes.
        edges = np.unique(reference.quantile(np.linspace(0, 1, BINS + 1)[1:-1]).dropna())
        edges = np.concatenate([[-np.inf], edges, [np.inf]])
        current = pd.to_numeric(current)
        reference, current = pd.cut(reference, edges), pd.cut(current, edges)
    # Missing values get their own group, so a broken upstream field shows up.
    reference = reference.astype(object).where(reference.notna(), MISSING)
    current = current.astype(object).where(current.notna(), MISSING)
    counts = pd.concat([reference.value_counts(), current.value_counts()], axis=1).fillna(0)
    values = counts.to_numpy(dtype=float)
    return values[:, 0] / values[:, 0].sum(), values[:, 1] / values[:, 1].sum()


def psi(reference: pd.Series, current: pd.Series) -> float:
    """Population stability index: 0 means identical distributions."""
    expected, actual = shares(reference, current)
    # A small floor avoids dividing by zero when a group is empty on one side.
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    if reference.empty or current.empty:
        raise ValueError("Both datasets need at least one row")
    missing = set(reference.columns) - set(current.columns)
    if missing:
        raise ValueError(f"Columns missing from current data: {sorted(missing)}")

    scores = {column: psi(reference[column], current[column]) for column in reference.columns}
    report = pd.DataFrame({"psi": scores}).sort_values("psi", ascending=False)
    report["status"] = np.select(
        [report["psi"] >= DRIFT, report["psi"] >= WARNING], ["drift", "warning"], "ok"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="CSV with the training data")
    parser.add_argument("current", help="CSV with recent production data")
    args = parser.parse_args()
    report = drift_report(pd.read_csv(args.reference), pd.read_csv(args.current))
    print(report.round(3).to_string())
    return int((report["status"] == "drift").any())


if __name__ == "__main__":
    sys.exit(main())
