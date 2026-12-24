import numpy as np
import pandas as pd
import pytest

from drift import drift_report, psi

rng = np.random.default_rng(0)
NORMAL = pd.Series(rng.normal(size=5000))


def test_identical_data_scores_zero():
    assert psi(NORMAL, NORMAL) == pytest.approx(0)


def test_same_distribution_is_stable():
    assert psi(NORMAL, pd.Series(rng.normal(size=5000))) < 0.1


def test_shifted_numbers_drift():
    assert psi(NORMAL, NORMAL + 1) > 0.25


def test_known_categorical_value():
    reference = pd.Series(["a"] * 50 + ["b"] * 50)
    current = pd.Series(["a"] * 80 + ["b"] * 20)
    expected = 0.3 * np.log(0.8 / 0.5) - 0.3 * np.log(0.2 / 0.5)
    assert psi(reference, current) == pytest.approx(expected)


def test_new_category_drifts():
    assert psi(pd.Series(["a"] * 100), pd.Series(["a"] * 50 + ["new"] * 50)) > 0.25


@pytest.mark.parametrize("share", [0.5, 1.0])
def test_missing_values_drift(share):
    current = NORMAL.copy()
    current[: int(len(current) * share)] = np.nan
    assert psi(NORMAL, current) > 0.25


def test_report_sorts_and_labels_columns():
    reference = pd.DataFrame({"stable": NORMAL, "moved": NORMAL})
    report = drift_report(reference, reference.assign(moved=NORMAL + 1))
    assert report["status"].to_dict() == {"moved": "drift", "stable": "ok"}
    assert report.index[0] == "moved"


def test_missing_column_is_an_error():
    with pytest.raises(ValueError, match="b"):
        drift_report(pd.DataFrame({"a": [1], "b": [1]}), pd.DataFrame({"a": [1]}))
