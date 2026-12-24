# ML Drift Monitor

Checks whether production data still looks like the data a model was trained on. It compares each column with the population stability index (PSI) and exits with code 1 when a column has drifted, so a scheduled job or CI step can fail on drift.

## Quick start

```bash
pip install -r requirements.txt
python drift.py reference.csv current.csv
```

```
              psi status
income      0.707  drift
channel     0.702  drift
age         0.003     ok
debt_ratio  0.002     ok
```

PSI below 0.1 is reported as `ok`, 0.1 to 0.25 as `warning`, and 0.25 or more as `drift`. These are common rules of thumb, so tune them for your data. Numeric columns use decile bins from the reference data, and missing values count as their own group.

## What drift monitoring misses

`python demo.py` trains a loan default model on synthetic data, then scores it on three new batches:

| Scenario | Drifted columns | Highest PSI | Model ROC-AUC |
|---|---|---|---|
| No change | none | 0.005 | 0.719 |
| New customers | income, channel | 0.725 | 0.723 |
| New behaviour | none | 0.009 | 0.486 |

- **New customers:** the inputs changed a lot, but the model still ranks applicants equally well. Drift is a reason to investigate, not proof that the model is broken.
- **New behaviour:** the inputs look the same, but the link between debt and default reversed. The model is now no better than guessing, and input monitoring can't see it. Catching this needs real outcomes.

## Tests

```bash
pytest
```
