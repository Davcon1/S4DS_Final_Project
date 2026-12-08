"""No-weather sensitivity analysis (Bianca).

Run:  python bianca.py                        all six test months
      python bianca.py 1                      first month only (development)
      python bianca.py 6 david_predictions.csv  also compare with full models
Needs hour.csv, baseline.py and david.py in the same folder.
Out:  bianca_results.json, bianca_predictions.csv, bianca.png
"""

import csv
import json
import sys
import time
from datetime import datetime
import numpy as np
import baseline
import david

# May whoever reads this always have a cold pillow.

# ---------------------------------------------------------------- features
original_feature_row = baseline.feature_row


def feature_row(row):
    """Keep the 48 calendar indicators and the three log demand lags."""
    x = original_feature_row(row)
    if len(x) != 58:
        raise ValueError("Expected 58 columns in baseline.feature_row")
    return x[:48] + x[55:]


def rolling_origin(rows, months, rng):
    """Use David's evaluation with only the weather columns removed."""
    old_feature_row = baseline.feature_row
    old_n_numeric = baseline.N_NUMERIC
    if old_n_numeric != 7:
        raise ValueError("Expected seven numeric columns in the full model")
    baseline.feature_row = feature_row
    baseline.N_NUMERIC = 3                         # scale the three lags only
    try:
        return david.rolling_origin(rows, months, rng)
    finally:
        baseline.feature_row = old_feature_row
        baseline.N_NUMERIC = old_n_numeric

# ---------------------------------------------------------------- weather comparison

def compare_weather(saved, path):
    """Pooled paired RMSE changes, no weather minus full (CSV precision)."""
    with open(path, newline="") as f:
        full = list(csv.DictReader(f))
    if len(full) != len(saved):
        raise ValueError("Prediction files cover different numbers of hours")
    rows = []
    names = ["ridge_full", "xgboost_full", "ridge_no_weather", "xgboost_no_weather"]
    predictions = {name: [] for name in names}
    for old, new in zip(full, saved):
        t, cnt, naive, ridge, xgb = new
        if old["time"] != t or float(old["cnt"]) != float(cnt):
            raise ValueError("Mismatched test hour: %s" % t)
        if float(old["naive"]) != float(naive):
            raise ValueError("Naive predictions differ at %s" % t)
        rows.append({"t": datetime.fromisoformat(t), "cnt": float(cnt)})
        for name, value in zip(names, [old["ridge"], old["xgboost"], ridge, xgb]):
            predictions[name].append(float(value))

    # Same day sums, resampling scheme and seed as David's comparison.
    rng = np.random.default_rng(david.SEED)
    pooled_sq = {name: np.zeros(david.N_BOOT) for name in names}
    pooled_n = np.zeros(david.N_BOOT)
    months = sorted(set((r["t"].year, r["t"].month) for r in rows))
    for year, month in months:
        indices = [i for i, r in enumerate(rows)
                   if (r["t"].year, r["t"].month) == (year, month)]
        test_rows = [rows[i] for i in indices]
        pred = {name: [predictions[name][i] for i in indices] for name in names}
        sums, hours = david.day_sums(test_rows, pred)
        draws = rng.integers(0, len(hours), size=(david.N_BOOT, len(hours)))
        totals, n = david.boot_totals(sums, hours, draws)
        for name in names:
            pooled_sq[name] += totals[name]["sq"]
        pooled_n += n

    actual = [r["cnt"] for r in rows]
    out = {}
    for name in ("ridge", "xgboost"):
        a, b = name + "_no_weather", name + "_full"
        diff = david.rmse(actual, predictions[a]) - david.rmse(actual, predictions[b])
        lo, hi = david.percentile_interval(np.sqrt(pooled_sq[a] / pooled_n)
                                          - np.sqrt(pooled_sq[b] / pooled_n))
        out[name] = {"rmse_change": diff, "ci": [lo, hi]}
        print("  %s: no weather - full RMSE %+.1f [%+.1f, %+.1f]" % (name, diff, lo, hi))
    return out


if __name__ == "__main__":
    n_months = int(sys.argv[1]) if len(sys.argv) > 1 else len(david.TEST_MONTHS)
    if not 1 <= n_months <= len(david.TEST_MONTHS) or len(sys.argv) > 3:
        raise SystemExit("Usage: python bianca.py [months 1-6] [full_predictions.csv]")
    tag = "" if n_months == len(david.TEST_MONTHS) else "_dev"
    started = time.time()
    rows = baseline.load("hour.csv")
    if len(rows) != 16831:
        raise ValueError("Expected 16,831 usable rows, got %d" % len(rows))
    print("\nNo-weather specification (51 columns)")
    results, pooled, saved = rolling_origin(rows, david.TEST_MONTHS[:n_months],
                                            np.random.default_rng(david.SEED))
    expected = [744, 744, 720, 673, 665, 735][:n_months]
    if [r["n_test"] for r in results] != expected or pooled["n_test"] != sum(expected):
        raise ValueError("Unexpected test row counts")
    seconds = time.time() - started
    print("\ntotal run time: %.0f s" % seconds)
    report = {"analysis": "Secondary sensitivity analysis specified after original test results",
              "settings": {"seed": david.SEED, "search_seed": david.SEARCH_SEED,
                           "n_trials": david.N_TRIALS, "k_folds": david.K_FOLDS,
                           "n_boot": david.N_BOOT, "n_threads": david.N_THREADS,
                           "xgboost_version": david.xgb.__version__, "numpy_version": np.__version__,
                           "n_features": 51, "n_numeric": 3},
              "months": results, "pooled": pooled, "seconds": seconds}
    if len(sys.argv) > 2:
        report["weather_effect"] = compare_weather(saved, sys.argv[2])
    with open("bianca_results%s.json" % tag, "w") as f:
        json.dump(report, f, indent=2)
    with open("bianca_predictions%s.csv" % tag, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "cnt"] + david.MODEL_NAMES)
        writer.writerows(saved)
    david.figure(results, pooled, "bianca%s.png" % tag)
