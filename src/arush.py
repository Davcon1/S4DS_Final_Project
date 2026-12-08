"""Ridge residuals by hour, and an hour-by-lag interaction test decided by the
inner time-ordered CV only (training window before the first test month).
With "secondary": post-hoc variants on all six test months, run after the test
months were seen (draft feedback), so they are secondary to Table 1.

Run:  python arush.py              (expects hour.csv in the same folder)
      python arush.py secondary    (also needs david.py and xgboost)
Out:  a printed summary and arush.png (no test-month rows are used), or with
      "secondary" a printed summary and arush_results.json.
"""

import json
import math
import sys
from contextlib import contextmanager
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import baseline
import david
from baseline import load, rmse, time_ordered_folds, ALPHAS, K_FOLDS, LAGS, TEST_MONTHS, N_BOOT, SEED

FIGURE_PATH = "arush.png"
RESULTS_PATH = "arush_results.json"
SECONDARY_MODELS = ["naive", "ridge", "xgboost", "ridge_hx", "ridge_bc", "xgboost_bc"]
SECONDARY_PAIRS = [("xgboost", "ridge"),            # the primary answer: must reproduce Table 1
                   ("ridge_hx", "ridge"), ("xgboost", "ridge_hx"),
                   ("ridge_bc", "ridge"), ("xgboost_bc", "xgboost"), ("xgboost_bc", "ridge_bc")]
baseline_feature_row = baseline.feature_row


# ---------------------------------------------------------------- features
def interaction_feature_row(row):
    """Baseline 58 columns plus 72 hour-by-lag columns (hour indicator times log lag).
    The new columns sit before the numeric block, so baseline's last-N_NUMERIC
    scaling still applies to exactly the same 7 columns."""
    x = baseline_feature_row(row)
    head, numeric = x[:-baseline.N_NUMERIC], x[-baseline.N_NUMERIC:]
    inter = [0.0] * (24 * len(LAGS))
    for j, c in enumerate(row["lag_counts"]):
        inter[24 * j + row["hr"]] = math.log(1 + c)
    return head + inter + numeric


@contextmanager
def patched(module, **values):
    """Temporarily replace module globals. baseline.ridge_fit_predict looks up
    feature_row at call time, and david.summarise/intervals read MODEL_NAMES and
    PAIRS, so their code is reused unchanged."""
    original = {k: getattr(module, k) for k in values}
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in original.items():
            setattr(module, k, v)


# ---------------------------------------------------------------- inner CV
def cv_ridge(train_rows, feature_fn):
    """Same folds, grid and selection rule as baseline.tuned_ridge. Returns the best
    alpha, its per-fold RMSE, and its out-of-fold predictions."""
    folds = time_ordered_folds(len(train_rows), K_FOLDS)
    best = None
    with patched(baseline, feature_row=feature_fn):
        for alpha in ALPHAS:
            pred, scores = [], []
            for train_end, valid_end in folds:
                valid = train_rows[train_end:valid_end]
                p = baseline.ridge_fit_predict(train_rows[:train_end], valid, alpha)
                pred += p
                scores.append(rmse([r["cnt"] for r in valid], p))
            mean = sum(scores) / len(scores)
            if best is None or mean < best["cv_rmse"]:      # first minimum, as in baseline
                best = {"alpha": alpha, "cv_rmse": mean, "fold_rmse": scores, "pred": pred}
    best["rows"] = [r for s, e in folds for r in train_rows[s:e]]
    return best


def by_hour(rows, pred):
    """(mean residual, RMSE, n) per hour of day; residual = actual minus predicted."""
    out = []
    for h in range(24):
        res = [r["cnt"] - p for r, p in zip(rows, pred) if r["hr"] == h]
        out.append((sum(res) / len(res), math.sqrt(sum(e * e for e in res) / len(res)), len(res)))
    return out


# ---------------------------------------------------------------- figure
def figure(hourly, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
    hours = list(range(24))
    for (name, table), colour in zip(hourly.items(), ["tab:blue", "tab:orange"]):
        left.plot(hours, [m for m, _, _ in table], "o-", color=colour, label=name, markersize=3)
        right.plot(hours, [e for _, e, _ in table], "o-", color=colour, label=name, markersize=3)
    left.axhline(0, color="black", linewidth=0.8, linestyle="--")
    left.set_ylabel("Mean residual (rentals per hour)")
    left.set_title("Above zero: model predicts too low")
    right.set_ylim(0, None)
    right.set_ylabel("RMSE (rentals per hour)")
    right.set_title("Error by hour")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day")
    fig.text(0.5, 0.005, "Out-of-fold residuals from the 5 time-ordered CV folds inside the "
             "training window (no test-month data). Data: UCI Bike Sharing Dataset, CC BY 4.0.",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)


# ---------------------------------------------------------------- secondary (post hoc)
def smearing(train_rows, fitted):
    """Duan's smearing factor from training residuals only: mean of exp(log-scale
    residual). A fitted value clipped at zero has an inexact log residual, so the
    number clipped is returned and reported rather than assumed to be zero."""
    res = [math.log(1 + r["cnt"]) - math.log(1 + p) for r, p in zip(train_rows, fitted)]
    return sum(math.exp(e) for e in res) / len(res), sum(p == 0 for p in fitted)


def corrected(pred, factor):
    """exp(log prediction) * factor - 1, clipped at zero (exp(log prediction) = 1 + pred)."""
    return [max((1 + p) * factor - 1, 0.0) for p in pred]


def bias_correct(train_rows, test_rows, pred, ridge_info, xgb_info):
    """Refit the chosen ridge and XGBoost on the training window, predicting training
    and test rows together; the test part must equal the tuned predictions."""
    n = len(train_rows)
    X, X_test = david.matrix(train_rows), david.matrix(test_rows)
    fits = {"ridge": baseline.ridge_fit_predict(train_rows, train_rows + test_rows, ridge_info["alpha"]),
            "xgboost": david.xgb_fit_predict(X, david.log_target(train_rows),
                                             np.vstack([X, X_test]), xgb_info["config"])}
    info = {}
    for name, fit in fits.items():
        assert np.allclose(fit[n:], pred[name]), "%s refit differs from its tuned fit" % name
        factor, clipped = smearing(train_rows, fit[:n])
        pred[name + "_bc"] = corrected(pred[name], factor)
        info[name] = {"factor": factor, "clipped_train": clipped,
                      "clipped_test": sum(p == 0 for p in pred[name])}
        print("  %-7s smearing factor %.4f  (clipped fits: train %d, test %d)" % (
            name, factor, clipped, info[name]["clipped_test"]))
    return info


def secondary(rows, rng):
    """david.rolling_origin plus three variants: ridge with hour-by-lag interactions,
    and smearing-corrected ridge and XGBoost. Same rows, tuning, configs and bootstrap
    draws, so the primary columns reproduce Table 1 and every difference is paired."""
    configs = david.sample_configs(david.N_TRIALS, david.SEARCH_SEED)
    months, pooled_actual = [], []
    pooled_pred = {name: [] for name in SECONDARY_MODELS}
    pooled_totals, pooled_n = None, 0
    for year, month in david.TEST_MONTHS:
        month_start = datetime(year, month, 1)
        train_rows = [r for r in rows if r["t"] < month_start]
        test_rows = [r for r in rows if r["t"].year == year and r["t"].month == month]
        actual = [r["cnt"] for r in test_rows]
        print("\n%d-%02d: train %d rows, test %d rows" % (year, month, len(train_rows), len(test_rows)))

        pred = {"naive": baseline.naive(train_rows, test_rows)}
        pred["ridge"], ridge_info = david.tuned_ridge(train_rows, test_rows)
        pred["xgboost"], xgb_info = david.tuned_xgboost(train_rows, test_rows, configs)
        with patched(baseline, feature_row=interaction_feature_row):
            pred["ridge_hx"], hx_info = david.tuned_ridge(train_rows, test_rows)
        smear = bias_correct(train_rows, test_rows, pred, ridge_info, xgb_info)

        # Error relative to mean demand: CV over the validation blocks, test over the month.
        folds = time_ordered_folds(len(train_rows), K_FOLDS)
        cv_mean = float(np.mean([r["cnt"] for s, e in folds for r in train_rows[s:e]]))
        test_mean = float(np.mean(actual))

        sums, hours = david.day_sums(test_rows, pred)
        draws = rng.integers(0, len(hours), size=(N_BOOT, len(hours)))   # same draws as david.py
        totals, n = david.boot_totals(sums, hours, draws)
        with patched(david, MODEL_NAMES=SECONDARY_MODELS, PAIRS=SECONDARY_PAIRS):
            res = david.summarise(actual, pred, david.intervals(totals, n))
        res.update({"label": month_start.strftime("%b"), "n_train": len(train_rows),
                    "n_test": len(test_rows), "cv_mean_demand": cv_mean, "test_mean_demand": test_mean,
                    "tuning": {"ridge": ridge_info, "ridge_hx": hx_info,
                               "xgboost": {k: xgb_info[k] for k in ("trial", "cv_rmse", "config")}},
                    "smearing": smear})
        res["relative"] = {name: {"cv": res["tuning"][name]["cv_rmse"] / cv_mean,
                                  "test": res[name]["rmse"] / test_mean}
                           for name in ("ridge", "ridge_hx", "xgboost")}
        months.append(res)

        pooled_actual += actual
        for name in SECONDARY_MODELS:
            pooled_pred[name] += pred[name]
        if pooled_totals is None:
            pooled_totals, pooled_n = totals, n
        else:
            for name in SECONDARY_MODELS:
                for k in ("sq", "abs"):
                    pooled_totals[name][k] = pooled_totals[name][k] + totals[name][k]
            pooled_n = pooled_n + n

    print("\nall %d test months pooled (%d hours)" % (len(months), len(pooled_actual)))
    with patched(david, MODEL_NAMES=SECONDARY_MODELS, PAIRS=SECONDARY_PAIRS):
        pooled = david.summarise(pooled_actual, pooled_pred, david.intervals(pooled_totals, pooled_n))
    pooled["test_mean_demand"] = float(np.mean(pooled_actual))
    return months, pooled


def print_secondary(months, pooled):
    print("\nsecondary table: paired RMSE differences [95% CI], rentals per hour")
    print("  %-5s " % "" + "".join("%-26s" % ("%s-%s" % p) for p in SECONDARY_PAIRS))
    for res in months + [dict(pooled, label="All")]:
        print("  %-5s " % res["label"] + "".join(
            "%+6.1f [%+6.1f, %+6.1f]  " % (res["%s_minus_%s" % p]["rmse_diff"], *res["%s_minus_%s" % p]["ci"])
            for p in SECONDARY_PAIRS))
    print("\nRMSE / mean demand (CV vs test), smearing factors")
    for res in months:
        print("  %-4s " % res["label"] + "  ".join(
            "%s %.2f/%.2f" % (name, res["relative"][name]["cv"], res["relative"][name]["test"])
            for name in res["relative"]) + "   factor ridge %.3f xgboost %.3f" % (
            res["smearing"]["ridge"]["factor"], res["smearing"]["xgboost"]["factor"]))


if __name__ == "__main__":
    rows = load("hour.csv")
    if sys.argv[1:] == ["secondary"]:
        months, pooled = secondary(rows, np.random.default_rng(SEED))
        print_secondary(months, pooled)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"months": months, "pooled": pooled}, f, indent=2)
        sys.exit()
    train_rows = [r for r in rows if r["t"] < datetime(*TEST_MONTHS[0], 1)]
    print("\ninner CV on %d training rows (before the first test month)" % len(train_rows))

    fits = {"ridge": cv_ridge(train_rows, baseline_feature_row),
            "ridge + hour x lag": cv_ridge(train_rows, interaction_feature_row)}
    for name, f in fits.items():
        print("  %-18s alpha = %.3g  CV RMSE %.1f  folds %s" % (
            name, f["alpha"], f["cv_rmse"], " ".join("%.1f" % s for s in f["fold_rmse"])))

    base, inter = fits["ridge"], fits["ridge + hour x lag"]
    diffs = [b - a for a, b in zip(base["fold_rmse"], inter["fold_rmse"])]
    print("  interaction minus ridge, per fold: %s  (better in %d of %d folds)" % (
        " ".join("%+.1f" % d for d in diffs), sum(d < 0 for d in diffs), len(diffs)))
    print("  inner-CV choice: %s" % min(fits, key=lambda n: fits[n]["cv_rmse"]))

    hourly = {name: by_hour(f["rows"], f["pred"]) for name, f in fits.items()}
    print("\nout-of-fold residuals by hour (mean residual / RMSE)")
    print("  hour     n   " + "   ".join("%-20s" % n for n in hourly))
    for h in range(24):
        n = hourly["ridge"][h][2]
        cells = "   ".join("%+7.1f / %6.1f      " % hourly[name][h][:2] for name in hourly)
        print("  %4d %5d   %s" % (h, n, cells))
    figure(hourly, FIGURE_PATH)
