"""Secondary XGBoost analyses (David). Added after the six test months were seen.

Run, in the folder that holds hour.csv and the outputs of david.py and bianca.py
(run_all.py does this in results/):
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python ../src/david_secondary.py
      ... david_secondary.py quick     everything except the integer-hour re-tuning
Out:  a printed summary, david_secondary_results.json, david_secondary_predictions.csv.
"""

import csv
import json
import math
import os
import sys
import time
import numpy as np
import xgboost as xgb
from datetime import datetime

import baseline
import david
from baseline import load, rmse, time_ordered_folds, percentile_interval, K_FOLDS, N_BOOT, SEED

EXTRA_SEEDS = [1, 2, 3, 4]
CACHE = "secondary_cache"


# ---------------------------------------------------------------- features
def int_hour_row(row):
    """Hour (0-23) and working day as integers, then the same 10 other columns."""
    x = baseline.feature_row(row)
    return [float(row["hr"]), float(row["workingday"])] + x[48:]


def int_hour_matrix(rows):
    return np.array([int_hour_row(r) for r in rows], dtype=np.float32)


# ---------------------------------------------------------------- models on the log scale
def ridge_log(train_rows, predict_sets, alpha):
    """baseline.ridge_fit_predict, step for step, but returning log-scale predictions
    for each list of rows in predict_sets."""
    X = np.array([baseline.feature_row(r) for r in train_rows])
    y = np.array([math.log(1 + r["cnt"]) for r in train_rows])
    n = baseline.N_NUMERIC
    mean = X[:, -n:].mean(axis=0)
    std = X[:, -n:].std(axis=0)
    X[:, -n:] = (X[:, -n:] - mean) / std
    x_mean = X.mean(axis=0)
    y_mean = y.mean()
    Xc = X - x_mean
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - y_mean))
    intercept = y_mean - x_mean @ w
    out = []
    for rows in predict_sets:
        Xp = np.array([baseline.feature_row(r) for r in rows])
        Xp[:, -n:] = (Xp[:, -n:] - mean) / std
        out.append(Xp @ w + intercept)
    return out


def xgb_fit(X, y, config, seed):
    model = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist",
                             random_state=seed, n_jobs=david.N_THREADS, **config)
    model.fit(X, y)
    return model


def rentals(log_pred, factor=1.0):
    """Back to rentals, optionally with a smearing factor; clipped at zero."""
    return [max(factor * math.exp(v) - 1, 0.0) for v in log_pred]


def smearing_factor(y_log, log_pred):
    return float(np.mean(np.exp(np.asarray(y_log, dtype=float) - np.asarray(log_pred, dtype=float))))


def tuned_xgb(X, y, actual, X_test, configs, seed):
    """david.tuned_xgboost with the seed and feature matrix as arguments."""
    folds = time_ordered_folds(len(y), K_FOLDS)
    cv = []
    for config in configs:
        scores = []
        for train_end, valid_end in folds:
            m = xgb_fit(X[:train_end], y[:train_end], config, seed)
            scores.append(rmse(actual[train_end:valid_end], rentals(m.predict(X[train_end:valid_end]))))
        cv.append(sum(scores) / len(scores))
    best = cv.index(min(cv))
    m = xgb_fit(X, y, configs[best], seed)
    return rentals(m.predict(X_test)), {"trial": best, "cv_rmse": cv[best], "config": configs[best]}


# ---------------------------------------------------------------- paired comparisons
def verdict(lo, hi):
    return "tie" if lo <= 0 <= hi else ("better" if hi < 0 else "worse")


def paired(month_rows, preds, pairs):
    """Per-month and pooled RMSE, mean error and paired RMSE differences, with the
    resamples of david.py: one generator (seed 0), months in order, days within month."""
    rng = np.random.default_rng(SEED)
    names = list(preds)
    pooled_sq = {k: np.zeros(N_BOOT) for k in names}
    pooled_n = np.zeros(N_BOOT)
    per_month = {"%s_minus_%s" % p: [] for p in pairs}
    start = 0
    for rows in month_rows:
        part = {k: preds[k][start:start + len(rows)] for k in names}
        start += len(rows)
        sums, hours = david.day_sums(rows, part)
        draws = rng.integers(0, len(hours), size=(N_BOOT, len(hours)))
        totals, n = david.boot_totals(sums, hours, draws)
        actual = [r["cnt"] for r in rows]
        boot = {k: np.sqrt(totals[k]["sq"] / n) for k in names}
        for a, b in pairs:
            diff = rmse(actual, part[a]) - rmse(actual, part[b])
            lo, hi = percentile_interval(boot[a] - boot[b])
            per_month["%s_minus_%s" % (a, b)].append({"diff": diff, "ci": [lo, hi], "verdict": verdict(lo, hi)})
        for k in names:
            pooled_sq[k] += totals[k]["sq"]
        pooled_n += n
    actual = [r["cnt"] for rows in month_rows for r in rows]
    boot = {k: np.sqrt(pooled_sq[k] / pooled_n) for k in names}
    out = {"models": {k: {"rmse": rmse(actual, preds[k]),
                          "rmse_ci": percentile_interval(boot[k]),
                          "mean_error": float(np.mean(np.array(actual) - np.array(preds[k])))}
                      for k in names}}
    for a, b in pairs:
        key = "%s_minus_%s" % (a, b)
        lo, hi = percentile_interval(boot[a] - boot[b])
        verdicts = [m["verdict"] for m in per_month[key]]
        out[key] = {"diff": rmse(actual, preds[a]) - rmse(actual, preds[b]), "ci": [lo, hi],
                    "verdict": verdict(lo, hi), "months": per_month[key],
                    "better_tie_worse": [verdicts.count("better"), verdicts.count("tie"),
                                         verdicts.count("worse")]}
    return out


def read_predictions(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- main
def main(quick=False):
    started = time.time()
    with open("david_results.json") as f:
        primary_all = json.load(f)
    primary = primary_all["months"]
    used = primary_all["settings"]
    if used["xgboost_version"] != xgb.__version__:
        raise SystemExit("Table 1 was made with XGBoost %s but this Python has %s, so the primary XGBoost "
                         "predictions cannot be reproduced. Run:  python -m pip install xgboost==%s numpy==%s"
                         % (used["xgboost_version"], xgb.__version__, used["xgboost_version"], used["numpy_version"]))
    if used["numpy_version"] != np.__version__:
        print("warning: Table 1 used NumPy %s, this Python has %s" % (used["numpy_version"], np.__version__))
    rows = load("hour.csv")
    saved_full = read_predictions("david_predictions.csv")
    saved_nw = read_predictions("bianca_predictions.csv")
    configs0 = david.sample_configs(david.N_TRIALS, david.SEARCH_SEED)

    month_rows, preds, info = [], {}, []

    def add(name, values):
        preds.setdefault(name, []).extend(values)

    # ---- primary refits, seed refits and out-of-fold smearing factors
    for (year, month), prim in zip(david.TEST_MONTHS, primary):
        month_start = datetime(year, month, 1)
        train = [r for r in rows if r["t"] < month_start]
        test = [r for r in rows if r["t"].year == year and r["t"].month == month]
        month_rows.append(test)
        y_log = [math.log(1 + r["cnt"]) for r in train]
        actual_tr = [r["cnt"] for r in train]
        X_tr, X_te, y32 = david.matrix(train), david.matrix(test), david.log_target(train)

        alpha = prim["ridge_tuning"]["alpha"]
        config = configs0[prim["xgboost_tuning"]["trial"]]
        assert config == prim["xgboost_tuning"]["config"]

        ridge_te = ridge_log(train, [test], alpha)[0]
        xgb_te = xgb_fit(X_tr, y32, config, SEED).predict(X_te)

        # out-of-fold log predictions from the five inner CV folds, chosen settings only
        oof = {"ridge": [], "xgboost": []}
        fold_rmse = {"ridge": [], "xgboost": []}
        valid_idx = []
        for train_end, valid_end in time_ordered_folds(len(train), K_FOLDS):
            logs = {"ridge": ridge_log(train[:train_end], [train[train_end:valid_end]], alpha)[0],
                    "xgboost": xgb_fit(X_tr[:train_end], y32[:train_end], config, SEED).predict(X_tr[train_end:valid_end])}
            for name, lp in logs.items():
                oof[name] += list(lp)
                fold_rmse[name].append(rmse(actual_tr[train_end:valid_end], rentals(lp)))
            valid_idx += list(range(train_end, valid_end))

        # the fold scores must equal the CV scores behind Table 1
        for name in ("ridge", "xgboost"):
            cv = sum(fold_rmse[name]) / len(fold_rmse[name])
            tuned = prim["%s_tuning" % name]["cv_rmse"]
            if abs(cv - tuned) > 1e-6:
                raise SystemExit("%s CV RMSE %.4f here, %.4f in david_results.json: the primary model is not "
                                 "reproduced. XGBoost subsampling differs between Windows and Linux; run this "
                                 "on Linux, where Table 1 was made." % (name, cv, tuned))

        y_valid = [y_log[i] for i in valid_idx]
        factors = {name: smearing_factor(y_valid, oof[name]) for name in oof}

        add("ridge", rentals(ridge_te))
        add("xgboost", rentals(xgb_te))
        add("ridge_smear_oof", rentals(ridge_te, factors["ridge"]))
        add("xgboost_smear_oof", rentals(xgb_te, factors["xgboost"]))
        for seed in EXTRA_SEEDS:
            add("xgboost_seed%d" % seed, rentals(xgb_fit(X_tr, y32, config, seed).predict(X_te)))

        info.append({"month": "%d-%02d" % (year, month), "alpha": alpha,
                     "xgboost_trial": prim["xgboost_tuning"]["trial"],
                     "smearing_factors_oof": factors})
        print("%d-%02d  out-of-fold smearing factor: ridge %.3f  xgboost %.3f" % (
            year, month, factors["ridge"], factors["xgboost"]), flush=True)

    # ---- the primary predictions must be reproduced exactly (the CSV has 3 decimals)
    for name in ("ridge", "xgboost"):
        gap = max(abs(p - float(s[name])) for p, s in zip(preds[name], saved_full))
        print("max |%s - david_predictions.csv| = %.4f" % (name, gap))
        if gap > 1e-3:
            raise SystemExit("primary %s predictions not reproduced" % name)
    times = [r["t"].isoformat(sep=" ") for rows_ in month_rows for r in rows_]
    if not times == [s["time"] for s in saved_full] == [s["time"] for s in saved_nw]:
        raise SystemExit("david_predictions.csv or bianca_predictions.csv covers different test hours")
    preds["ridge_no_weather"] = [float(s["ridge"]) for s in saved_nw]
    preds["xgboost_no_weather"] = [float(s["xgboost"]) for s in saved_nw]

    # ---- re-tuned integer-hour XGBoost (cached as it finishes)
    variants = [] if quick else [("xgboost_int_hour", int_hour_matrix, SEED, configs0)]
    tuning = {}
    for name, build, seed, configs in variants:
        os.makedirs(CACHE, exist_ok=True)
        path = os.path.join(CACHE, name + ".json")
        if os.path.exists(path):
            with open(path) as f:
                cached = json.load(f)
            add(name, cached["predictions"])
            tuning[name] = cached["tuning"]
            print("%s loaded from %s" % (name, path))
            continue
        tuning[name], values = [], []
        t0 = time.time()
        for (year, month), test in zip(david.TEST_MONTHS, month_rows):
            train = [r for r in rows if r["t"] < datetime(year, month, 1)]
            pred, choice = tuned_xgb(build(train), david.log_target(train), [r["cnt"] for r in train],
                                     build(test), configs, seed)
            values += pred
            tuning[name].append(choice)
        add(name, values)
        with open(path, "w") as f:
            json.dump({"predictions": values, "tuning": tuning[name]}, f)
        print("%s done in %.0f s; trials chosen %s" % (name, time.time() - t0, [c["trial"] for c in tuning[name]]),
              flush=True)

    # ---- paired comparisons (same resamples as Table 1)
    pairs = [("xgboost", "ridge"),
             ("ridge_smear_oof", "ridge"), ("xgboost_smear_oof", "xgboost"),
             ("xgboost_smear_oof", "ridge_smear_oof"),
             ("ridge_no_weather", "ridge"), ("xgboost_no_weather", "xgboost"),
             ("xgboost_no_weather", "ridge_no_weather")]
    if not quick:
        pairs += [("xgboost_int_hour", "xgboost"), ("xgboost_int_hour", "ridge")]
    for s in EXTRA_SEEDS:
        pairs += [("xgboost_seed%d" % s, "xgboost"), ("xgboost_seed%d" % s, "ridge")]
    res = paired(month_rows, preds, pairs)

    print("\npooled over %d test hours (95%% day-block intervals, same resamples as Table 1)" % len(times))
    for k, m in res["models"].items():
        print("  %-22s RMSE %6.1f [%6.1f, %6.1f]  mean error %+5.1f" % (k, m["rmse"], *m["rmse_ci"], m["mean_error"]))
    print("\n  %-46s %-24s %s" % ("comparison (a minus b)", "pooled RMSE difference", "a better / tie / worse"))
    for a, b in pairs:
        d = res["%s_minus_%s" % (a, b)]
        print("  %-46s %+6.1f [%+6.1f, %+6.1f]   %d / %d / %d" % (
            a + " - " + b, d["diff"], *d["ci"], *d["better_tie_worse"]))

    tag = "_quick" if quick else ""
    with open("david_secondary_results%s.json" % tag, "w") as f:
        json.dump({"analysis": "Secondary analyses specified after the six test months were seen; "
                               "Table 1 (david.py) remains the answer.",
                   "settings": {"seed": SEED, "extra_seeds": EXTRA_SEEDS, "n_trials": david.N_TRIALS,
                                "k_folds": K_FOLDS, "n_boot": N_BOOT, "n_threads": david.N_THREADS,
                                "xgboost_version": xgb.__version__, "numpy_version": np.__version__},
                   "months": info, "variant_tuning": tuning, "comparisons": res,
                   "seconds": time.time() - started}, f, indent=2)
    with open("david_secondary_predictions%s.csv" % tag, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "cnt"] + list(preds))
        for i, t in enumerate(times):
            w.writerow([t, saved_full[i]["cnt"]] + ["%.3f" % preds[k][i] for k in preds])
    print("\ntotal run time: %.0f s" % (time.time() - started))


if __name__ == "__main__":
    main(quick=sys.argv[1:] == ["quick"])
