#!/usr/bin/env python3
"""Regression of excess forest loss near mines on the variables flagged by correlates.py.

Outcomes (0-5 km, 2016-2025, mine minus plain average of its controls, pp of 2015 forest):
  Hansen  ~ pretrend_2012_15_pct_yr + new_footprint_per_km2 + n_controls
  NDVI    ~ log(other_mining_10km_ha) + log(footprint_2015_ha) + growth_share     (NDVI excludes 2020, 2022)
n_controls is in the Hansen model as an adjustment for match quality, not as a driver.

19 mines, so at most three predictors per model. Predictors are standardised (coefficients = pp per 1 SD).
Reported for each model, unweighted and forest-weighted:
  - coefficients with mine-bootstrap 95 % intervals
  - R2 and a permutation p-value for R2 (shuffle the outcome across mines)
  - leave-one-mine-out R2 with the variables held fixed (optimistic: they were chosen on all 19 mines)
  - nested leave-one-mine-out R2: in each fold the variable screen of correlates.py is re-run on the other
    18 mines and the top three are refitted. This is the honest estimate of predictive skill for
    "screen, then regress". At or below 0 = no better than predicting the average.

Usage: python research/coal_offsite/driver_model.py [--draws 3000]
Writes outputs/driver_model_results.csv and outputs/driver_model_summary.txt
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import correlates as C  # noqa: E402

OUT = C.OUT
LOG_VARS = {"footprint_2015_ha", "other_mining_10km_ha", "other_mining_30km_ha", "new_footprint_ha", "envelope_km2",
            "forest_0_5km_ha", "dist_highway_m", "dist_town_m", "n_polygons", "new_footprint_per_km2"}
MODELS = {
    "Hansen excess (pp)": ("hansen_pp", ["pretrend_2012_15_pct_yr", "new_footprint_per_km2", "n_controls"]),
    "NDVI excess excl. 2020/22 (pp)": ("ndvi_pp", ["other_mining_10km_ha", "footprint_2015_ha", "growth_share"]),
}
EXCLUDE_FROM_SCREEN = set(C.OUTCOMES) | {"mine_id", "district"}


def tx(name, v):
    return math.log1p(max(v, 0.0)) if name in LOG_VARS else v


def matrix(rows, feats):
    Z = np.array([[tx(f_, r[f_]) for f_ in feats] for r in rows], float)
    return Z


def wls(X, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def r2(y, yhat, w):
    ybar = np.average(y, weights=w)
    return 1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - ybar) ** 2)


def standardise(Ztr, Zte=None):
    mu, sd = Ztr.mean(0), Ztr.std(0, ddof=1)
    sd[sd == 0] = 1
    Xtr = np.column_stack([np.ones(len(Ztr)), (Ztr - mu) / sd])
    if Zte is None:
        return Xtr
    return Xtr, np.column_stack([np.ones(len(Zte)), (Zte - mu) / sd])


def screen(rows, outcome, k=3):
    feats = [f_ for f_ in rows[0] if f_ not in EXCLUDE_FROM_SCREEN and f_ != "expansion_year"]
    scored = []
    for f_ in feats:
        pairs = [(r[f_], r[outcome]) for r in rows if r[f_] is not None and r[outcome] is not None]
        if len(pairs) < len(rows):
            continue  # need complete data for the regression
        rho = C.spearman([p[0] for p in pairs], [p[1] for p in pairs])
        if math.isfinite(rho):
            scored.append((abs(rho), f_))
    return [f_ for _, f_ in sorted(scored, reverse=True)[:k]]


def fit_model(rows, outcome, feats, weighted, draws, rng):
    rows = [r for r in rows if r[outcome] is not None and all(r[f_] is not None for f_ in feats)]
    y = np.array([r[outcome] for r in rows])
    w = np.array([r["forest_0_5km_ha"] for r in rows]) if weighted else np.ones(len(rows))
    w = w / w.mean()
    Z = matrix(rows, feats)
    X = standardise(Z)
    beta = wls(X, y, w)
    fit_r2 = r2(y, X @ beta, w)
    n = len(y)
    boots = np.array([wls(X[i], y[i], w[i]) for i in (rng.integers(0, n, n) for _ in range(draws))])
    perm = np.array([r2(yp, X @ wls(X, yp, w), w) for yp in (rng.permutation(y) for _ in range(draws))])
    # LOO with fixed variables
    pred = np.empty(n)
    for k in range(n):
        tr = np.arange(n) != k
        Xtr, Xte = standardise(Z[tr], Z[[k]])
        pred[k] = (Xte @ wls(Xtr, y[tr], w[tr]))[0]
    loo = r2(y, pred, w)
    # Nested LOO: re-screen variables without mine k
    npred = np.empty(n)
    chosen = []
    for k in range(n):
        tr_rows = [r for j, r in enumerate(rows) if j != k]
        fs = screen(tr_rows, outcome)
        chosen.append(tuple(fs))
        Ztr, Zte = matrix(tr_rows, fs), matrix([rows[k]], fs)
        wtr = np.delete(w, k)
        Xtr, Xte = standardise(Ztr, Zte)
        npred[k] = (Xte @ wls(Xtr, np.delete(y, k), wtr))[0]
    nested = r2(y, npred, w)
    terms = [{"term": f_, "coef_pp_per_sd": beta[j + 1], "ci_lo": np.percentile(boots[:, j + 1], 2.5),
              "ci_hi": np.percentile(boots[:, j + 1], 97.5),
              "p_boot": min(1.0, 2 * min(np.mean(boots[:, j + 1] <= 0), np.mean(boots[:, j + 1] >= 0)))}
             for j, f_ in enumerate(feats)]
    stats = {"n": n, "r2": fit_r2, "p_r2": (np.sum(perm >= fit_r2) + 1) / (draws + 1), "loo_r2": loo, "nested_loo_r2": nested,
             "nested_most_common_vars": max(set(chosen), key=chosen.count)}
    return terms, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=3000)
    args = ap.parse_args()
    rng = np.random.default_rng(2016)
    rows = C.build()
    results, lines = [], []
    for name, (outcome, feats) in MODELS.items():
        lines.append(f"\n== {name} ~ {' + '.join(feats)} ==")
        for weighted in (False, True):
            terms, s = fit_model(rows, outcome, feats, weighted, args.draws, rng)
            spec = "forest-weighted" if weighted else "unweighted"
            lines.append(f"{spec}: n={s['n']}  R2={s['r2']:.2f} (permutation p={s['p_r2']:.3f})  "
                         f"LOO R2={s['loo_r2']:+.2f}  nested LOO R2={s['nested_loo_r2']:+.2f}")
            for t in terms:
                lines.append(f"    {t['term']:26s} {t['coef_pp_per_sd']:+8.3f} pp/SD [{t['ci_lo']:+8.3f}, {t['ci_hi']:+8.3f}]  p={t['p_boot']:.3f}")
                results.append({"model": name, "spec": spec, **t, **{k: v for k, v in s.items() if k != "nested_most_common_vars"}})
            lines.append(f"    (nested folds most often picked: {', '.join(s['nested_most_common_vars'])})")
    with open(OUT / "driver_model_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        for r in results:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    text = ("Excess loss within 0-5 km, 2016-2025 (pp of 2015 forest). Coefficients are pp per 1 standard deviation "
            "of the predictor (log scale for skewed ones).\n" + "\n".join(lines))
    (OUT / "driver_model_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
