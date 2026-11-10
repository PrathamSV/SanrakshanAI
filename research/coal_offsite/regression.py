#!/usr/bin/env python3
"""Regression: does a mine's size and expansion rate predict how much extra forest it loses nearby?

One row per mine (only mines that have controls). For each zone:

    excess_pp = mine loss rate - plain average of its controls' loss rate      (pp of 2015 forest, 2016-2025)
    excess_pp ~ b0 + b1 * log(envelope area, km2) + b2 * log(new footprint per year, ha/yr)

Fitted by weighted least squares, each mine weighted by the forest area in that zone (so a mine with
2 ha of forest, where 1 ha lost reads as 50 %, cannot dominate). With ~19 mines this is a small model, so:
  - 95 % intervals come from resampling mines (bootstrap),
  - p-values come from shuffling the outcome across mines (permutation), which assumes nothing about
    the error distribution,
  - leave-one-mine-out (LOO) R2 says how well the model predicts a mine it has not seen; a value at or
    below 0 means it predicts no better than the average.

Outcomes: Hansen loss, and NDVI-drop loss with and without 2020 and 2022 (years with suspect composites).
Writes outputs/regression_data.csv, outputs/regression_results.csv and outputs/regression_summary.txt.

Usage:  python research/coal_offsite/regression.py [--draws 5000]
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
ZONES = {"0-5 km": ["R1", "R2", "R3"], "0-1 km": ["R1"], "1-2 km": ["R2"], "2-5 km": ["R3"], "5-10 km": ["R4"]}
EXPANSION_YEARS = 9  # new footprint is counted over 2016-2024
OUTCOMES = {
    "Hansen": ("hl", list(range(2016, 2026))),
    "NDVI-drop": ("nd", list(range(2016, 2026))),
    "NDVI-drop excl. 2020 & 2022": ("nd", [y for y in range(2016, 2026) if y not in (2020, 2022)]),
}
PREDICTORS = ["log_size_km2", "log_expansion_ha_yr"]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def build_rows(metric: str, years: list[int], zones: list[str]) -> list[dict]:
    loss_rows = list(csv.DictReader(open(OUT / "forest_loss_by_zone.csv")))
    mines = {r["mine_id"]: r for r in csv.DictReader(open(OUT / "mines_selected.csv"))}
    acc = defaultdict(lambda: {"ml": 0.0, "mf": 0.0, "c": defaultdict(lambda: [0.0, 0.0])})
    for r in loss_rows:
        if r["zone"] not in zones:
            continue
        loss = sum(f(r.get(f"{metric}_{y}")) for y in years)
        forest = f(r["f2015_ha"])
        a = acc[r["mine_id"]]
        if r["role"] == "mine":
            a["ml"] += loss
            a["mf"] += forest
        else:
            a["c"][r["unit_id"]][0] += loss
            a["c"][r["unit_id"]][1] += forest
    rows = []
    for mid, a in sorted(acc.items()):
        if not a["c"] or a["mf"] <= 0:
            continue
        cl = sum(v[0] for v in a["c"].values()) / len(a["c"])
        cf = sum(v[1] for v in a["c"].values()) / len(a["c"])
        if cf <= 0:
            continue
        m = mines[mid]
        size = f(m["area_km2"])
        rate = f(m["op_change_ha"]) / EXPANSION_YEARS
        mine_pct, ctrl_pct = 100 * a["ml"] / a["mf"], 100 * cl / cf
        rows.append({
            "mine_id": mid, "district": m["district"], "size_km2": size, "expansion_ha_yr": rate,
            "log_size_km2": math.log(size), "log_expansion_ha_yr": math.log(max(rate, 0.1)),
            "forest_ha": a["mf"], "mine_loss_pct": mine_pct, "control_loss_pct": ctrl_pct, "excess_pp": mine_pct - ctrl_pct,
        })
    return rows


def wls(X, y, w):
    W = np.sqrt(w)[:, None]
    beta, *_ = np.linalg.lstsq(X * W, y * W[:, 0], rcond=None)
    return beta


def r2(X, y, w, beta):
    yhat = X @ beta
    ybar = np.average(y, weights=w)
    return 1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - ybar) ** 2)


def fit(rows: list[dict], draws: int, rng: np.random.Generator) -> dict:
    y = np.array([r["excess_pp"] for r in rows])
    w = np.array([r["forest_ha"] for r in rows])
    w = w / w.mean()
    Z = np.array([[r[p] for p in PREDICTORS] for r in rows])
    mu, sd = Z.mean(0), Z.std(0, ddof=1)
    X = np.column_stack([np.ones(len(y)), Z])
    beta = wls(X, y, w)
    fit_r2 = r2(X, y, w, beta)
    n = len(y)

    boots = []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        if len(set(i)) < 4:
            continue
        boots.append(wls(X[i], y[i], w[i]))
    boots = np.array(boots)

    # Permutation: shuffle the outcome across mines; p = share of shuffles with |coef| or R2 at least as large.
    perm_b, perm_r2 = [], []
    for _ in range(draws):
        yp = rng.permutation(y)
        bp = wls(X, yp, w)
        perm_b.append(bp)
        perm_r2.append(r2(X, yp, w, bp))
    perm_b, perm_r2 = np.array(perm_b), np.array(perm_r2)

    # Leave-one-mine-out predictive R2 (weighted)
    pred = np.empty(n)
    for k in range(n):
        keep = np.arange(n) != k
        pred[k] = X[k] @ wls(X[keep], y[keep], w[keep])
    ybar = np.average(y, weights=w)
    loo_r2 = 1 - np.sum(w * (y - pred) ** 2) / np.sum(w * (y - ybar) ** 2)

    out = {"n_mines": n, "r2": fit_r2, "r2_perm_p": (np.sum(perm_r2 >= fit_r2) + 1) / (draws + 1), "loo_r2": loo_r2,
           "intercept": beta[0], "weighted_mean_excess_pp": ybar}
    for j, p in enumerate(PREDICTORS, start=1):
        out[f"{p}_coef"] = beta[j]
        out[f"{p}_ci_lo"] = np.percentile(boots[:, j], 2.5)
        out[f"{p}_ci_hi"] = np.percentile(boots[:, j], 97.5)
        out[f"{p}_perm_p"] = (np.sum(np.abs(perm_b[:, j]) >= abs(beta[j])) + 1) / (draws + 1)
        # Effect of doubling the predictor, in pp
        out[f"{p}_per_doubling_pp"] = beta[j] * math.log(2)
    out["predictor_corr"] = float(np.corrcoef(Z[:, 0], Z[:, 1])[0, 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()
    rng = np.random.default_rng(2016)
    results, data_rows, lines = [], [], []
    for oname, (metric, years) in OUTCOMES.items():
        lines.append(f"\n== {oname} ==")
        lines.append(f"{'zone':8s} {'n':>3s} {'R2':>5s} {'p(R2)':>6s} {'LOO R2':>7s} | "
                     f"{'size: pp per doubling [95% CI]':>34s} {'p':>6s} | {'expansion: pp per doubling [95% CI]':>38s} {'p':>6s}")
        for zname, zones in ZONES.items():
            rows = build_rows(metric, years, zones)
            for r in rows:
                data_rows.append({"outcome": oname, "zone": zname, **r})
            res = fit(rows, args.draws, rng)
            results.append({"outcome": oname, "zone": zname, **res})
            s, e = PREDICTORS
            lines.append(
                f"{zname:8s} {res['n_mines']:3d} {res['r2']:5.2f} {res['r2_perm_p']:6.3f} {res['loo_r2']:7.2f} | "
                f"{res[f'{s}_per_doubling_pp']:+8.3f} [{res[f'{s}_ci_lo'] * math.log(2):+7.3f},{res[f'{s}_ci_hi'] * math.log(2):+7.3f}] {res[f'{s}_perm_p']:6.3f} | "
                f"{res[f'{e}_per_doubling_pp']:+8.3f} [{res[f'{e}_ci_lo'] * math.log(2):+7.3f},{res[f'{e}_ci_hi'] * math.log(2):+7.3f}] {res[f'{e}_perm_p']:6.3f}")
        lines.append(f"(size and expansion rate are correlated across mines: r = {results[-1]['predictor_corr']:.2f})")
    for path, rows in ((OUT / "regression_data.csv", data_rows), (OUT / "regression_results.csv", results)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    text = "\n".join(lines)
    (OUT / "regression_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
