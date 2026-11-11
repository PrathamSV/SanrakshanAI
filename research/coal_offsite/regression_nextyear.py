#!/usr/bin/env python3
"""Does next year's excess forest loss near a mine depend on mine size and how fast it is expanding?

Panel: one row per mine x year t (2016-2024), mines that have controls.
  inputs   log_area      = ln(mine envelope area, km2)
           expansion_ha  = new mine footprint added in year t (ha of persistent new bare ground, from `mines`)
  output   excess_pp     = loss rate in year t+1 within 0-5 km of the mine minus the weighted loss rate of its
                           matched controls in the same zone and year (percentage points of the forest present
                           at the start of year t+1)

Model:  excess_pp(t+1) = b0 + b1 * log_area + b2 * expansion_ha(t)      [variant: + year fixed effects]
Weighted least squares, weight = the mine's forest area in 0-5 km, so a mine with a few hectares of forest
(where 1 ha lost reads as tens of percent) cannot dominate. An unweighted fit is reported too.
Uncertainty: mine-cluster bootstrap (all years of a mine resampled together, since they are not independent).
Predictive skill: leave-one-mine-out R2 (<= 0 means no better than predicting the average).
Outcomes: Hansen, and NDVI-drop with and without 2020 and 2022 (years with suspect composites).

Usage: python research/coal_offsite/regression_nextyear.py [--draws 2000]
Writes outputs/regression_nextyear_panel.csv, _results.csv, _summary.txt
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
NEAR = ("R1", "R2", "R3")  # 0-5 km
YEARS_T = list(range(2016, 2025))  # outcome year t+1 = 2017..2025; 2025 expansion is unconfirmed
OUTCOMES = {
    "Hansen": ("hl", ()),
    "NDVI-drop": ("nd", ()),
    "NDVI-drop excl. 2020 & 2022": ("nd", (2020, 2022)),
}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def forest_start(r, year):
    return f(r["f2000_ha"]) - sum(f(r.get(f"hl_{y}")) for y in range(2001, year))


def build_panel(metric: str, skip_outcome_years=()) -> list[dict]:
    zones = list(csv.DictReader(open(OUT / "forest_loss_by_zone.csv")))
    mines = {r["mine_id"]: r for r in csv.DictReader(open(OUT / "mines_selected.csv"))}
    by = defaultdict(lambda: {"mine": [], "ctrl": defaultdict(list), "w": {}})
    for r in zones:
        if r["zone"] not in NEAR:
            continue
        d = by[r["mine_id"]]
        if r["role"] == "mine":
            d["mine"].append(r)
        else:
            d["ctrl"][r["unit_id"]].append(r)
            d["w"][r["unit_id"]] = f(r["weight"])
    panel = []
    for mid, d in sorted(by.items()):
        m = mines[mid]
        wsum = sum(d["w"].values()) or 1.0
        for t in YEARS_T:
            y = t + 1
            if y in skip_outcome_years:
                continue
            mf = sum(forest_start(r, y) for r in d["mine"])
            ml = sum(f(r[f"{metric}_{y}"]) for r in d["mine"])
            cl = sum(d["w"][u] / wsum * sum(f(r[f"{metric}_{y}"]) for r in rs) for u, rs in d["ctrl"].items())
            cf = sum(d["w"][u] / wsum * sum(forest_start(r, y) for r in rs) for u, rs in d["ctrl"].items())
            if mf <= 0 or cf <= 0:
                continue
            panel.append({
                "mine_id": mid, "district": m["district"], "year_t": t, "outcome_year": y,
                "area_km2": f(m["area_km2"]), "log_area": math.log(f(m["area_km2"])), "expansion_ha": f(m[f"new_{t}"]),
                "forest_ha": mf, "mine_loss_pct": 100 * ml / mf, "control_loss_pct": 100 * cl / cf,
                "excess_pp": 100 * ml / mf - 100 * cl / cf,
            })
    return panel


def design(rows, year_fe: bool):
    X = [[1.0, r["log_area"], r["expansion_ha"]] for r in rows]
    cols = ["const", "log_area", "expansion_ha"]
    if year_fe:
        yrs = sorted({r["outcome_year"] for r in rows})[1:]
        cols += [f"year_{y}" for y in yrs]
        X = [x + [1.0 if r["outcome_year"] == y else 0.0 for y in yrs] for x, r in zip(X, rows)]
    return np.array(X), cols


def wls(X, y, w):
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def fit(rows, weighted: bool, year_fe: bool, draws: int, rng):
    X, cols = design(rows, year_fe)
    y = np.array([r["excess_pp"] for r in rows])
    w = np.array([r["forest_ha"] for r in rows]) if weighted else np.ones(len(rows))
    w = w / w.mean()
    beta = wls(X, y, w)
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[r["mine_id"]].append(i)
    mines = sorted(idx)
    boots = np.array([wls(X[p], y[p], w[p]) for p in
                      (np.concatenate([idx[m] for m in rng.choice(mines, len(mines), replace=True)]) for _ in range(draws))])
    sse = sst = 0.0
    for m in mines:  # leave-one-mine-out prediction
        test, train = np.array(idx[m]), np.array([i for i in range(len(rows)) if rows[i]["mine_id"] != m])
        b = wls(X[train], y[train], w[train])
        sse += np.sum(w[test] * (y[test] - X[test] @ b) ** 2)
        sst += np.sum(w[test] * (y[test] - np.average(y[train], weights=w[train])) ** 2)
    ybar = np.average(y, weights=w)
    r2 = 1 - np.sum(w * (y - X @ beta) ** 2) / np.sum(w * (y - ybar) ** 2)
    terms = []
    for j, c in enumerate(cols):
        if c.startswith("year_"):
            continue
        b = boots[:, j]
        terms.append({"term": c, "coef": beta[j], "ci_lo": np.percentile(b, 2.5), "ci_hi": np.percentile(b, 97.5),
                      "p_boot": min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0)))})
    return terms, {"n_rows": len(rows), "n_mines": len(mines), "r2": r2, "loo_r2": 1 - sse / sst, "mean_excess_pp": ybar}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(2016)
    panel_out, results, lines = [], [], []
    for oname, (metric, skip) in OUTCOMES.items():
        panel = build_panel(metric, skip)
        panel_out += [{"outcome": oname, **r} for r in panel]
        lines.append(f"\n== {oname} ==")
        for weighted in (True, False):
            for year_fe in (False, True):
                terms, s = fit(panel, weighted, year_fe, args.draws, rng)
                spec = ("forest-weighted" if weighted else "unweighted") + (" + year effects" if year_fe else "")
                lines.append(f"{spec:32s} n={s['n_rows']} ({s['n_mines']} mines)  R2={s['r2']:.3f}  leave-one-mine-out R2={s['loo_r2']:+.3f}")
                for t in terms:
                    if t["term"] == "const":
                        continue
                    lines.append(f"    {t['term']:13s} {t['coef']:+9.5f} [{t['ci_lo']:+9.5f}, {t['ci_hi']:+9.5f}]  p={t['p_boot']:.3f}")
                    results.append({"outcome": oname, "spec": spec, **t, **s})
    for name, rows in (("regression_nextyear_panel.csv", panel_out), ("regression_nextyear_results.csv", results)):
        with open(OUT / name, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    head = ("Outcome: excess loss in year t+1 within 0-5 km (pp of forest), mine minus weighted controls.\n"
            "log_area: change per 1 unit of ln(km2), i.e. a mine 2.7x larger. expansion_ha: change per 1 ha of new footprint in year t.")
    text = head + "\n" + "\n".join(lines)
    (OUT / "regression_nextyear_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
