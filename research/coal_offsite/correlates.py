#!/usr/bin/env python3
"""Which mine characteristics go with more excess forest loss around the mine? (exploratory screen)

One row per mine that has controls (19). Outcomes, all over 2016-2025 within 0-5 km of the mine:
  hansen_pp    Hansen loss rate, mine minus plain average of its controls (pp of 2015 forest)
  hansen_ha    the same excess expressed in hectares of forest (pp x the mine's forest area)
  ndvi_pp      NDVI-drop loss rate excess, excluding 2020 and 2022 (suspect composites)
  ndvi_ha      the same in hectares
Candidates: every mine-level variable the pipeline has (size, growth, terrain, access, protection, forest
available, other mining nearby, pre-2016 loss, location, match quality).

Statistic: Spearman rank correlation (robust to the skewed variables and outliers), p-value by permutation,
and a Benjamini-Hochberg q-value per outcome, because ~25 variables are screened against each outcome and
some will look strong by chance. With 19 mines, |rho| must be about 0.46 just to reach p = 0.05 on one test.

Usage: python research/coal_offsite/correlates.py [--draws 5000]
Writes outputs/correlates.csv and outputs/correlates_summary.txt
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
NEAR = ("R1", "R2", "R3")
POST = [y for y in range(2016, 2026)]
NDVI_YEARS = [y for y in POST if y not in (2020, 2022)]
PRE = list(range(2006, 2016))


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def g(x):
    v = f(x)
    return 0.0 if v is None else v


def forest_start(r, year):
    return g(r["f2000_ha"]) - sum(g(r.get(f"hl_{y}")) for y in range(2001, year))


def excess(units_mine, units_ctrl, metric, years, base_year):
    ml = sum(g(r[f"{metric}_{y}"]) for r in units_mine for y in years)
    mf = sum(forest_start(r, base_year) for r in units_mine)
    k = len(units_ctrl)
    cl = sum(g(r[f"{metric}_{y}"]) for rs in units_ctrl.values() for r in rs for y in years) / k
    cf = sum(forest_start(r, base_year) for rs in units_ctrl.values() for r in rs) / k
    if mf <= 0 or cf <= 0:
        return None, None, mf
    pp = 100 * ml / mf - 100 * cl / cf
    return pp, pp / 100 * mf, mf


def build():
    zones = list(csv.DictReader(open(OUT / "forest_loss_by_zone.csv")))
    mines = {r["mine_id"]: r for r in csv.DictReader(open(OUT / "mines_selected.csv"))}
    cov = {r["mine_id"]: r for r in csv.DictReader(open(OUT / "mine_covariates.csv"))}
    ctrl = {}
    for r in csv.DictReader(open(OUT / "controls_selected.csv")):
        ctrl.setdefault(r["mine_id"], []).append(r)
    by = defaultdict(lambda: {"m": [], "c": defaultdict(list)})
    for r in zones:
        if r["zone"] in NEAR:
            (by[r["mine_id"]]["m"].append(r) if r["role"] == "mine" else by[r["mine_id"]]["c"][r["unit_id"]].append(r))
    rows = []
    for mid, d in sorted(by.items()):
        m, c = mines[mid], cov[mid]
        hpp, hha, forest_ha = excess(d["m"], d["c"], "hl", POST, 2016)
        npp, nha, _ = excess(d["m"], d["c"], "nd", NDVI_YEARS, 2016)
        pre_pp, _, _ = excess(d["m"], d["c"], "hl", PRE, 2006)
        new, old = g(m["op_change_ha"]), g(m["footprint_2015_ha"])
        rows.append({
            "mine_id": mid, "district": m["district"],
            "hansen_pp": hpp, "hansen_ha": hha, "ndvi_pp": npp, "ndvi_ha": nha,
            # size and growth
            "envelope_km2": f(m["area_km2"]), "n_polygons": f(m["n_polygons"]),
            "footprint_2015_ha": old, "new_footprint_ha": new,
            "growth_share": new / (new + old) if new + old else None,
            "new_footprint_per_km2": new / f(m["area_km2"]) if f(m["area_km2"]) else None,
            "expansion_year": f(m.get("expansion_year")),
            # forest and landscape around the mine (0-5 km, 2015)
            "forest_0_5km_ha": forest_ha, "forest_0_5km_pct": f(c["forest2015_pct"]),
            "tree_cover_in_envelope": f(m.get("tc2000_mean")),
            "slope_deg": f(c["slope_mean"]), "elevation_m": f(c["elev_mean"]),
            "dist_highway_m": f(c["dist_highway_m"]), "dist_town_m": f(c["dist_settlement_m"]),
            "protected_share": f(c["pa_frac"]), "built_share": f(c["built_frac"]), "water_share": f(c["water_frac"]),
            "other_mining_10km_ha": f(c.get("a1_ha_r10")), "other_mining_30km_ha": f(c.get("a1_ha_r30")),
            "coal_dark_share": f(m.get("dark_frac")),
            # history and location
            "pre2016_excess_pp": pre_pp, "pretrend_2012_15_pct_yr": f(c["pretrend_pct_yr"]),
            "latitude": f(m["lat"]), "longitude": f(m["lon"]),
            # match quality
            "n_controls": len(ctrl.get(mid, [])),
            "mean_mahalanobis": float(np.mean([g(x["mahalanobis"]) for x in ctrl.get(mid, [])])) if ctrl.get(mid) else None,
        })
    return rows


OUTCOMES = ["hansen_pp", "hansen_ha", "ndvi_pp", "ndvi_ha"]


def rank(v):
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v), dtype=float)
    for val in np.unique(v):
        i = np.where(v == val)[0]
        r[i] = r[i].mean()
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        j = order[i]
        prev = min(prev, p[j] * n / (i + 1))
        q[j] = prev
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()
    rng = np.random.default_rng(2016)
    rows = build()
    feats = [k for k in rows[0] if k not in OUTCOMES + ["mine_id", "district"]]
    results, lines = [], []
    for out in OUTCOMES:
        res = []
        for feat in feats:
            pairs = [(r[feat], r[out]) for r in rows if r[feat] is not None and r[out] is not None]
            if len(pairs) < 8:
                continue
            x, y = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
            rho = spearman(x, y)
            if not math.isfinite(rho):
                continue
            null = np.array([spearman(x, rng.permutation(y)) for _ in range(args.draws)])
            p = (np.sum(np.abs(null) >= abs(rho) - 1e-12) + 1) / (args.draws + 1)
            res.append({"outcome": out, "variable": feat, "n": len(pairs), "spearman": rho, "p": p})
        for r, q in zip(res, bh([r["p"] for r in res])):
            r["q_bh"] = q
        res.sort(key=lambda r: r["p"])
        results += res
        lines.append(f"\n== {out} ==  (variable, Spearman rho, permutation p, BH q)")
        for r in res[:10]:
            lines.append(f"   {r['variable']:26s} {r['spearman']:+.2f}  p={r['p']:.3f}  q={r['q_bh']:.2f}")
    with open(OUT / "correlates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        for r in results:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with open(OUT / "correlates_data.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = "Top 10 variables per outcome, 19 mines, 0-5 km, 2016-2025\n" + "\n".join(lines)
    (OUT / "correlates_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
