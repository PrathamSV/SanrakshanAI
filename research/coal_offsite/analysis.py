#!/usr/bin/env python3
"""Stronger inference on the existing extraction (no Earth Engine calls).

Reads outputs/forest_loss_by_zone.csv and outputs/mines_selected.csv and writes:

  analysis_rings.csv        pooled loss rates, rate ratio and excess by ring, with mine-cluster
                            bootstrap intervals and randomization-inference p-values
  analysis_dose.csv         per-mine excess loss within 0-5 km vs new mine footprint (dose-response)
  analysis_summary.txt      the same results in plain text

Why these choices:
- Pooled rates (total loss / total forest across mines) instead of averaging each mine's rate, so mines
  with a few hectares of forest cannot dominate.
- Randomization inference: if mines had no effect, the mine would be exchangeable with its own matched
  controls. Re-drawing which unit is "the mine" thousands of times gives an exact null distribution
  that respects the matched design and needs no distributional assumptions.
- Mine-cluster bootstrap for intervals, because rings of the same mine are not independent.
- Dose-response: if mines cause offsite loss, mines that expanded more should cause more of it.

Usage:  python research/coal_offsite/analysis.py [--draws 5000]
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
RINGS = ["R1", "R2", "R3", "R4"]
ZONES = ["D"] + RINGS
NEAR = ["R1", "R2", "R3"]  # 0-5 km
WINDOWS = {"2016-2025": range(2016, 2026), "2001-2025": range(2001, 2026), "2006-2015 (pre)": range(2006, 2016)}
LABEL = {"D": "inside mine", "R1": "0-1 km", "R2": "1-2 km", "R3": "2-5 km", "R4": "5-10 km", "NEAR": "0-5 km combined"}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def forest_start(r, year):
    return f(r["f2000_ha"]) - sum(f(r.get(f"hl_{y}")) for y in range(2001, year))


def load(metric: str, years) -> dict:
    """{mine_id: {"mine": {zone: (loss, forest)}, "controls": [{zone: (loss, forest)}, ...], "weights": [...]}}"""
    rows = list(csv.DictReader(open(OUT / "forest_loss_by_zone.csv")))
    units = defaultdict(dict)
    meta = {}
    for r in rows:
        if metric != "hl" and min(years) < 2016:
            return {}
        loss = sum(f(r.get(f"{metric}_{y}")) for y in years)
        units[(r["mine_id"], r["unit_id"])][r["zone"]] = (loss, max(forest_start(r, min(years)), 0.0))
        meta[(r["mine_id"], r["unit_id"])] = (r["role"], f(r["weight"]))
    data = defaultdict(lambda: {"mine": None, "controls": [], "weights": []})
    for (mid, uid), zones in units.items():
        role, w = meta[(mid, uid)]
        if role == "mine":
            data[mid]["mine"] = zones
        else:
            data[mid]["controls"].append(zones)
            data[mid]["weights"].append(w)
    return {k: v for k, v in data.items() if v["mine"] is not None and v["controls"]}


def zone_vals(zones: dict, zone: str):
    if zone == "NEAR":
        return sum(zones[z][0] for z in NEAR), sum(zones[z][1] for z in NEAR)
    return zones[zone]


def pooled(data: dict, zone: str, mines=None, treated_idx=None, weighted=False):
    """Pooled loss rate (%) for mines and for their controls. treated_idx[m] picks which unit plays 'mine'."""
    ml = mf = cl = cf = 0.0
    for m in (mines if mines is not None else data):
        d = data[m]
        units = [d["mine"]] + d["controls"]
        wts = [None] + d["weights"]
        t = 0 if treated_idx is None else treated_idx[m]
        l, fo = zone_vals(units[t], zone)
        ml += l
        mf += fo
        others = [i for i in range(len(units)) if i != t]
        if weighted and treated_idx is None:
            w = np.array([wts[i] for i in others], float)
            w = w / w.sum() if w.sum() > 0 else np.full(len(others), 1 / len(others))
        else:
            w = np.full(len(others), 1 / len(others))
        cl += sum(wi * zone_vals(units[i], zone)[0] for wi, i in zip(w, others))
        cf += sum(wi * zone_vals(units[i], zone)[1] for wi, i in zip(w, others))
    mr = 100 * ml / mf if mf else float("nan")
    cr = 100 * cl / cf if cf else float("nan")
    return mr, cr, ml, mf, cl, cf


def ring_table(data: dict, draws: int, rng: np.random.Generator, metric: str, window: str):
    mines = sorted(data)
    out = []
    for zone in ZONES + ["NEAR"]:
        mr, cr, ml, mf, cl, cf = pooled(data, zone, weighted=True)
        diff = mr - cr
        rr = mr / cr if cr > 0 else float("inf")
        # Mine-cluster bootstrap
        bd, br = [], []
        for _ in range(draws):
            s = list(rng.choice(mines, size=len(mines), replace=True))
            a, b, *_ = pooled(data, zone, mines=s, weighted=True)
            bd.append(a - b)
            br.append(a / b if b > 0 else np.nan)
        bd, br = np.array(bd), np.array(br)
        # Randomization inference: re-draw which unit is 'the mine' within each matched set (equal weights)
        obs_eq = pooled(data, zone)[0] - pooled(data, zone)[1]
        null = []
        for _ in range(draws):
            idx = {m: int(rng.integers(0, 1 + len(data[m]["controls"]))) for m in mines}
            a, b, *_ = pooled(data, zone, treated_idx=idx)
            null.append(a - b)
        null = np.array(null)
        p = (np.sum(null >= obs_eq - 1e-12) + 1) / (len(null) + 1)
        n_pos = sum(1 for m in mines if _rate(data[m]["mine"], zone) > _ctrl_rate(data[m], zone) + 1e-12)
        n_neg = sum(1 for m in mines if _rate(data[m]["mine"], zone) < _ctrl_rate(data[m], zone) - 1e-12)
        out.append({
            "metric": metric, "window": window, "zone": zone, "label": LABEL[zone], "n_mines": len(mines),
            "mine_forest_ha": round(mf, 1), "mine_loss_ha": round(ml, 2), "mine_loss_pct": mr, "control_loss_pct": cr,
            "excess_pp": diff, "excess_ci_lo": np.nanpercentile(bd, 2.5), "excess_ci_hi": np.nanpercentile(bd, 97.5),
            "rate_ratio": rr, "rr_ci_lo": np.nanpercentile(br, 2.5), "rr_ci_hi": np.nanpercentile(br, 97.5),
            "excess_ha": diff / 100 * mf, "p_randomization": p, "mines_higher": n_pos, "mines_lower": n_neg,
        })
    return out


def _rate(zones, zone):
    l, fo = zone_vals(zones, zone)
    return l / fo if fo else 0.0


def _ctrl_rate(d, zone):
    ls = [zone_vals(c, zone) for c in d["controls"]]
    l, fo = sum(x[0] for x in ls), sum(x[1] for x in ls)
    return l / fo if fo else 0.0


def trend_test(data: dict, draws: int, rng: np.random.Generator):
    """Does the excess fall with distance? Statistic: excess(0-2 km) - excess(5-10 km), pooled, equal weights."""
    def stat(idx=None):
        near = pooled_near(data, idx, ["R1", "R2"])
        far = pooled_near(data, idx, ["R4"])
        return near - far

    obs = stat()
    mines = sorted(data)
    null = []
    for _ in range(draws):
        idx = {m: int(rng.integers(0, 1 + len(data[m]["controls"]))) for m in mines}
        null.append(stat(idx))
    null = np.array(null)
    return obs, (np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)


def pooled_near(data, idx, zones):
    ml = mf = cl = cf = 0.0
    for m, d in data.items():
        units = [d["mine"]] + d["controls"]
        t = 0 if idx is None else idx[m]
        for z in zones:
            ml += units[t][z][0]
            mf += units[t][z][1]
            others = [u for i, u in enumerate(units) if i != t]
            cl += sum(u[z][0] for u in others) / len(others)
            cf += sum(u[z][1] for u in others) / len(others)
    return 100 * ml / mf - 100 * cl / cf if mf and cf else float("nan")


def dose_response(data: dict, draws: int, rng: np.random.Generator):
    mines = {r["mine_id"]: r for r in csv.DictReader(open(OUT / "mines_selected.csv"))}
    rows = []
    for m, d in data.items():
        ml, mf = zone_vals(d["mine"], "NEAR")
        cr = _ctrl_rate(d, "NEAR")
        excess = ml - cr * mf  # ha of loss beyond what the controls' rate predicts
        rows.append({"mine_id": m, "district": mines[m]["district"], "new_footprint_ha": f(mines[m]["op_change_ha"]),
                     "forest_0_5km_ha": mf, "mine_loss_ha": ml, "expected_from_controls_ha": cr * mf, "excess_ha": excess})
    x = np.array([r["new_footprint_ha"] for r in rows])
    y = np.array([r["excess_ha"] for r in rows])
    slope = float((x @ y) / (x @ x))  # ha of excess offsite loss per ha of new footprint (through origin)
    boots = []
    for _ in range(draws):
        i = rng.integers(0, len(x), len(x))
        if (x[i] @ x[i]) > 0:
            boots.append((x[i] @ y[i]) / (x[i] @ x[i]))
    rho = _spearman(x, y)
    null = [_spearman(x, rng.permutation(y)) for _ in range(draws)]
    p = (np.sum(np.array(null) >= rho - 1e-12) + 1) / (len(null) + 1)
    return rows, {"slope_ha_per_ha": slope, "slope_ci": (np.percentile(boots, 2.5), np.percentile(boots, 97.5)),
                  "spearman": rho, "p_one_sided": p, "total_excess_ha": float(y.sum()), "total_new_footprint_ha": float(x.sum())}


def _spearman(x, y):
    rx, ry = _rank(x), _rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _rank(v):
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(len(v))
    for val in np.unique(v):  # average ties
        idx = np.where(v == val)[0]
        ranks[idx] = ranks[idx].mean()
    return ranks


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()
    rng = np.random.default_rng(2016)
    lines, table = [], []
    for metric, windows in (("hl", list(WINDOWS)), ("nd", ["2016-2025"])):
        for window in windows:
            data = load(metric, WINDOWS[window])
            if not data:
                continue
            rows = ring_table(data, args.draws, rng, metric, window)
            table += rows
            lines.append(f"\n== {'Hansen' if metric == 'hl' else 'NDVI-drop'} loss, {window}, {rows[0]['n_mines']} mines ==")
            lines.append(f"{'zone':16s} {'mine %':>7s} {'ctrl %':>7s} {'excess pp [95% CI]':>26s} {'ratio [95% CI]':>22s} {'p':>7s} {'higher/lower':>12s}")
            for r in rows:
                lines.append(f"{r['label']:16s} {r['mine_loss_pct']:7.3f} {r['control_loss_pct']:7.3f} "
                             f"{r['excess_pp']:+7.3f} [{r['excess_ci_lo']:+6.3f},{r['excess_ci_hi']:+6.3f}] "
                             f"{r['rate_ratio']:6.2f} [{r['rr_ci_lo']:5.2f},{r['rr_ci_hi']:6.2f}] {r['p_randomization']:7.4f} "
                             f"{r['mines_higher']:>5d}/{r['mines_lower']:<5d}")
            if metric == "hl" and window == "2016-2025":
                obs, p = trend_test(data, args.draws, rng)
                lines.append(f"distance trend: excess(0-2 km) - excess(5-10 km) = {obs:+.3f} pp, randomization p = {p:.4f}")
                dose_rows, dose = dose_response(data, args.draws, rng)
                write(OUT / "analysis_dose.csv", dose_rows)
                lines.append(f"dose-response (0-5 km excess vs new footprint): {dose['slope_ha_per_ha']:.4f} ha per ha "
                             f"[{dose['slope_ci'][0]:.4f}, {dose['slope_ci'][1]:.4f}], Spearman {dose['spearman']:.2f}, "
                             f"one-sided p = {dose['p_one_sided']:.4f}; total excess {dose['total_excess_ha']:.1f} ha "
                             f"vs {dose['total_new_footprint_ha']:.0f} ha new footprint")
    write(OUT / "analysis_rings.csv", table)
    text = "\n".join(lines)
    (OUT / "analysis_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
