#!/usr/bin/env python3
"""Forecast forest loss over the next x years from past loss (Hansen and NDVI-drop).

Data: every mine and control (92 units) x zone (inside, 0-1, 1-2, 2-5, 5-10 km) x year, from
outputs/forest_loss_by_zone.csv. One training row per series x forecast origin T:

  features (known at the end of year T)
    Hansen loss rate in year T, T-2..T, T-4..T, T-9..T      (% of forest at the start of each window)
    NDVI-drop loss rate in T-2..T and in T                   (NDVI target only; NDVI starts in 2016)
    is_mine, zone, is_mine x within-5-km, log forest area
  target
    loss rate over T+1..T+x (% of forest at the start of T+1)

Model: weighted ridge regression (weight = forest area, so a zone with a few hectares cannot dominate),
predictions floored at 0.

Honest test (rolling origin, no peeking): for each of the last test origins T, the model is trained only
on origins whose target window had finished by T, then predicts T+1..T+x. Scored against two simple rules:
  persistence  = the same rate as the last x years
  long-run     = the 10-year (Hansen) / all-available (NDVI) average rate, scaled to x years
Skill = 1 - error(model) / error(rule): above 0 means the model beats that rule.

Finally the model is refitted on everything observed and run from 2025 to forecast 2026..2025+x for every
mine (and its controls, so a forecast excess is reported too).

Usage: python research/coal_offsite/forecast.py [--horizons 1 3 5] [--test-origins 5] [--export]
--export writes the fitted Hansen models to algorithms/data/forest_loss_forecast.json for the Streamlit app.
Writes outputs/forecast_backtest.csv, outputs/forecast_next.csv, outputs/forecast_summary.txt
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
ZONES = ["D", "R1", "R2", "R3", "R4"]
NEAR = {"R1", "R2", "R3"}
FIRST, LAST = 2001, 2025
NDVI_FIRST = 2016
RIDGE = 1e-2


def g(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def load():
    series = []
    for r in csv.DictReader(open(OUT / "forest_loss_by_zone.csv")):
        hl = {y: g(r.get(f"hl_{y}")) for y in range(FIRST, LAST + 1)}
        nd = {y: g(r.get(f"nd_{y}")) for y in range(NDVI_FIRST, LAST + 1)}
        f2000 = g(r["f2000_ha"])
        fstart = {}
        acc = f2000
        for y in range(FIRST, LAST + 2):
            fstart[y] = max(acc, 0.0)
            acc -= hl.get(y, 0.0)
        series.append({"mine_id": r["mine_id"], "unit_id": r["unit_id"], "role": r["role"], "zone": r["zone"],
                       "weight": g(r["weight"]) or 1.0, "hl": hl, "nd": nd, "fstart": fstart})
    return series


def rate(s, metric, a, b):
    """% of forest at the start of year a lost during a..b."""
    base = s["fstart"].get(a, 0.0)
    if base <= 0:
        return None
    return 100 * sum(s[metric].get(y, 0.0) for y in range(a, b + 1)) / base


def features(s, T, metric):
    h = [rate(s, "hl", T - k + 1, T) for k in (1, 3, 5, 10)]
    if any(v is None for v in h) or T - 9 < FIRST:
        return None
    x = h[:]
    if metric == "nd":
        n = [rate(s, "nd", T, T), rate(s, "nd", T - 2, T)]
        if T - 2 < NDVI_FIRST or any(v is None for v in n):
            return None
        x += n
    is_mine = 1.0 if s["role"] == "mine" else 0.0
    x += [is_mine] + [1.0 if s["zone"] == z else 0.0 for z in ZONES[1:]]
    x += [is_mine * (1.0 if s["zone"] in NEAR else 0.0), math.log1p(s["fstart"][T + 1])]
    return x


def baselines(s, T, x, metric):
    persist = rate(s, metric, T - x + 1, T) if T - x + 1 >= (FIRST if metric == "hl" else NDVI_FIRST) else None
    if metric == "hl":
        long_run = rate(s, "hl", T - 9, T)
        long_run = None if long_run is None else long_run * x / 10
    else:
        n = T - NDVI_FIRST + 1
        lr = rate(s, "nd", NDVI_FIRST, T)
        long_run = None if lr is None else lr * x / n
    return persist, long_run


def rows_for(series, metric, x, origins):
    out = []
    for s in series:
        for T in origins:
            if T + x > LAST:
                continue
            feat = features(s, T, metric)
            if feat is None:
                continue
            tgt = rate(s, metric, T + 1, T + x)
            w = s["fstart"][T + 1]
            if tgt is None or w <= 0:
                continue
            p, lr = baselines(s, T, x, metric)
            out.append({"s": s, "T": T, "x": feat, "y": tgt, "w": w, "persist": p, "long_run": lr})
    return out


def fit(rows):
    X = np.array([r["x"] for r in rows])
    X = np.column_stack([np.ones(len(X)), X])
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    w = w / w.mean()
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0)
    sd[sd == 0] = 1
    Xs = X.copy()
    Xs[:, 1:] = (X[:, 1:] - mu) / sd
    A = Xs.T @ (Xs * w[:, None]) + RIDGE * len(y) * np.diag([0] + [1] * (Xs.shape[1] - 1))
    beta = np.linalg.solve(A, Xs.T @ (w * y))
    return beta, mu, sd


def predict(model, feats):
    beta, mu, sd = model
    X = np.array(feats)
    Xs = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    return np.maximum(Xs @ beta, 0.0)


def wr2(y, yhat, w):
    return 1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2)


def backtest(series, metric, x, n_test):
    first_origin = max(FIRST + 9, NDVI_FIRST + 2) if metric == "nd" else FIRST + 9
    all_origins = list(range(first_origin, LAST - x + 1))
    test_origins = all_origins[-n_test:]
    preds = []
    for T in test_origins:
        train = rows_for(series, metric, x, [t for t in all_origins if t + x <= T])
        if len(train) < 30:
            continue
        model = fit(train)
        test = rows_for(series, metric, x, [T])
        for r, p in zip(test, predict(model, [r["x"] for r in test])):
            preds.append({**r, "pred": float(p), "n_train_origins": len({t["T"] for t in train})})
    return preds


def score(preds):
    keep = [p for p in preds if p["persist"] is not None and p["long_run"] is not None]
    if not keep:
        return None
    y = np.array([p["y"] for p in keep])
    w = np.array([p["w"] for p in keep])
    out = {"n": len(keep), "origins": sorted({p["T"] for p in keep})}
    for name, key in (("model", "pred"), ("persistence", "persist"), ("long_run", "long_run")):
        yh = np.array([p[key] for p in keep])
        out[f"mae_ha_{name}"] = float(np.sum(np.abs(y - yh) * w / 100) / len({p['T'] for p in keep}))
        out[f"r2_{name}"] = float(wr2(y, yh, w))
    out["skill_vs_persistence"] = 1 - out["mae_ha_model"] / out["mae_ha_persistence"]
    out["skill_vs_long_run"] = 1 - out["mae_ha_model"] / out["mae_ha_long_run"]
    # total hectares actually lost vs predicted, summed over all zones and test origins
    out["actual_total_ha"] = float(np.sum(y * w / 100))
    out["predicted_total_ha"] = float(np.sum(np.array([p["pred"] for p in keep]) * w / 100))
    return out


def forecast_from_last(series, metric, x):
    first_origin = max(FIRST + 9, NDVI_FIRST + 2) if metric == "nd" else FIRST + 9
    train = rows_for(series, metric, x, list(range(first_origin, LAST - x + 1)))
    if len(train) < 30:
        return []
    model = fit(train)
    T = LAST
    out = []
    for s in series:
        feat = features(s, T, metric) if T + 1 in s["fstart"] else None
        if feat is None:
            continue
        p = float(predict(model, [feat])[0])
        out.append({"metric": metric, "horizon_years": x, "years": f"{T + 1}-{T + x}", "mine_id": s["mine_id"],
                    "unit_id": s["unit_id"], "role": s["role"], "zone": s["zone"], "weight": s["weight"],
                    "forest_ha": s["fstart"][T + 1], "pred_loss_pct": p, "pred_loss_ha": p / 100 * s["fstart"][T + 1]})
    return out


FEATURE_NAMES = ["hansen_rate_1y", "hansen_rate_3y", "hansen_rate_5y", "hansen_rate_10y", "is_mine",
                 "zone_R1", "zone_R2", "zone_R3", "zone_R4", "is_mine_within_5km", "log1p_forest_ha"]


def export_models(series, horizons, backtests, path):
    """Fitted Hansen models (all observed origins) as plain JSON for the app."""
    import json
    from datetime import datetime, timezone
    models = {}
    for x in horizons:
        train = rows_for(series, "hl", x, list(range(FIRST + 9, LAST - x + 1)))
        beta, mu, sd = fit(train)
        bt = backtests.get(x, {})
        models[str(x)] = {
            "beta": [float(v) for v in beta], "mu": [float(v) for v in mu], "sd": [float(v) for v in sd],
            "n_train_rows": len(train), "train_origins": f"{FIRST + 9}-{LAST - x}",
            "backtest": {k: bt.get(k) for k in ("r2_model", "skill_vs_persistence", "skill_vs_long_run",
                                                  "actual_total_ha", "predicted_total_ha", "n")},
        }
    payload = {
        "description": "Ridge regression forecasting Hansen forest loss (% of forest) over the next x years per ring "
                       "around a mine, from past Hansen loss. Trained on 19 coal-mine clusters and 73 matched controls "
                       "in Chhattisgarh, Jharkhand and Odisha (research/coal_offsite).",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hansen_asset": "UMD/hansen/global_forest_change_2025_v1_13", "forest_tc": 10,
        "first_year": FIRST, "last_year": LAST, "features": FEATURE_NAMES,
        "rings": [{"id": "R1", "inner_m": 0, "outer_m": 1000}, {"id": "R2", "inner_m": 1000, "outer_m": 2000},
                  {"id": "R3", "inner_m": 2000, "outer_m": 5000}, {"id": "R4", "inner_m": 5000, "outer_m": 10000}],
        "models": models,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))
    print(f"exported model to {path}")


def mine_excess(fc):
    """Per mine and zone: forecast for the mine vs weighted forecast of its controls."""
    by = defaultdict(lambda: {"m": None, "c": []})
    for r in fc:
        by[(r["metric"], r["horizon_years"], r["mine_id"], r["zone"])]["m" if r["role"] == "mine" else "c"] = (
            r if r["role"] == "mine" else by[(r["metric"], r["horizon_years"], r["mine_id"], r["zone"])]["c"] + [r])
    rows = []
    for (metric, x, mid, zone), d in sorted(by.items()):
        if d["m"] is None or not d["c"]:
            continue
        wsum = sum(c["weight"] for c in d["c"]) or 1
        crate = sum(c["weight"] * c["pred_loss_pct"] for c in d["c"]) / wsum
        rows.append({"metric": metric, "horizon_years": x, "mine_id": mid, "zone": zone,
                     "forest_ha": d["m"]["forest_ha"], "mine_pred_pct": d["m"]["pred_loss_pct"],
                     "controls_pred_pct": crate, "pred_excess_pp": d["m"]["pred_loss_pct"] - crate,
                     "mine_pred_ha": d["m"]["pred_loss_ha"]})
    return rows


def write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--test-origins", type=int, default=5)
    ap.add_argument("--export", action="store_true", help="write the Hansen models for the Streamlit app")
    args = ap.parse_args()
    series = load()
    lines, bt_rows, fc_all = [], [], []
    hansen_bt = {}
    for metric, name in (("hl", "Hansen"), ("nd", "NDVI-drop")):
        for x in args.horizons:
            preds = backtest(series, metric, x, args.test_origins)
            sc = score(preds)
            if sc is None:
                lines.append(f"{name}, next {x} yr: not enough history to back-test")
                continue
            bt_rows.append({"metric": metric, "horizon_years": x, **{k: (str(v) if k == "origins" else v) for k, v in sc.items()}})
            if metric == "hl":
                hansen_bt[x] = sc
            lines.append(
                f"{name}, next {x} yr (test origins {sc['origins'][0]}-{sc['origins'][-1]}, {sc['n']} zone-forecasts): "
                f"R2 model {sc['r2_model']:+.2f} | persistence {sc['r2_persistence']:+.2f} | long-run {sc['r2_long_run']:+.2f}; "
                f"skill vs persistence {sc['skill_vs_persistence']:+.0%}, vs long-run {sc['skill_vs_long_run']:+.0%}; "
                f"total lost {sc['actual_total_ha']:.0f} ha, predicted {sc['predicted_total_ha']:.0f} ha")
            fc_all += forecast_from_last(series, metric, x)
    ex = mine_excess(fc_all)
    write(OUT / "forecast_backtest.csv", bt_rows)
    write(OUT / "forecast_next.csv", ex)
    write(OUT / "forecast_next_all_units.csv", fc_all)
    lines.append("\nForecast from 2025, mines' 0-5 km rings combined (forest-weighted), mine vs its controls:")
    for metric in ("hl", "nd"):
        for x in args.horizons:
            sel = [r for r in ex if r["metric"] == metric and r["horizon_years"] == x and r["zone"] in NEAR]
            if not sel:
                continue
            fw = sum(r["forest_ha"] for r in sel)
            m = sum(r["mine_pred_pct"] * r["forest_ha"] for r in sel) / fw
            c = sum(r["controls_pred_pct"] * r["forest_ha"] for r in sel) / fw
            ha = sum(r["mine_pred_ha"] for r in sel)
            lines.append(f"  {'Hansen' if metric == 'hl' else 'NDVI'} {2026}-{2025 + x}: mines {m:.2f}% of forest "
                         f"({ha:.0f} ha across 19 mines), controls {c:.2f}%, excess {m - c:+.2f} pp")
    text = "\n".join(lines)
    (OUT / "forecast_summary.txt").write_text(text + "\n")
    print(text)
    if args.export:
        export_models(series, args.horizons, hansen_bt,
                      Path(__file__).resolve().parents[2] / "algorithms" / "data" / "forest_loss_forecast.json")


if __name__ == "__main__":
    main()
