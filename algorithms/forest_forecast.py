"""Predicted Hansen forest loss in rings around a mine (optional add-on to Mine Detection).

The model is the ridge regression trained in research/coal_offsite/forecast.py on 19 coal-mine clusters and
73 matched controls (Chhattisgarh, Jharkhand, Odisha), exported to algorithms/data/forest_loss_forecast.json.
For the selected location this module:
  1. finds the mine footprint: Tang & Werner mapped mine polygons that intersect the analysis circle; failing
     that, the mine pixels detected in this analysis; failing that, the analysis circle itself;
  2. builds rings 0-1, 1-2, 2-5 and 5-10 km around it, with mapped mining land removed (as in training);
  3. measures Hansen forest (tree cover >= 10 % in 2000) and yearly Hansen loss in each ring;
  4. applies the model to predict the loss over the next 1, 3 or 5 years.
The prediction is a screening estimate: in back-testing it got total loss roughly right at 3-5 years but
could not reliably tell which individual places would lose forest.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import ee

MODEL_PATH = Path(__file__).resolve().parent / "data" / "forest_loss_forecast.json"
TW = "projects/sat-io/open-datasets/global-mining/global_mining_footprints"
HANSEN_TRANSFORM = [0.00025, 0, 0, 0, -0.00025, 0]
RING_LABELS = {"R1": "0-1 km", "R2": "1-2 km", "R3": "2-5 km", "R4": "5-10 km"}
NEAR = {"R1", "R2", "R3"}
# Fixed bins (hectares of predicted loss in a ring) so colours mean the same thing at every site.
BINS = [(0.0, 0.5, "#fff3b0", "< 0.5 ha"), (0.5, 2.0, "#fdd17a", "0.5 - 2 ha"), (2.0, 5.0, "#f99a4b", "2 - 5 ha"),
        (5.0, 20.0, "#e4572e", "5 - 20 ha"), (20.0, float("inf"), "#a1171e", "> 20 ha")]
NO_FOREST_COLOR = "#bdbdbd"
FILL_OPACITY = 0.35
HORIZONS = (1, 3, 5)


@lru_cache(maxsize=1)
def load_model() -> dict:
    return json.loads(MODEL_PATH.read_text())


# ---------------------------------------------------------------- pure functions (unit-tested offline)

def forest_starts(f2000_ha: float, loss_by_year: dict[int, float], first: int, last: int) -> dict[int, float]:
    """Forest at 1 January of each year: 2000 forest minus Hansen loss in earlier years."""
    out, acc = {}, float(f2000_ha)
    for year in range(first, last + 2):
        out[year] = max(acc, 0.0)
        acc -= loss_by_year.get(year, 0.0)
    return out


def loss_rate(loss_by_year: dict[int, float], fstart: dict[int, float], a: int, b: int) -> float | None:
    base = fstart.get(a, 0.0)
    if base <= 0:
        return None
    return 100 * sum(loss_by_year.get(y, 0.0) for y in range(a, b + 1)) / base


def ring_features(ring_id: str, f2000_ha: float, loss_by_year: dict[int, float], model: dict) -> list[float] | None:
    """Same feature vector as research/coal_offsite/forecast.py (origin = model last_year, is_mine = 1)."""
    first, last = model["first_year"], model["last_year"]
    fstart = forest_starts(f2000_ha, loss_by_year, first, last)
    rates = [loss_rate(loss_by_year, fstart, last - k + 1, last) for k in (1, 3, 5, 10)]
    if any(r is None for r in rates):
        return None
    zones = ["R1", "R2", "R3", "R4"]
    return rates + [1.0] + [1.0 if ring_id == z else 0.0 for z in zones] + [1.0 if ring_id in NEAR else 0.0,
                                                                          math.log1p(fstart[last + 1])]


def predict_pct(features: list[float], horizon: int, model: dict) -> float:
    m = model["models"][str(horizon)]
    z = [(x - mu) / (sd or 1.0) for x, mu, sd in zip(features, m["mu"], m["sd"])]
    return max(0.0, m["beta"][0] + sum(b * v for b, v in zip(m["beta"][1:], z)))


def colour_for(loss_ha: float | None) -> tuple[str, str]:
    if loss_ha is None:
        return NO_FOREST_COLOR, "No forest in ring"
    for low, high, colour, label in BINS:
        if low <= loss_ha < high:
            return colour, label
    return BINS[-1][2], BINS[-1][3]


def legend(horizon_label: str) -> dict:
    return {"title": f"Predicted Hansen forest loss, {horizon_label}",
            "items": [{"label": label, "color": colour} for _, _, colour, label in BINS] + [{"label": "No forest in ring", "color": NO_FOREST_COLOR}],
            "description": "Translucent rings: 0-1, 1-2, 2-5 and 5-10 km from the mine footprint. Screening estimate, not a measurement."}


def summarise_rings(stats: list[dict], horizon: int, model: dict) -> list[dict]:
    """stats: [{'id', 'f2000_ha', 'loss': {year: ha}, 'area_ha', 'excluded_ha'}] -> table rows with predictions."""
    last = model["last_year"]
    rows = []
    for s in stats:
        fstart = forest_starts(s["f2000_ha"], s["loss"], model["first_year"], last)
        forest_now = fstart[last + 1]
        feats = ring_features(s["id"], s["f2000_ha"], s["loss"], model)
        pct = predict_pct(feats, horizon, model) if feats is not None and forest_now > 0 else None
        ha = None if pct is None else pct / 100 * forest_now
        colour, bin_label = colour_for(ha)
        rows.append({
            "id": s["id"], "ring": RING_LABELS[s["id"]], "ring_area_ha": s.get("area_ha"), "excluded_mining_ha": s.get("excluded_ha"),
            "forest_ha": forest_now, "observed_loss_last5_ha": sum(s["loss"].get(y, 0.0) for y in range(last - 4, last + 1)),
            "observed_loss_last5_pct": loss_rate(s["loss"], fstart, last - 4, last),
            "predicted_loss_ha": ha, "predicted_loss_pct": pct, "color": colour, "bin": bin_label,
        })
    return rows


# ---------------------------------------------------------------- Earth Engine part

def _ring(env: ee.Geometry, inner_m: float, outer_m: float) -> ee.Geometry:
    outer = env.buffer(outer_m, 30)
    inner = env if inner_m == 0 else env.buffer(inner_m, 30)
    return outer.difference(inner, 30)


def _footprint(aoi: ee.Geometry, mine_image: ee.Image | None) -> tuple[ee.Geometry, str]:
    tw = ee.FeatureCollection(TW).filterBounds(aoi)
    if tw.size().getInfo() > 0:
        return tw.geometry(10).convexHull(10), "Tang & Werner mapped mine polygons intersecting the analysis area"
    if mine_image is not None:
        vectors = mine_image.selfMask().reduceToVectors(geometry=aoi, scale=20, geometryType="polygon",
                                                       eightConnected=True, maxPixels=1e9, bestEffort=True)
        if vectors.size().getInfo() > 0:
            return vectors.geometry(10).convexHull(10), "mine pixels detected in this analysis"
    return aoi, "the analysis circle (no mapped or detected mine footprint was found)"


def _feature_list(obj) -> list[dict]:
    """Accept either a list of features or a FeatureCollection dict from getInfo()."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("features"), list):
        return obj["features"]
    raise ValueError(f"Unexpected Earth Engine response format: {type(obj).__name__} with keys {list(obj)[:5] if isinstance(obj, dict) else ''}")


def run_forest_forecast(latitude: float, longitude: float, aoi: ee.Geometry, mine_image: ee.Image | None,
                        horizon: int) -> dict:
    model = load_model()
    if str(horizon) not in model["models"]:
        raise ValueError(f"Unsupported horizon {horizon}; choose one of {sorted(model['models'])} years.")
    first, last = model["first_year"], model["last_year"]
    env, source = _footprint(aoi, mine_image)
    hansen = ee.Image(model["hansen_asset"])
    lossyear = hansen.select("lossyear").unmask(0)
    forest = hansen.select("treecover2000").gte(model["forest_tc"]).And(hansen.select("datamask").eq(1))
    area = ee.Image.pixelArea().divide(1e4)
    region = env.buffer(10_500, 100)
    mining = ee.Image(0).byte().paint(ee.FeatureCollection(TW).filterBounds(region), 1).paint(ee.FeatureCollection([ee.Feature(env)]), 1)
    bands = [area.rename("area_ha"), area.multiply(forest).rename("f2000_ha")]
    bands += [area.multiply(forest.And(lossyear.eq(y - 2000))).rename(f"hl_{y}") for y in range(first, last + 1)]
    stack = ee.Image.cat(bands).updateMask(mining.Not()).addBands(area.multiply(mining).rename("excluded_ha"))
    rings_fc = ee.FeatureCollection([
        ee.Feature(_ring(env, r["inner_m"], r["outer_m"]), {"id": r["id"]}) for r in model["rings"]
    ])
    reduced = stack.reduceRegions(rings_fc, ee.Reducer.sum(), crs="EPSG:4326", crsTransform=HANSEN_TRANSFORM, tileScale=4)
    shapes = rings_fc.map(lambda f: f.setGeometry(f.geometry().simplify(25)))
    # Lists of features (not FeatureCollections) nested in one dictionary: one round trip, predictable format.
    info = ee.Dictionary({
        "stats": reduced.map(lambda f: ee.Feature(None, f.toDictionary())).toList(10),
        "shapes": shapes.toList(10), "footprint": env.simplify(25), "footprint_ha": env.area(10).divide(1e4),
    }).getInfo()
    stats = []
    for f in _feature_list(info.get("stats")):
        p = f["properties"]
        stats.append({"id": p["id"], "area_ha": p.get("area_ha") or 0.0, "excluded_ha": p.get("excluded_ha") or 0.0,
                      "f2000_ha": p.get("f2000_ha") or 0.0,
                      "loss": {y: p.get(f"hl_{y}") or 0.0 for y in range(first, last + 1)}})
    order = {r["id"]: i for i, r in enumerate(model["rings"])}
    stats.sort(key=lambda s: order[s["id"]])
    rows = summarise_rings(stats, horizon, model)
    geometry = {f["properties"]["id"]: f.get("geometry") for f in _feature_list(info.get("shapes"))}
    for row in rows:
        row["geometry"] = geometry.get(row["id"])
    years = f"{last + 1}" if horizon == 1 else f"{last + 1}-{last + horizon}"
    bt = model["models"][str(horizon)].get("backtest", {})
    total = sum(r["predicted_loss_ha"] or 0.0 for r in rows)
    return {
        "status": "ok", "horizon_years": horizon, "years": years, "footprint_source": source,
        "footprint_ha": info["footprint_ha"], "footprint_geometry": info["footprint"],
        "rings": rows, "total_predicted_ha": total, "legend": legend(years),
        "model": {"trained_on": "19 coal-mine clusters and 73 matched controls (Chhattisgarh, Jharkhand, Odisha)",
                  "hansen": model["hansen_asset"], "forest_definition": f"Hansen tree cover >= {model['forest_tc']} % in 2000",
                  "backtest_r2": bt.get("r2_model"), "backtest_actual_ha": bt.get("actual_total_ha"),
                  "backtest_predicted_ha": bt.get("predicted_total_ha"), "skill_vs_long_run": bt.get("skill_vs_long_run")},
        "caveat": ("Screening estimate from a model trained on past Hansen loss around coal mines in central-east India. "
                   "In back-testing it estimated total loss across many sites reasonably at 3-5 years but could not "
                   "reliably predict loss at an individual site, so treat ring values as an order of magnitude, not a forecast "
                   "of what will happen here. Hansen records stand-replacing tree-cover loss, not degradation."),
        "datasets": [{"name": "Hansen Global Forest Change", "id": model["hansen_asset"], "version_or_period": f"loss {first}-{last}", "role": "forest-loss history and prediction inputs"},
                     {"name": "Global mining footprints (Tang & Werner 2023)", "id": TW, "version_or_period": "~2019 imagery", "role": "mine footprint and mining-land exclusion"}],
    }


def failed(horizon: int, exc: Exception) -> dict:
    return {"status": "error", "horizon_years": horizon, "error": f"{type(exc).__name__}: {exc}", "rings": []}
