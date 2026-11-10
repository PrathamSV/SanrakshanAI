"""Offline tests for the forest-loss prediction add-on (no Earth Engine calls)."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms import forest_forecast as FF  # noqa: E402
from map_ui import build_map  # noqa: E402
from report import build_report_pdf  # noqa: E402

spec = importlib.util.spec_from_file_location("coal_forecast", ROOT / "research" / "coal_offsite" / "forecast.py")
RF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RF)

MODEL = FF.load_model()


def toy_loss(scale: float) -> dict:
    return {y: scale * (1 + (y % 3)) for y in range(MODEL["first_year"], MODEL["last_year"] + 1)}


def test_app_prediction_matches_research_model():
    """The app must build exactly the features and prediction the research script trained on."""
    loss, f2000 = toy_loss(0.4), 900.0
    for ring in ("R1", "R2", "R3", "R4"):
        series = {"role": "mine", "zone": ring, "hl": loss, "fstart": FF.forest_starts(f2000, loss, MODEL["first_year"], MODEL["last_year"])}
        expected_features = RF.features(series, MODEL["last_year"], "hl")
        got_features = FF.ring_features(ring, f2000, loss, MODEL)
        assert np.allclose(expected_features, got_features)
        for horizon in FF.HORIZONS:
            m = MODEL["models"][str(horizon)]
            expected = RF.predict((np.array(m["beta"]), np.array(m["mu"]), np.array(m["sd"])), [expected_features])[0]
            assert math.isclose(FF.predict_pct(got_features, horizon, MODEL), expected, rel_tol=1e-9, abs_tol=1e-12)


def test_summary_rows_colours_and_no_forest():
    stats = [{"id": "R1", "f2000_ha": 400.0, "loss": toy_loss(0.5), "area_ha": 1500.0, "excluded_ha": 10.0},
             {"id": "R2", "f2000_ha": 0.0, "loss": {}, "area_ha": 2000.0, "excluded_ha": 0.0}]
    rows = FF.summarise_rings(stats, 5, MODEL)
    assert rows[0]["predicted_loss_ha"] is not None and rows[0]["predicted_loss_ha"] >= 0
    assert rows[0]["color"] in {colour for *_, colour, _ in [(b[0], b[1], b[2], b[3]) for b in FF.BINS]}
    assert rows[1]["predicted_loss_ha"] is None and rows[1]["color"] == FF.NO_FOREST_COLOR
    last = MODEL["last_year"]
    assert math.isclose(rows[0]["observed_loss_last5_ha"], sum(toy_loss(0.5)[y] for y in range(last - 4, last + 1)))
    assert FF.colour_for(0.1)[1] == "< 0.5 ha" and FF.colour_for(25)[1] == "> 20 ha"


def sample_forecast():
    square = lambda d: {"type": "Polygon", "coordinates": [[[80 - d, 20 - d], [80 + d, 20 - d], [80 + d, 20 + d], [80 - d, 20 + d], [80 - d, 20 - d]]]}
    rings = [{"id": rid, "ring": FF.RING_LABELS[rid], "forest_ha": 100.0 * (i + 1), "observed_loss_last5_ha": 0.5 * i,
              "predicted_loss_ha": 0.3 * i, "predicted_loss_pct": 0.1 * i, "color": FF.colour_for(0.3 * i)[0],
              "bin": FF.colour_for(0.3 * i)[1], "geometry": square(0.01 * (i + 1))} for i, rid in enumerate(["R1", "R2", "R3", "R4"])]
    return {"status": "ok", "horizon_years": 5, "years": "2026-2030", "footprint_source": "test footprint", "footprint_ha": 250.0,
            "footprint_geometry": square(0.005), "rings": rings, "total_predicted_ha": sum(r["predicted_loss_ha"] for r in rings),
            "legend": FF.legend("2026-2030"), "caveat": "Screening estimate.",
            "model": {"trained_on": "test", "forest_definition": "tree cover >= 10 %", "backtest_r2": -0.05,
                      "backtest_actual_ha": 970.0, "backtest_predicted_ha": 1032.0}}


def test_map_draws_rings_and_legend():
    html = build_map({"pin": [20, 80], "radius": 1000, "overlays": [], "forest_rings": sample_forecast(), "enable_draw": False}).get_root().render()
    assert "Predicted forest loss, 2026-2030" in html
    assert "0.5 - 2 ha" in html and "No forest in ring" in html
    assert "fillOpacity" in html
    # Without a forecast nothing extra is drawn
    plain = build_map({"pin": [20, 80], "radius": 1000, "overlays": [], "enable_draw": False}).get_root().render()
    assert "Predicted forest loss" not in plain


def test_report_includes_forecast_table(monkeypatch):
    import report
    monkeypatch.setattr(report, "_groq_narrative", lambda result: (None, None))
    result = {"analysis_type": "Mine Detection", "inputs": {"latitude": 20, "longitude": 80, "radius_meters": 1000},
              "stats": {"mine_area_ha": 12.0}, "images": {}, "meta": {"report_id": "TEST", "generated_utc": "2026-01-01T00:00:00Z", "datasets": []},
              "legality": {"status": "skipped"}, "forest_forecast": sample_forecast()}
    assert build_report_pdf(result).startswith(b"%PDF")
    result["forest_forecast"] = FF.failed(5, RuntimeError("no data"))
    assert build_report_pdf(result).startswith(b"%PDF")


def test_feature_list_accepts_both_getinfo_formats():
    feats = [{"type": "Feature", "geometry": None, "properties": {"id": "R1"}}]
    assert FF._feature_list(feats) == feats
    assert FF._feature_list({"type": "FeatureCollection", "features": feats}) == feats
    try:
        FF._feature_list({"type": "Something"})
    except ValueError as exc:
        assert "Unexpected Earth Engine response" in str(exc)
    else:
        raise AssertionError("bad format should raise")
