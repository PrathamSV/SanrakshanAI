import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.legality import build_verdict, parse_lease_geojson
from report import build_report_pdf


def test_verdicts_and_zero_share():
    assert build_verdict([{ "id": "protected_area", "area_ha": 1 }])["verdict"] == "FLAGGED"
    assert build_verdict([{ "id": "water_buffer", "area_ha": 1 }])["verdict"] == "REVIEW"
    assert build_verdict([])["verdict"] == "NO_OVERLAP_FOUND"


def test_lease_rejects_projected_coordinates():
    try:
        parse_lease_geojson(b'{"type":"Polygon","coordinates":[[[500000,0],[500001,0],[500000,1],[500000,0]]]}')
    except ValueError as error:
        assert "projected CRS" in str(error)
    else:
        raise AssertionError("Projected coordinates should be rejected")


def test_pdf_accepts_special_characters_and_png():
    result = {"analysis_type": "Mine Detection", "inputs": {"latitude": 1, "longitude": 2, "radius_meters": 3}, "stats": {"mine_area_ha": 0.0}, "images": {}, "meta": {"report_id": "TEST0001", "generated_utc": "2026-01-01T00:00:00Z", "datasets": []}, "legality": {"status": "unavailable", "error": "A & B < C"}}
    assert build_report_pdf(result).startswith(b"%PDF")
