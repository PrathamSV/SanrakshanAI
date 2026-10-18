"""Fast, no-network checks for the interactive-map seam."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.legality import parse_lease_geojson
import geocode as geocoder
from geocode import parse_latlon
from map_ui import (build_legend_html, build_map, clamp_lat, extract_click,
                    is_new_click, native_zoom_for_resolution, normalize_lon)


assert normalize_lon(-190) == 170
assert normalize_lon(190) == -170
assert normalize_lon(180) == -180
assert normalize_lon(0) == 0
assert clamp_lat(95) == 90
assert extract_click(None) is None and extract_click({}) is None
assert extract_click({"last_clicked": {"lat": 20.12345678, "lng": 181}}) == (20.123457, -179.0)
assert is_new_click((1, 2), None)
assert not is_new_click((1, 2), (1, 2))
assert is_new_click((1, 3), (1, 2))

for value in ("22.3386, 82.5462", "22.3386 82.5462", "22.3386N 82.5462E", "22.3386°N, 82.5462°E"):
    assert parse_latlon(value) == (22.3386, 82.5462)
assert parse_latlon("91, 82") is None and parse_latlon("oops") is None

seen_request = {}
class FakeResponse:
    def raise_for_status(self): pass
    def json(self): return [{"display_name": "Test place", "lat": "20.0", "lon": "80.0"}]
def fake_get(url, **kwargs):
    seen_request.update({"url": url, **kwargs})
    return FakeResponse()
original_get, geocoder.requests.get = geocoder.requests.get, fake_get
geocoder._LAST_REQUEST_MONOTONIC = -1_000_000
choices, error = geocoder._query_nominatim("Test place", 5, True)
geocoder.requests.get = original_get
assert error is None and choices == [{"display_name": "Test place", "lat": 20.0, "lon": 80.0}]
assert seen_request["headers"]["User-Agent"] == geocoder.USER_AGENT
assert seen_request["params"]["countrycodes"] == "in" and seen_request["timeout"] == (5, 10)
assert geocoder.geocode("x")[0] == [] and geocoder.geocode("x" * 201)[0] == []

for resolution in (10, 20, 1113):
    expected = max(0, min(18, math.ceil(math.log2(156543.03 / resolution))))
    assert native_zoom_for_resolution(resolution, 0) == expected
assert native_zoom_for_resolution(-1, 0) == 18

html = build_legend_html([{"name": "x", "legend": {"title": "<script>", "items": [{"label": "<script>", "color": "#f00"}]}}, {"name": "y", "legend": {"title": "Continuous", "min": 0, "max": 1, "unit": "u", "palette": ["#000", "#fff"]}}])
assert "<script>" not in html and "&lt;script&gt;" in html and "linear-gradient" in html

fake = {"id": "recent", "name": "Recent composite", "tile_url": "https://example.invalid/{z}/{x}/{y}.png", "opacity": 1, "shown": True, "native_resolution_m": 20, "legend": None, "created_utc": "2026-01-01T00:00:00Z"}
map_html = build_map({"pin": [20, 80], "radius": 1000, "overlays": [fake], "hotspots": [{"lat": 20.1, "lon": 80.1, "brightness_k": 330}], "enable_draw": True}).get_root().render()
assert "Recent composite" in map_html and "OpenStreetMap" in map_html and "Esri" in map_html
assert json.dumps({"overlays": [fake], "lease": {"type": "FeatureCollection", "features": []}})

rectangle = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[80, 20], [81, 20], [81, 21], [80, 20]]]}}
assert parse_lease_geojson(json.dumps(rectangle).encode())["type"] == "FeatureCollection"
for invalid in (
    {"type": "Polygon", "coordinates": [[[80, 20], [81, 20], [80, 20]]]},
    {"type": "Polygon", "coordinates": [[[200, 20], [81, 20], [81, 21], [200, 20]]]},
):
    try:
        parse_lease_geojson(json.dumps(invalid).encode())
        raise AssertionError("invalid lease geometry was accepted")
    except ValueError:
        pass

print("offline map tests passed")
