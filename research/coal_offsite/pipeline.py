#!/usr/bin/env python3
"""Coal-mine offsite forest-loss study: Earth Engine data pipeline.

Run from the repository root, one stage at a time, in this order:

  python research/coal_offsite/pipeline.py check        # datasets, district names, Hansen version
  python research/coal_offsite/pipeline.py mines --wait # Tang & Werner -> merged mine envelopes (asset)
  python research/coal_offsite/pipeline.py select       # selection rules -> outputs/mines_selected.csv
  python research/coal_offsite/pipeline.py s2mines --wait     # 2023-24 Sentinel-2 mine patches (for A1)
  python research/coal_offsite/pipeline.py candidates --wait  # 48 (+48 wide) candidates per mine + covariates
  python research/coal_offsite/pipeline.py match        # checklist A-C, Mahalanobis, controls, weights, balance
  python research/coal_offsite/pipeline.py extract --wait     # forest loss per unit x zone x year
  python research/coal_offsite/pipeline.py collect      # extraction assets -> outputs/forest_loss_by_zone.csv
  python research/coal_offsite/pipeline.py validation   # stratified validation sample -> Google Drive
  python research/coal_offsite/pipeline.py summarize    # attributable loss, reach, offsite/direct, event time
  python research/coal_offsite/pipeline.py status       # recent Earth Engine tasks

Heavy computation runs as Earth Engine batch tasks that write table assets under
COAL_ASSET_FOLDER (default projects/<EARTH_ENGINE_PROJECT>/assets/coal_offsite).
Local stages read those assets back and write CSVs to research/coal_offsite/outputs/.
Every rule and threshold is in the CONFIG block below so it can be frozen before
any result is computed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import ee
import numpy as np
import warnings

warnings.simplefilter("ignore", DeprecationWarning)  # GAUL 2015 deprecation notice

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is in requirements.txt; tolerate its absence in tests
    pass


# =============================================================================
# CONFIG (pre-specified; change only before running `candidates`)
# =============================================================================

PROJECT = os.getenv("EARTH_ENGINE_PROJECT", "deforestration-relation")
ASSET_FOLDER = os.getenv("COAL_ASSET_FOLDER") or (f"projects/{PROJECT}/assets/coal_offsite" if PROJECT else "")
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
OVERRIDES_CSV = HERE / "mine_overrides.csv"  # optional: mine_id,action(keep|exclude),note
DRIVE_FOLDER = "coal_offsite"

# --- Datasets ---------------------------------------------------------------
TW = "projects/sat-io/open-datasets/global-mining/global_mining_footprints"  # Tang & Werner 2023
MAUS = "projects/sat-io/open-datasets/global-mining/global_mining_polygons"  # Maus et al. 2022 (A1 only)
HANSEN = "UMD/hansen/global_forest_change_2025_v1_13"
HANSEN_TRANSFORM = [0.00025, 0, 0, 0, -0.00025, 0]  # Hansen's native 1 arc-second grid
GHSL_BUILT_2015 = "JRC/GHSL/P2023A/GHS_BUILT_S/2015"
GHSL_SMOD_2015 = "JRC/GHSL/P2023A/GHS_SMOD_V2-0/2015"
GSW_YEARLY = "JRC/GSW1_4/YearlyHistory"
GSW = "JRC/GSW1_4/GlobalSurfaceWater"
WDPA = "WCMC/WDPA/current/polygons"
DEM = "USGS/SRTMGL1_003"
GRIP = "projects/sat-io/open-datasets/GRIP4/South-East-Asia"  # GRIP4 region 6 (South & East Asia)
GRIP_TYPE_FIELD = "GP_RTP"
HIGHWAY_TYPES = [1, 2]  # GRIP: 1 highway, 2 primary  ~ national + state highways
L8 = "LANDSAT/LC08/C02/T1_L2"
L9 = "LANDSAT/LC09/C02/T1_L2"
S2_L1C = "COPERNICUS/S2_HARMONIZED"
S2_SR = "COPERNICUS/S2_SR_HARMONIZED"
CSPLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
WORLDCOVER = "ESA/WorldCover/v100"

# Districts. GAUL is the fallback; upload Census-2011 district boundaries and set
# COAL_DISTRICTS_ASSET / COAL_DISTRICT_FIELD / COAL_STATE_FIELD to use 2011 boundaries exactly.
DISTRICTS_ASSET = os.getenv("COAL_DISTRICTS_ASSET", "FAO/GAUL/2015/level2")
DISTRICT_FIELD = os.getenv("COAL_DISTRICT_FIELD", "ADM2_NAME")
STATE_FIELD = os.getenv("COAL_STATE_FIELD", "ADM1_NAME")
STATE_ALIASES = {
    "Chhattisgarh": ["Chhattisgarh", "Chattisgarh", "CHHATTISGARH"],
    "Jharkhand": ["Jharkhand", "JHARKHAND"],
    "Odisha": ["Odisha", "Orissa", "ODISHA", "ORISSA"],
}
# (state, canonical name, spellings to match)
STUDY_DISTRICTS = [
    ("Chhattisgarh", "Korba", ["Korba", "KORBA"]),
    ("Chhattisgarh", "Korea", ["Korea", "Koriya", "Korea (Koriya)", "KOREA", "KORIYA"]),
    ("Chhattisgarh", "Raigarh", ["Raigarh", "RAIGARH"]),
    ("Chhattisgarh", "Bilaspur", ["Bilaspur", "BILASPUR"]),
    ("Chhattisgarh", "Surguja", ["Surguja", "Sarguja", "SURGUJA", "SARGUJA"]),
    ("Jharkhand", "Hazaribagh", ["Hazaribagh", "Hazaribag", "HAZARIBAGH", "HAZARIBAG"]),
    ("Jharkhand", "Ranchi", ["Ranchi", "RANCHI"]),
    ("Jharkhand", "Bokaro", ["Bokaro", "BOKARO"]),
    ("Jharkhand", "Giridih", ["Giridih", "GIRIDIH"]),
    ("Jharkhand", "Godda", ["Godda", "GODDA"]),
    ("Jharkhand", "Chatra", ["Chatra", "CHATRA"]),
    ("Odisha", "Angul", ["Angul", "Anugul", "ANGUL", "ANUGUL"]),
    ("Odisha", "Jharsuguda", ["Jharsuguda", "JHARSUGUDA"]),
]
STUDY_BBOX = [80.5, 19.5, 88.8, 26.2]  # covers the districts + 60 km annulus + 30 km A1 zone

# --- Periods ----------------------------------------------------------------
STUDY_YEARS = list(range(2016, 2026))  # 2016-2025
PRE_YEARS = (2012, 2015)  # pre-trend window (C1)
HANSEN_FIRST, HANSEN_LAST = 2001, 2025  # lossyear 1..25 in v1.13
BARE_YEARS = list(range(2014, 2026))  # annual bare-ground series for mines
EXPANSION_YEARS = STUDY_YEARS[:-1]  # new footprint must still be bare the next year, so 2025 cannot be confirmed
# Annual composite for "year Y" = post-monsoon, leaf-on window 1 Oct Y .. 1 Mar Y+1
COMP_START_MONTH, COMP_END_MONTH = 10, 3

# --- Forest + NDVI-drop algorithm (port of algorithms/deforestation.py) ------
FOREST_TC = 10  # Hansen treecover2000 >= 10 % = forest (dry deciduous / scrub mosaics; 30 % left ~no forest)
NDVI_SENSOR = "landsat"  # "landsat" (covers 2016) or "sentinel2" (L1C + Cloud Score+)
NDVI_DROP = -0.15  # same threshold as the app
CONFIRM_WINDOW = 1  # NDVI drop confirmed if Hansen loss year within +-1 year
CS_THRESHOLD = 0.6

# --- Mine selection -----------------------------------------------------------
MERGE_DISTANCE_M = 2000  # polygons closer than 2 km are one mine
ENVELOPE = "hull"  # "hull" (convex hull of merged polygons) or "union"
MIN_ENVELOPE_KM2 = 1.0
N_MINES = 40
OP_BUFFER_M = 1000  # bare-ground change measured inside envelope + 1 km
OP_EARLY, OP_LATE = (2015, 2017), (2023, 2025)  # reported only (3-year bare-ground means)
OP_MIN_HA = 20.0  # new persistent footprint 2016-2025 >= 20 ha = operational change
BARE_NDVI, BARE_MNDWI = 0.20, 0.20
DARK_YEAR, DARK_REFLECTANCE = 2024, 0.08  # coal-darkness review aid
COAL_DARK_MIN = 0.0  # 0 = do not filter on darkness, only report it
EXPANSION_MIN_HA, EXPANSION_MIN_FRAC = 10.0, 0.05
MIN_VALID_FRAC = 0.8  # ignore a year's bare-area change if <80 % of the zone was observed

# --- Rings --------------------------------------------------------------------
RINGS = [("R1", 0, 1000), ("R2", 1000, 2000), ("R3", 2000, 5000), ("R4", 5000, 10000)]
BUF_ERR = 30

# --- Controls -----------------------------------------------------------------
N_CANDIDATES = 48
ANNULUS_KM = (30, 50)  # distance from mine envelope edge to candidate pseudo-envelope edge
WIDE_ANNULUS_KM = (30, 60)  # fallback if fewer than MIN_CONTROLS pass
A1_RADIUS_M = 10000 + 20000  # pseudo-envelope edge -> rings (10 km) -> +20 km (count of features, as written)
# A1 variants, strictest first: (radius from the pseudo-envelope edge in km, mapped mining area tolerated in ha).
# 30 km = rings + 20 km (as written), 20 km = rings + 10 km, 10 km = the rings themselves.
# `match` uses the first variant that leaves at least A1_MIN_MINES mines with >= MIN_CONTROLS controls.
A1_VARIANTS = [(30, 0), (30, 50), (20, 0), (20, 50), (10, 0), (10, 50)]
A1_MIN_MINES = 15
A3_BUILT_MAX = 0.05
A5_WATER_MAX = 0.10
TOL = {"B1": 10.0, "B2": 3.0, "B3": 150.0, "B4": 0.50}
B4_RELAXED = 0.75
PA_BREAKS = (0.01, 0.50)  # <1 % none, 1-50 % partial, >=50 % mostly
SETTLEMENT_MIN_SMOD = 21  # GHSL SMOD >= 21 (suburban and denser) = 2015 settlement/town
PRETREND_REL, PRETREND_LOW = 0.50, 0.20  # within +-50 % of the mine, or both < 0.2 %/yr
MAX_CONTROLS, MAX_PER_SECTOR, N_SECTORS, MIN_CONTROLS = 10, 3, 8, 3
SMD_OK = 0.25
SEED = 2016

# --- Validation sample ----------------------------------------------------------
VAL_POINTS_LOSS, VAL_POINTS_STABLE = 40, 20

PIPELINE_VERSION = 3  # bumped when a change invalidates earlier exports (v2 unmasked lossyear; v3 10 % forest + A1 areas)

MATCH_VARS = [  # B1-B4 numeric variables used for tolerances, Mahalanobis and balance
    ("B1", "forest2015_pct"),
    ("B2", "slope_mean"),
    ("B3", "elev_mean"),
    ("B4a", "dist_highway_m"),
    ("B4b", "dist_settlement_m"),
]
ZONES = ["D"] + [r[0] for r in RINGS]


# =============================================================================
# Small helpers
# =============================================================================


def asset_id(name: str) -> str:
    return f"{ASSET_FOLDER}/{name}"


def asset_exists(aid: str) -> bool:
    try:
        ee.data.getAsset(aid)
        return True
    except Exception:
        return False


def _folder_candidates() -> list[str]:
    """Places the pipeline may keep its tables, in order of preference."""
    out = []
    if os.getenv("COAL_ASSET_FOLDER"):
        out.append(os.getenv("COAL_ASSET_FOLDER"))
    out.append(f"projects/{PROJECT}/assets/coal_offsite")
    try:  # legacy home folders (users/<name>) for accounts that have one
        for a in ee.data.listBuckets("projects/earthengine-legacy").get("assets", []):
            out.append(f"{a['id']}/coal_offsite")
    except Exception:
        pass
    return list(dict.fromkeys(out))


def ensure_folder() -> None:
    """Pick the first asset folder that exists or can be created; stop with a clear message otherwise."""
    global ASSET_FOLDER
    errors = []
    candidates = _folder_candidates()
    for path in candidates:  # an existing folder wins (keeps earlier runs' assets)
        if asset_exists(path):
            ASSET_FOLDER = path
            return
    for path in candidates:
        try:
            ee.data.createFolder(path)
            ASSET_FOLDER = path
            print(f"created asset folder {path}")
            return
        except Exception as exc:
            errors.append(f"  {path}: {exc}")
    sys.exit(
        "Cannot create an Earth Engine asset folder. Tried:\n" + "\n".join(errors) + "\n"
        f"Your account can run computations in '{PROJECT}' but cannot write assets there. Fix one of:\n"
        f"  - the project owner grants your Google account the 'Earth Engine Resource Writer' role on {PROJECT}\n"
        "    (console.cloud.google.com > IAM & Admin > IAM > Grant access), or\n"
        "  - create the folder by hand in code.earthengine.google.com > Assets > NEW > Folder and set\n"
        "    COAL_ASSET_FOLDER=<its full path> in .env."
    )


def init_ee() -> None:
    if not PROJECT:
        sys.exit("EARTH_ENGINE_PROJECT is not set. Add it to your .env file.")
    global ASSET_FOLDER
    ee.Initialize(project=PROJECT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in _folder_candidates():  # read-only stages: use whichever folder already exists
        if asset_exists(path):
            ASSET_FOLDER = path
            break


def export_table(fc, name: str, overwrite: bool):
    aid = asset_id(name)
    if asset_exists(aid):
        if not overwrite:
            print(f"skip {name}: asset exists (use --overwrite to redo)")
            return None
        ee.data.deleteAsset(aid)
    task = ee.batch.Export.table.toAsset(collection=fc, description=name[:100], assetId=aid)
    task.start()
    print(f"started {name} -> {aid}")
    return task


def wait_for(tasks, poll: int = 60) -> None:
    tasks = [t for t in tasks if t is not None]
    while tasks:
        states = {t.status()["description"]: t.status() for t in tasks}
        active = [d for d, s in states.items() if s["state"] in ("READY", "RUNNING", "UNSUBMITTED")]
        failed = {d: s.get("error_message", "") for d, s in states.items() if s["state"] in ("FAILED", "CANCELLED")}
        for d, msg in failed.items():
            print(f"FAILED {d}: {msg}")
        if not active:
            if failed:
                sys.exit(f"{len(failed)} Earth Engine task(s) failed; stopping here.")
            print("all tasks finished")
            return
        print(f"{time.strftime('%H:%M:%S')} waiting on {len(active)} task(s): {', '.join(active[:5])}{' ...' if len(active) > 5 else ''}")
        time.sleep(poll)


def fetch_rows(fc, page: int = 2000, geometry: bool = False) -> list[dict]:
    """Read a whole FeatureCollection as a list of property dicts (pages past the 5000 limit)."""
    n = fc.size().getInfo()
    rows: list[dict] = []
    for offset in range(0, n, page):
        feats = ee.FeatureCollection(fc.toList(page, offset)).getInfo()["features"]
        for f in feats:
            row = dict(f.get("properties") or {})
            if geometry:
                row["__geometry"] = f.get("geometry")
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields and not k.startswith("__"):
                    fields.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    print(f"wrote {path.relative_to(HERE.parent.parent) if HERE.parent.parent in path.parents else path} ({len(rows)} rows)")


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"missing {path}; run the earlier stage first")
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def num(x):
    """CSV/EE value -> float or None."""
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def selected_mines(args) -> list[dict]:
    mines = read_csv(OUT_DIR / "mines_selected.csv")
    if getattr(args, "only", None):
        keep = set(args.only.split(","))
        mines = [m for m in mines if m["mine_id"] in keep]
    if getattr(args, "limit", None):
        mines = mines[: args.limit]
    return mines


# =============================================================================
# Earth Engine building blocks
# =============================================================================


def study_bbox():
    return ee.Geometry.Rectangle(STUDY_BBOX, None, False)


def districts_fc():
    return ee.FeatureCollection(DISTRICTS_ASSET)


def study_districts():
    filters = []
    for state, _canon, names in STUDY_DISTRICTS:
        filters.append(ee.Filter.And(ee.Filter.inList(STATE_FIELD, STATE_ALIASES[state]), ee.Filter.inList(DISTRICT_FIELD, names)))
    return districts_fc().filter(ee.Filter.Or(*filters))


def district_dict(point):
    hits = districts_fc().filterBounds(point)
    first = ee.Feature(hits.first())
    return ee.Dictionary(
        ee.Algorithms.If(
            hits.size().gt(0),
            {"district": first.get(DISTRICT_FIELD), "state": first.get(STATE_FIELD)},
            {"district": "", "state": ""},
        )
    )


def ring(env, inner_m: float, outer_m: float):
    outer = env.buffer(outer_m, BUF_ERR)
    inner = env if inner_m == 0 else env.buffer(inner_m, BUF_ERR)
    return outer.difference(inner, BUF_ERR)


def hansen():
    return ee.Image(HANSEN)


def lossyear():
    # lossyear is masked where there was no loss; unmask to 0 so "never lost" pixels are kept.
    return hansen().select("lossyear").unmask(0)


def forest2000():
    h = hansen()
    return h.select("treecover2000").gte(FOREST_TC).And(h.select("datamask").eq(1))


def forest_at_start(year: int):
    """Hansen forest at 1 Jan of `year`: 2000 forest minus loss in 2001..year-1."""
    ly = lossyear()
    return forest2000().And(ly.eq(0).Or(ly.gte(year - 2000)))


def forest2015():
    return forest_at_start(2016)


def _landsat_prep(img):
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd(0b11110).eq(0)  # dilated cloud, cirrus, cloud, shadow
    sr = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"], ["blue", "green", "red", "nir", "swir1", "swir2"])
    sr = sr.multiply(0.0000275).add(-0.2)
    return ee.Image(sr.updateMask(clear.And(img.select("QA_RADSAT").eq(0))).copyProperties(img, ["system:time_start"]))


def _s2_prep(img):
    ok = img.select("cs_cdf").gte(CS_THRESHOLD)
    bands = img.select(["B2", "B3", "B4", "B8", "B11", "B12"], ["blue", "green", "red", "nir", "swir1", "swir2"])
    return ee.Image(bands.divide(10000).updateMask(ok).copyProperties(img, ["system:time_start"]))


def annual_composite(year: int, sensor: str | None = None):
    """Median post-monsoon composite for `year` (1 Oct year .. 1 Mar year+1) with ndvi + mndwi."""
    sensor = sensor or NDVI_SENSOR
    start, end = ee.Date.fromYMD(year, COMP_START_MONTH, 1), ee.Date.fromYMD(year + 1, COMP_END_MONTH, 1)
    if sensor == "landsat":
        col = ee.ImageCollection(L8).merge(ee.ImageCollection(L9)).filterDate(start, end).filterBounds(study_bbox()).map(_landsat_prep)
    else:
        col = (
            ee.ImageCollection(S2_L1C).filterDate(start, end).filterBounds(study_bbox())
            .linkCollection(ee.ImageCollection(CSPLUS), ["cs_cdf"]).map(_s2_prep)
        )
    med = col.median()
    return med.addBands([med.normalizedDifference(["nir", "red"]).rename("ndvi"), med.normalizedDifference(["green", "swir1"]).rename("mndwi")])


def ndvi_loss_year():
    """First year (2016..2025) with an NDVI drop < NDVI_DROP inside 2015 forest; 0 = none.

    Same rule as the app's deforestation detector, applied year on year. Cloud gaps in a
    year are filled with the previous year's value so they never read as a drop.
    """
    f15 = forest2015()
    first = ee.Image(0).int16()
    prev = annual_composite(STUDY_YEARS[0] - 1).select("ndvi")
    for y in STUDY_YEARS:
        cur = annual_composite(y).select("ndvi").unmask(prev)
        drop = cur.subtract(prev).lt(NDVI_DROP).unmask(0)
        first = first.where(first.eq(0).And(drop).And(f15), y)
        prev = cur
    return first.rename("ndvi_year")


def permanent_water():
    return ee.Image(GSW).select("occurrence").unmask(0).gte(50)


def water2015():
    yearly = ee.ImageCollection(GSW_YEARLY).filter(ee.Filter.eq("year", 2015)).first()
    return ee.Image(yearly).select("waterClass").gte(2).unmask(0)


def protected_2015():
    pa = (
        ee.FeatureCollection(WDPA).filterBounds(study_bbox())
        .filter(ee.Filter.inList("STATUS", ["Designated", "Inscribed"]))
        .filter(ee.Filter.lte("STATUS_YR", 2015))  # STATUS_YR 0 (unknown) counted as designated
        .filter(ee.Filter.neq("MARINE", "2"))
    )
    return ee.Image(0).byte().paint(pa, 1)


def highway_distance():
    roads = ee.FeatureCollection(GRIP).filterBounds(study_bbox()).filter(ee.Filter.inList(GRIP_TYPE_FIELD, HIGHWAY_TYPES))
    return roads.distance(150000, 100).unmask(150000)


def settlement_distance():
    smod = ee.Image(GHSL_SMOD_2015).select("smod_code")
    town = smod.gte(SETTLEMENT_MIN_SMOD).unmask(0)
    return town.fastDistanceTransform(150).sqrt().multiply(1000).reproject(smod.projection()).unmask(150000)


def mining_features():
    """Everything that counts as 'a mine or quarry' for disqualifier A1."""
    bbox = study_bbox()
    fc = ee.FeatureCollection(TW).filterBounds(bbox).merge(ee.FeatureCollection(MAUS).filterBounds(bbox))
    s2 = asset_id("s2_mine_patches")
    if asset_exists(s2):
        fc = fc.merge(ee.FeatureCollection(s2))
    else:
        print("WARNING: s2_mine_patches asset not found; A1 uses Tang & Werner + Maus only")
    return fc


def exclusion_image():
    """Mining land masked out of every ring so offsite loss never includes another mine's footprint."""
    img = ee.Image(0).byte().paint(ee.FeatureCollection(TW).filterBounds(study_bbox()), 1)
    return img.paint(ee.FeatureCollection(asset_id("mine_candidates")), 1)


# =============================================================================
# Stage: check
# =============================================================================


def stage_check(args) -> None:
    init_ee()
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            print(f"PASS {name}: {fn()}")
        except Exception as exc:
            ok = False
            print(f"FAIL {name}: {exc}")

    bbox = study_bbox()
    korba = ee.Geometry.Rectangle([82.5, 22.2, 82.9, 22.5])
    check("Tang & Werner polygons in study box", lambda: ee.FeatureCollection(TW).filterBounds(bbox).size().getInfo())
    check("Tang & Werner property names", lambda: ee.Feature(ee.FeatureCollection(TW).filterBounds(bbox).first()).propertyNames().getInfo())
    check("Maus polygons in study box", lambda: ee.FeatureCollection(MAUS).filterBounds(bbox).size().getInfo())
    check("Hansen bands", lambda: hansen().bandNames().getInfo())
    check("Hansen max lossyear (Korba box)", lambda: lossyear().reduceRegion(ee.Reducer.max(), korba, 30, maxPixels=1e9).getInfo())
    check("GHSL built 2015", lambda: ee.Image(GHSL_BUILT_2015).bandNames().getInfo())
    check("GHSL SMOD 2015", lambda: ee.Image(GHSL_SMOD_2015).bandNames().getInfo())
    check("GSW yearly 2015", lambda: ee.ImageCollection(GSW_YEARLY).filter(ee.Filter.eq("year", 2015)).size().getInfo())
    check("WDPA in study box", lambda: ee.FeatureCollection(WDPA).filterBounds(bbox).size().getInfo())
    check("GRIP road types in study box (sample)", lambda: ee.FeatureCollection(GRIP).filterBounds(bbox).limit(20000).aggregate_histogram(GRIP_TYPE_FIELD).getInfo())
    check("SRTM", lambda: ee.Image(DEM).bandNames().getInfo())
    for y in (2015, 2025):
        check(f"Landsat scenes, composite {y}", lambda y=y: ee.ImageCollection(L8).merge(ee.ImageCollection(L9)).filterDate(f"{y}-10-01", f"{y + 1}-03-01").filterBounds(korba).size().getInfo())
    check("S2 SR scenes 2023-24 (Korba)", lambda: ee.ImageCollection(S2_SR).filterDate("2023-11-01", "2024-04-30").filterBounds(korba).size().getInfo())

    print("\nDistrict matching against", DISTRICTS_ASSET)
    found = study_districts().aggregate_array(DISTRICT_FIELD).getInfo()
    found_states = study_districts().aggregate_array(STATE_FIELD).getInfo()
    for state, canon, names in STUDY_DISTRICTS:
        hits = [f"{d} ({s})" for d, s in zip(found, found_states) if d in names]
        if hits:
            print(f"PASS {state}/{canon}: {', '.join(hits)}")
        else:
            ok = False
            avail = districts_fc().filter(ee.Filter.inList(STATE_FIELD, STATE_ALIASES[state])).aggregate_array(DISTRICT_FIELD).getInfo()
            print(f"FAIL {state}/{canon}: not found. Names in that state: {sorted(set(avail))}")
    try:
        ensure_folder()
        print(f"PASS asset folder (outputs are written here): {ASSET_FOLDER}")
    except SystemExit as exc:
        ok = False
        print(f"FAIL asset folder:\n{exc}")
    print("\nALL CHECKS PASSED" if ok else "\nSome checks failed: fix the dataset IDs or district spellings in CONFIG before `mines`.")
    if not ok:
        sys.exit(1)


# =============================================================================
# Stage: mines
# =============================================================================


def stage_mines(args) -> None:
    init_ee()
    ensure_folder()
    region = study_districts().geometry()
    tw = ee.FeatureCollection(TW).filterBounds(region.buffer(5000, 100))

    # Merge: buffer every polygon by half the merge distance and dissolve; each part is one mine.
    blobs = ee.Feature(tw.map(lambda f: f.buffer(MERGE_DISTANCE_M / 2, 20)).union(20).first()).geometry()
    clusters = ee.FeatureCollection(blobs.geometries().map(lambda g: ee.Feature(ee.Geometry(g))))
    in_study = study_districts()

    def build(f):
        members = tw.filterBounds(f.geometry())
        if ENVELOPE == "hull":
            env = members.geometry(10).convexHull(10)
        else:
            env = members.union(10).geometry()
        c = env.centroid(10)
        lon, lat = ee.Number(c.coordinates().get(0)), ee.Number(c.coordinates().get(1))
        mine_id = ee.String("M").cat(lat.multiply(1000).format("%.0f")).cat("_").cat(lon.multiply(1000).format("%.0f"))
        return (
            ee.Feature(env, {
                "mine_id": mine_id, "lon": lon, "lat": lat, "n_polygons": members.size(),
                "area_km2": env.area(10).divide(1e6), "in_study": in_study.filterBounds(c).size().gt(0),
            }).set(district_dict(c))
        )

    mines = clusters.map(build).filter(ee.Filter.eq("in_study", 1)).filter(ee.Filter.gte("area_km2", MIN_ENVELOPE_KM2))

    area = ee.Image.pixelArea().divide(1e4)
    pw = permanent_water()
    bare_bands, bare = [], {}
    for y in BARE_YEARS:
        comp = annual_composite(y, "landsat")
        bare[y] = comp.select("ndvi").lt(BARE_NDVI).And(comp.select("mndwi").lt(BARE_MNDWI)).And(pw.Not()).unmask(0)
        bare_bands += [area.multiply(bare[y]).rename(f"bare_{y}"), area.updateMask(comp.select("ndvi").mask()).rename(f"valid_{y}")]
    # Footprint growth: a pixel joins the mine footprint in year Y if it was not bare in 2014-2015 and is bare in
    # Y and again in Y+1 (persistence removes fallow fields that flicker between seasons). 2025 has no Y+1.
    baseline = bare[BARE_YEARS[0]].Or(bare[BARE_YEARS[1]])
    first = ee.Image(0).int16()
    for y in STUDY_YEARS:
        persist = bare[y].And(bare[y + 1]) if (y + 1) in bare else bare[y]
        first = first.where(first.eq(0).And(baseline.Not()).And(persist), y)
    new_bands = [area.multiply(first.eq(y)).rename(f"new_{y}") for y in STUDY_YEARS]
    bare_stack = ee.Image.cat(bare_bands + new_bands + [area.rename("op_zone_ha"), area.multiply(baseline).rename("footprint_2015_ha")])

    dark_comp = annual_composite(DARK_YEAR, "landsat")
    dark = dark_comp.select(["blue", "green", "red", "nir", "swir1", "swir2"]).lt(DARK_REFLECTANCE).reduce(ee.Reducer.min())
    dark = dark.And(dark_comp.select("ndvi").lt(BARE_NDVI)).And(pw.Not())
    ly = lossyear()
    in_study = ly.gte(STUDY_YEARS[0] - 2000).And(ly.lte(HANSEN_LAST - 2000))
    tc = hansen().select("treecover2000")
    env_stack = ee.Image.cat([
        area.rename("env_ha"), area.multiply(dark.unmask(0)).rename("dark_ha"),
        area.multiply(forest2000()).rename("f2000_env_ha"), area.multiply(forest2015()).rename("f2015_env_ha"),
        area.multiply(forest2000().And(in_study)).rename("direct_loss_1625_ha"),
        area.multiply(in_study).rename("loss_any_tc_1625_ha"), area.multiply(tc).rename("tc2000_x"),
    ])

    def stats(f):
        env = f.geometry()
        b = bare_stack.reduceRegion(ee.Reducer.sum(), env.buffer(OP_BUFFER_M, BUF_ERR), 30, maxPixels=1e10, tileScale=4)
        e = env_stack.reduceRegion(ee.Reducer.sum(), env, crs="EPSG:4326", crsTransform=HANSEN_TRANSFORM, maxPixels=1e10, tileScale=4)
        return f.set(b).set(e)

    task = export_table(mines.map(stats), "mine_candidates", args.overwrite)
    if args.wait:
        wait_for([task])
    print("next: python research/coal_offsite/pipeline.py select")


# =============================================================================
# Stage: select (local)
# =============================================================================


def expansion_year(row: dict) -> tuple[int | None, float | None]:
    """Year (2016..2025) in which the most new persistent footprint appeared, if large enough."""
    env_ha = (num(row.get("area_km2")) or 0) * 100
    best_y, best_inc = None, None
    for y in EXPANSION_YEARS:
        inc = num(row.get(f"new_{y}"))
        if inc is not None and (best_inc is None or inc > best_inc):
            best_y, best_inc = y, inc
    if best_inc is None or best_inc < max(EXPANSION_MIN_HA, EXPANSION_MIN_FRAC * env_ha):
        return None, best_inc
    return best_y, best_inc


def mean_years(row: dict, years: tuple[int, int], prefix: str = "bare_"):
    vals = [num(row.get(f"{prefix}{y}")) for y in range(years[0], years[1] + 1)]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def load_overrides() -> dict:
    if not OVERRIDES_CSV.exists():
        return {}
    return {r["mine_id"].strip(): r.get("action", "").strip().lower() for r in read_csv(OVERRIDES_CSV)}


def apply_mine_rules(rows: list[dict], overrides: dict, n_max: int) -> list[dict]:
    for r in rows:
        area = num(r.get("area_km2")) or 0
        r["bare_early_ha"], r["bare_late_ha"] = mean_years(r, OP_EARLY), mean_years(r, OP_LATE)
        new = [num(r.get(f"new_{y}")) for y in EXPANSION_YEARS]
        r["op_change_ha"] = None if all(v is None for v in new) else sum(v or 0 for v in new)  # confirmed new footprint
        env_ha = num(r.get("env_ha")) or 0
        r["dark_frac"] = (num(r.get("dark_ha")) or 0) / env_ha if env_ha else None
        r["tc2000_mean"] = (num(r.get("tc2000_x")) or 0) / env_ha if env_ha else None
        y, inc = expansion_year(r)
        r["expansion_year"], r["expansion_increase_ha"] = y, inc
        reasons = []
        if area < MIN_ENVELOPE_KM2:
            reasons.append("area<1km2")
        if r["op_change_ha"] is None or r["op_change_ha"] < OP_MIN_HA:
            reasons.append("no_operational_change")
        if COAL_DARK_MIN > 0 and (r["dark_frac"] or 0) < COAL_DARK_MIN:
            reasons.append("not_dark_enough")
        action = overrides.get(r["mine_id"], "")
        if action == "exclude":
            reasons.append("excluded_by_override")
        r["override"] = action
        r["fail_reasons"] = ";".join(reasons)
        r["eligible"] = int(action == "keep" or not reasons)
    eligible = sorted([r for r in rows if r["eligible"]], key=lambda r: (r["override"] != "keep", -(num(r.get("area_km2")) or 0)))
    chosen = {r["mine_id"] for r in eligible[:n_max]}
    for r in rows:
        r["selected"] = int(r["mine_id"] in chosen)
    return [r for r in eligible if r["mine_id"] in chosen]


def stage_select(args) -> None:
    init_ee()
    fc = ee.FeatureCollection(asset_id("mine_candidates"))
    rows = fetch_rows(fc.map(lambda f: ee.Feature(None, f.toDictionary())))
    chosen = apply_mine_rules(rows, load_overrides(), args.n or N_MINES)
    first = ["mine_id", "selected", "eligible", "fail_reasons", "override", "state", "district", "lat", "lon", "area_km2",
             "n_polygons", "op_change_ha", "expansion_year", "expansion_increase_ha", "footprint_2015_ha",
             "dark_frac", "tc2000_mean", "f2000_env_ha", "f2015_env_ha", "direct_loss_1625_ha", "loss_any_tc_1625_ha",
             "bare_early_ha", "bare_late_ha"]
    rest = sorted({k for r in rows for k in r} - set(first))
    rows.sort(key=lambda r: (-r["selected"], -(num(r.get("area_km2")) or 0)))
    write_csv(OUT_DIR / "mines_candidates.csv", rows, first + rest)
    write_csv(OUT_DIR / "mines_selected.csv", chosen, first + rest)

    geo = fetch_rows(fc.filter(ee.Filter.inList("mine_id", [r["mine_id"] for r in chosen])).select(["mine_id", "area_km2", "district"]), geometry=True)
    gj = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": g.pop("__geometry"), "properties": g} for g in geo]}
    (OUT_DIR / "mines_selected.geojson").write_text(json.dumps(gj))
    print(f"{len(rows)} clusters >= {MIN_ENVELOPE_KM2} km2 in study districts; {sum(r['eligible'] for r in rows)} eligible; {len(chosen)} selected")
    print("Verify each selected mine is an open-cast COAL mine (dark_frac helps); add non-coal ones to")
    print(f"{OVERRIDES_CSV.name} as `mine_id,exclude,reason` and re-run select. Then run s2mines and candidates.")


# =============================================================================
# Stage: s2mines
# =============================================================================


def stage_s2mines(args) -> None:
    init_ee()
    ensure_folder()
    ids = [m["mine_id"] for m in selected_mines(args)]
    envs = ee.FeatureCollection(asset_id("mine_candidates")).filter(ee.Filter.inList("mine_id", ids))
    reach = WIDE_ANNULUS_KM[1] * 1000 + A1_RADIUS_M + 5000
    region = envs.geometry().buffer(reach, 1000)

    def prep(img):
        scl = img.select("SCL")
        good = scl.eq(2).Or(scl.eq(4)).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
        return img.updateMask(good)

    comp = ee.ImageCollection(S2_SR).filterBounds(region).filterDate("2023-11-01", "2024-04-30").filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20)).map(prep).median()
    ndvi = comp.normalizedDifference(["B8", "B4"])
    ndbi = comp.normalizedDifference(["B11", "B8"])
    ndwi = comp.normalizedDifference(["B3", "B8"])
    bsi = comp.expression("((S + R) - (N + B)) / ((S + R) + (N + B))", {"S": comp.select("B11"), "R": comp.select("B4"), "N": comp.select("B8"), "B": comp.select("B2")})
    esa = ee.ImageCollection(WORLDCOVER).first().select("Map")
    static_ok = esa.neq(10).And(esa.neq(30)).And(esa.neq(40)).And(esa.neq(50)).And(esa.neq(80))
    # Same strict spectral rule as algorithms/mine_detection.py
    mine = (ndvi.lt(0.15).And(bsi.gt(0.05)).And(ndbi.gt(0.08)).And(ndwi.lt(0.05))
            .And(comp.select("B12").gt(1400)).And(comp.select("B11").divide(comp.select("B4")).gt(1.2)).And(static_ok))
    mine = mine.unmask(0).focalMin(1).focalMax(1)
    min_px = int(math.ceil(10 * 1e4 / (30 * 30)))  # 10 ha at 30 m
    keep = mine.updateMask(mine.connectedPixelCount(256, True).gte(min_px)).selfMask()
    vectors = keep.reduceToVectors(geometry=region, scale=30, geometryType="polygon", eightConnected=True, maxPixels=1e12, tileScale=8)
    vectors = vectors.map(lambda f: f.set({"area_ha": f.geometry().area(30).divide(1e4), "source": "s2_2023_24"})).filter(ee.Filter.gte("area_ha", 10))
    task = export_table(vectors, "s2_mine_patches", args.overwrite)
    if args.wait:
        wait_for([task], poll=120)


# =============================================================================
# Stage: candidates
# =============================================================================


def covariate_images(excl):
    area = ee.Image.pixelArea().divide(1e4)
    ly = lossyear()
    f2000 = forest2000()
    dem = ee.Image(DEM)
    pre = f2000.And(ly.gte(PRE_YEARS[0] - 2000)).And(ly.lte(PRE_YEARS[1] - 2000))
    valid = excl.Not()
    cov30 = ee.Image.cat([
        area.rename("a30_ha"),
        area.multiply(forest2015()).rename("f2015_ha"),
        area.multiply(forest_at_start(PRE_YEARS[0])).rename("fpre_ha"),
        area.multiply(pre).rename("losspre_ha"),
        area.multiply(ee.Terrain.slope(dem)).rename("slope_x"),
        area.multiply(dem.select("elevation")).rename("elev_x"),
    ]).updateMask(valid)
    cov100_5 = ee.Image.cat([
        area.rename("a100_ha"),
        area.multiply(highway_distance()).rename("hwy_x"),
        area.multiply(settlement_distance()).rename("sett_x"),
        area.multiply(protected_2015()).rename("pa_ha"),
    ]).updateMask(valid)
    built = ee.Image(GHSL_BUILT_2015).select("built_surface").unmask(0).divide(1e4).clamp(0, 1)
    cov100_10 = ee.Image.cat([
        area.rename("a100w_ha"), area.multiply(built).rename("built_ha"), area.multiply(water2015()).rename("water_ha"),
    ]).updateMask(valid)
    return cov30, cov100_5, cov100_10


def candidate_points(env, r_m: float, annulus_km, seed: int, round_: int, mine_id: str):
    outer = env.buffer(annulus_km[1] * 1000 + r_m, 200)
    inner = env.buffer(annulus_km[0] * 1000 + r_m, 200)
    pts = ee.FeatureCollection.randomPoints(outer.difference(inner, 200), N_CANDIDATES, seed, 50)

    def mk(p):
        c = p.geometry()
        xy = c.coordinates()
        return ee.Feature(c.buffer(r_m, 20), {
            "unit_id": ee.String(f"{mine_id}_r{round_}_").cat(p.id()), "mine_id": mine_id, "role": "candidate",
            "round": round_, "cx": xy.get(0), "cy": xy.get(1), "r_m": r_m,
        })

    return pts.map(mk)


def stage_candidates(args) -> None:
    init_ee()
    ensure_folder()
    mines = selected_mines(args)
    cov30, cov100_5, cov100_10 = covariate_images(exclusion_image())
    mining_fc = mining_features()
    mining_img = ee.Image(0).byte().paint(mining_fc, 1)
    area = ee.Image.pixelArea().divide(1e4)
    all_mines = ee.FeatureCollection(asset_id("mine_candidates"))
    tasks = []

    def make_cov(focal_env):
        focal = ee.Image(0).byte().paint(ee.FeatureCollection([ee.Feature(focal_env.buffer(100, 20))]), 1)
        mine_area = area.multiply(mining_img.And(focal.Not()))
        radii = sorted({r for r, _ in A1_VARIANTS})

        def cov(u):
            g = u.geometry()
            z5, z10 = ring(g, 0, 5000), ring(g, 0, 10000)
            r30 = cov30.reduceRegion(ee.Reducer.sum(), z5, crs="EPSG:4326", crsTransform=HANSEN_TRANSFORM, maxPixels=1e10, tileScale=4)
            r5 = cov100_5.reduceRegion(ee.Reducer.sum(), z5, 100, maxPixels=1e10, tileScale=4)
            r10 = cov100_10.reduceRegion(ee.Reducer.sum(), z10, 100, maxPixels=1e10, tileScale=4)
            # A1: any mine/quarry within 30 km of the pseudo-envelope (= 20 km beyond its 10 km rings),
            # ignoring the focal mine itself, which sits 30-50 km away by construction.
            others = mining_fc.filterBounds(g.buffer(A1_RADIUS_M, 200)).filter(ee.Filter.bounds(focal_env.buffer(100, 20)).Not())
            # Mapped mining area (other mines only) within each A1 radius, for the A1 variants.
            dist = ee.FeatureCollection([ee.Feature(g)]).distance(max(radii) * 1000 + 500, 50).unmask(1e9)
            a1img = ee.Image.cat([mine_area.multiply(dist.lte(r * 1000)).rename(f"a1_ha_r{r}") for r in radii])
            a1 = a1img.reduceRegion(ee.Reducer.sum(), g.buffer(max(radii) * 1000, 200), 60, maxPixels=1e10, tileScale=4)
            return (ee.Feature(u).set(r30).set(r5).set(r10).set(a1).set("a1_count", others.size())
                    .set(district_dict(g.centroid(10))).set("pipeline_version", PIPELINE_VERSION))
        return cov

    for m in sorted(mines, key=lambda r: r["mine_id"]):
        mid = m["mine_id"]
        seed = SEED + zlib.crc32(mid.encode()) % 100000  # fixed per mine, independent of run order
        area_m2 = float(m["area_km2"]) * 1e6
        r_m = math.sqrt(area_m2 / math.pi)  # pseudo-envelope: circle with the mine envelope's area
        env = ee.Feature(all_mines.filter(ee.Filter.eq("mine_id", mid)).first()).geometry()
        mine_unit = ee.Feature(env, {"unit_id": mid, "mine_id": mid, "role": "mine", "round": 0,
                                     "cx": float(m["lon"]), "cy": float(m["lat"]), "r_m": r_m})
        units = (ee.FeatureCollection([mine_unit])
                 .merge(candidate_points(env, r_m, ANNULUS_KM, seed, 1, mid))
                 .merge(candidate_points(env, r_m, WIDE_ANNULUS_KM, seed + 1, 2, mid)))
        tasks.append(export_table(units.map(make_cov(env)), f"cov_{mid}", args.overwrite))
    if args.wait:
        wait_for(tasks, poll=120)
    print("next: python research/coal_offsite/pipeline.py match")


# =============================================================================
# Stage: match (local, pure functions below are unit-tested)
# =============================================================================


def derive_covariates(row: dict) -> dict:
    """Turn raw area sums from the `candidates` export into checklist variables."""
    def ratio(a, b):
        a, b = num(row.get(a)), num(row.get(b))
        return None if a is None or not b else a / b

    out = dict(row)
    f = ratio("f2015_ha", "a30_ha")
    out["forest2015_pct"] = None if f is None else 100 * f
    out["slope_mean"] = ratio("slope_x", "a30_ha")
    out["elev_mean"] = ratio("elev_x", "a30_ha")
    out["dist_highway_m"] = ratio("hwy_x", "a100_ha")
    out["dist_settlement_m"] = ratio("sett_x", "a100_ha")
    out["pa_frac"] = ratio("pa_ha", "a100_ha")
    out["built_frac"] = ratio("built_ha", "a100w_ha")
    out["water_frac"] = ratio("water_ha", "a100w_ha")
    years = PRE_YEARS[1] - PRE_YEARS[0] + 1
    pre = ratio("losspre_ha", "fpre_ha")
    out["pretrend_pct_yr"] = None if pre is None else 100 * pre / years
    pa = out["pa_frac"]
    out["pa_cat"] = None if pa is None else ("none" if pa < PA_BREAKS[0] else "partial" if pa < PA_BREAKS[1] else "mostly")
    out["a1_count"] = num(row.get("a1_count"))
    for r, _ in A1_VARIANTS:
        out[f"a1_ha_r{r}"] = num(row.get(f"a1_ha_r{r}"))
    return out


def sector_of(mine: dict, cand: dict) -> tuple[float, int]:
    lat0 = math.radians(float(mine["cy"]))
    dx = (float(cand["cx"]) - float(mine["cx"])) * math.cos(lat0)
    dy = float(cand["cy"]) - float(mine["cy"])
    bearing = (math.degrees(math.atan2(dx, dy)) + 360) % 360
    return bearing, int(bearing // (360 / N_SECTORS)) % N_SECTORS


def evaluate_candidate(c: dict, m: dict, allowed_districts: set, b4_tol: float, a1=None) -> dict:
    """Return {criterion: True(pass)/False(fail)} for checklist A, B, C."""
    def within(key, tol, relative=False):
        a, b = c.get(key), m.get(key)
        if a is None or b is None:
            return False
        return abs(a - b) <= (tol * abs(b) if relative else tol)

    res = {
        "DATA": all(c.get(k) is not None for _, k in MATCH_VARS) and c.get("pretrend_pct_yr") is not None,
        "A1": (c.get("a1_count") == 0) if a1 is None else (c.get(f"a1_ha_r{a1[0]}") is not None and c[f"a1_ha_r{a1[0]}"] <= a1[1]),
        "A3": c.get("built_frac") is not None and c["built_frac"] <= A3_BUILT_MAX,
        "A5": c.get("water_frac") is not None and c["water_frac"] <= A5_WATER_MAX,
        "B1": within("forest2015_pct", TOL["B1"]),
        "B2": within("slope_mean", TOL["B2"]),
        "B3": within("elev_mean", TOL["B3"]),
        "B4a": within("dist_highway_m", b4_tol, relative=True),
        "B4b": within("dist_settlement_m", b4_tol, relative=True),
        "B8": c.get("pa_cat") is not None and c.get("pa_cat") == m.get("pa_cat"),
        "B9": (c.get("state"), c.get("district")) in allowed_districts,
    }
    pc, pm = c.get("pretrend_pct_yr"), m.get("pretrend_pct_yr")
    if pc is None or pm is None:
        res["C1"] = False
    else:
        res["C1"] = (pc < PRETREND_LOW and pm < PRETREND_LOW) or abs(pc - pm) <= PRETREND_REL * abs(pm)
    return res


def mahalanobis(mine_vec, pool, rank):
    """Distance of `rank` rows to the mine, variables standardised on the candidate pool."""
    pool, rank, mine_vec = np.asarray(pool, float), np.asarray(rank, float), np.asarray(mine_vec, float)
    mu = pool.mean(axis=0)
    sd = pool.std(axis=0, ddof=1) if len(pool) > 1 else np.ones(pool.shape[1])
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    z = (pool - mu) / sd
    cov = np.cov(z, rowvar=False) if len(pool) > 2 else np.eye(pool.shape[1])
    inv = np.linalg.pinv(np.atleast_2d(cov))
    d = (rank - mu) / sd - (mine_vec - mu) / sd
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, inv, d), 0))


def pick_controls(mine: dict, cands: list[dict], allowed: set, b4_tol: float, a1=None):
    """Apply A-C, rank passers by Mahalanobis distance, keep <=10 with <=3 per sector."""
    keys = [k for _, k in MATCH_VARS]
    fails = Counter()
    passers = []
    for c in cands:
        res = evaluate_candidate(c, mine, allowed, b4_tol, a1)
        c["checks"] = res
        for k, v in res.items():
            if not v:
                fails[k] += 1
        if all(res.values()):
            passers.append(c)
    pool = [c for c in cands if all(c.get(k) is not None for k in keys)]
    if passers and pool:
        d = mahalanobis([mine[k] for k in keys], [[c[k] for k in keys] for c in pool], [[c[k] for k in keys] for c in passers])
        for c, di in zip(passers, d):
            c["mahalanobis"] = float(di)
    chosen, per_sector = [], Counter()
    for c in sorted(passers, key=lambda c: c["mahalanobis"]):
        if len(chosen) >= MAX_CONTROLS:
            break
        if per_sector[c["sector"]] >= MAX_PER_SECTOR:
            continue
        per_sector[c["sector"]] += 1
        chosen.append(c)
    w = np.array([1 / (1 + c["mahalanobis"]) for c in chosen])
    for c, wi in zip(chosen, w / w.sum() if len(w) else w):
        c["weight"] = float(wi)
        c["weight_equal"] = 1 / len(chosen)
    return chosen, passers, fails, pool


def select_for_mine(mine: dict, cands: list[dict], allowed: set, a1=None) -> tuple[list[dict], dict, list[dict]]:
    """Full pre-specified selection sequence with the two fallbacks; returns (controls, log, pool)."""
    for c in cands:
        c["bearing"], c["sector"] = sector_of(mine, c)
    log = {"mine_id": mine["mine_id"], "a1_variant": "as_written" if a1 is None else f"r{a1[0]}km_tol{a1[1]}ha", "widened": 0, "relaxed_B4": 0}
    round1 = [c for c in cands if int(float(c.get("round", 1))) == 1]
    steps = [("30-50km", round1, TOL["B4"]), ("30-60km", cands, TOL["B4"]), ("30-60km+B4_75", cands, B4_RELAXED)]
    for step, pool_c, tol in steps:
        chosen, passers, fails, pool = pick_controls(mine, [dict(c) for c in pool_c], allowed, tol, a1)
        log[f"n_pass_{step}"] = len(passers)
        log.update({"step": step, "n_generated": len(pool_c), "n_pass": len(passers), "n_selected": len(chosen),
                    **{f"fail_{k}": fails.get(k, 0) for k in ["DATA", "A1", "A3", "A5", "B1", "B2", "B3", "B4a", "B4b", "B8", "B9", "C1"]}})
        if step == "30-60km":
            log["widened"] = 1
        if step.endswith("B4_75"):
            log["relaxed_B4"] = 1
        if len(chosen) >= MIN_CONTROLS:
            log["status"] = "ok"
            return chosen, log, pool
    log["status"] = "insufficient_controls"
    return chosen, log, pool


def balance_rows(mine: dict, chosen: list[dict], pool: list[dict]) -> list[dict]:
    rows = []
    for code, key in MATCH_VARS:
        vals = [c[key] for c in pool if c.get(key) is not None]
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        wmean = sum(c["weight"] * c[key] for c in chosen) if chosen else None
        emean = sum(c[key] for c in chosen) / len(chosen) if chosen else None
        smd = None if wmean is None or not sd else (mine[key] - wmean) / sd
        smd_eq = None if emean is None or not sd else (mine[key] - emean) / sd
        rows.append({"mine_id": mine["mine_id"], "variable": code, "name": key, "mine": mine[key], "control_wmean": wmean,
                     "control_mean": emean, "pool_sd": sd, "smd": smd, "smd_equal_w": smd_eq,
                     "balanced": None if smd is None else int(abs(smd) < SMD_OK)})
    return rows


def pooled_balance(mines: list[dict], controls_by_mine: dict) -> list[dict]:
    rows = []
    for code, key in MATCH_VARS:
        mv = [m[key] for m in mines if controls_by_mine.get(m["mine_id"])]
        cw = [sum(c["weight"] * c[key] for c in controls_by_mine[m["mine_id"]]) for m in mines if controls_by_mine.get(m["mine_id"])]
        allc = [c[key] for m in mines for c in controls_by_mine.get(m["mine_id"], [])]
        if len(mv) < 2 or len(allc) < 2:
            continue
        sd = math.sqrt((np.var(mv, ddof=1) + np.var(allc, ddof=1)) / 2)
        smd = (np.mean(mv) - np.mean(cw)) / sd if sd else None
        rows.append({"mine_id": "POOLED", "variable": code, "name": key, "mine": float(np.mean(mv)), "control_wmean": float(np.mean(cw)),
                     "pool_sd": sd, "smd": smd, "balanced": None if smd is None else int(abs(smd) < SMD_OK)})
    return rows


def neighbour_districts(state: str, district: str) -> set:
    d = districts_fc().filter(ee.Filter.And(ee.Filter.eq(STATE_FIELD, state), ee.Filter.eq(DISTRICT_FIELD, district)))
    near = districts_fc().filterBounds(d.geometry().buffer(500, 100))
    names = near.aggregate_array(DISTRICT_FIELD).getInfo()
    states = near.aggregate_array(STATE_FIELD).getInfo()
    return {(s, n) for s, n in zip(states, names)} | {(state, district)}


def choose_a1_variant(mines_data: list[tuple[dict, list[dict], set]]):
    """Run the full selection under each A1 variant (strictest first); keep the first that leaves
    >= A1_MIN_MINES mines with >= MIN_CONTROLS controls. Returns (variant, results, summary rows)."""
    summary, best = [], None
    for v in A1_VARIANTS:
        results = [select_for_mine(mine, [dict(c) for c in cands], allowed, v) for mine, cands, allowed in mines_data]
        n_ok = sum(1 for _, log, _ in results if log["status"] == "ok")
        summary.append({"variant": f"r{v[0]}km_tol{v[1]}ha", "radius_km": v[0], "tolerance_ha": v[1], "mines_ok": n_ok,
                        "controls_total": sum(len(ch) for ch, log, _ in results if log["status"] == "ok")})
        if best is None or n_ok > best[2]:
            best = (v, results, n_ok)
        if n_ok >= A1_MIN_MINES:
            return v, results, summary, True
    return best[0], best[1], summary, False


def stage_match(args) -> None:
    init_ee()
    mines = selected_mines(args)
    nbr_cache, mines_data = {}, []
    for m in mines:
        mid = m["mine_id"]
        aid = asset_id(f"cov_{mid}")
        if not asset_exists(aid):
            print(f"skip {mid}: {aid} missing (run candidates)")
            continue
        rows = [derive_covariates(r) for r in fetch_rows(ee.FeatureCollection(aid).map(lambda f: ee.Feature(None, f.toDictionary())))]
        mine = next(r for r in rows if r["role"] == "mine")
        if num(mine.get("pipeline_version")) != PIPELINE_VERSION:
            sys.exit(f"{aid} was made by an older version of this script; re-run `candidates --overwrite` first.")
        key = (mine["state"], mine["district"])
        if key not in nbr_cache:
            nbr_cache[key] = neighbour_districts(*key)
        mines_data.append((mine, [r for r in rows if r["role"] == "candidate"], nbr_cache[key]))

    variant, results, summary, met = choose_a1_variant(mines_data)
    for row in summary:
        row["chosen"] = int(row["variant"] == f"r{variant[0]}km_tol{variant[1]}ha")
        print(f"A1 {row['variant']:16s}: {row['mines_ok']} mines with >= {MIN_CONTROLS} controls")
    print(f"A1 variant used: r{variant[0]}km_tol{variant[1]}ha" + ("" if met else f"  (no variant reached {A1_MIN_MINES} mines; using the best)"))

    logs, screened, controls, balance = [], [], [], []
    controls_by_mine, mine_rows = {}, []
    for (mine, cands, allowed), (chosen, log, pool) in zip(mines_data, results):
        mid = mine["mine_id"]
        log.update({"state": mine["state"], "district": mine["district"]})
        logs.append(log)
        mine_rows.append(mine)
        ok = log["status"] == "ok"
        controls_by_mine[mid] = chosen if ok else []
        chosen_ids = {c["unit_id"] for c in chosen}
        final_tol = B4_RELAXED if log["relaxed_B4"] else TOL["B4"]
        final_pool = cands if log["widened"] else [c for c in cands if int(float(c["round"])) == 1]
        for c in final_pool:
            res = evaluate_candidate(c, mine, allowed, final_tol, variant)
            screened.append({"mine_id": mid, "unit_id": c["unit_id"], "round": c["round"], "cx": c["cx"], "cy": c["cy"],
                             **{k: c.get(k) for _, k in MATCH_VARS}, "pretrend_pct_yr": c.get("pretrend_pct_yr"),
                             "built_frac": c.get("built_frac"), "water_frac": c.get("water_frac"), "pa_cat": c.get("pa_cat"),
                             "a1_count": c.get("a1_count"), **{f"a1_ha_r{r}": c.get(f"a1_ha_r{r}") for r, _ in A1_VARIANTS},
                             "state": c.get("state"), "district": c.get("district"),
                             **{f"pass_{k}": int(v) for k, v in res.items()}, "pass_all": int(all(res.values())),
                             "selected": int(ok and c["unit_id"] in chosen_ids)})
        if ok:
            for rank, c in enumerate(chosen, 1):
                controls.append({"mine_id": mid, "unit_id": c["unit_id"], "rank": rank, "mahalanobis": c["mahalanobis"],
                                 "weight": c["weight"], "weight_equal": c["weight_equal"], "sector": c["sector"],
                                 "bearing": round(c["bearing"], 1), "cx": c["cx"], "cy": c["cy"], "r_m": c["r_m"],
                                 "state": c["state"], "district": c["district"]})
            balance += balance_rows(mine, chosen, pool)
        print(f"{mid}: {log['n_pass']} pass, {log['n_selected']} selected ({log['step']}, {log['status']})")
    balance += pooled_balance(mine_rows, controls_by_mine)
    write_csv(OUT_DIR / "a1_variants.csv", summary)
    write_csv(OUT_DIR / "selection_log.csv", logs)
    write_csv(OUT_DIR / "candidates_screened.csv", screened)
    write_csv(OUT_DIR / "controls_selected.csv", controls)
    write_csv(OUT_DIR / "balance_table.csv", balance)
    write_csv(OUT_DIR / "mine_covariates.csv", [{k: v for k, v in r.items() if k != "checks"} for r in mine_rows])
    n_ok = sum(1 for l in logs if l["status"] == "ok")
    print(f"{n_ok} mines go forward to extraction (mines with fewer than {MIN_CONTROLS} controls are dropped)")
    if n_ok == 0:
        sys.exit(1)
    print("next: python research/coal_offsite/pipeline.py extract")


# =============================================================================
# Stage: extract
# =============================================================================


def loss_stack():
    area = ee.Image.pixelArea().divide(1e4)
    ly = lossyear()
    f00 = forest2000()
    nd = ndvi_loss_year()
    bands = [area.rename("area_ha"), area.multiply(f00).rename("f2000_ha"), area.multiply(forest2015()).rename("f2015_ha")]
    bands += [area.multiply(f00.And(ly.eq(y - 2000))).rename(f"hl_{y}") for y in range(HANSEN_FIRST, HANSEN_LAST + 1)]
    for y in STUDY_YEARS:
        hit = nd.eq(y)
        confirmed = hit.And(ly.gt(0)).And(ly.gte(y - 2000 - CONFIRM_WINDOW)).And(ly.lte(y - 2000 + CONFIRM_WINDOW))
        bands += [area.multiply(hit).rename(f"nd_{y}"), area.multiply(confirmed).rename(f"cf_{y}")]
    return ee.Image.cat(bands)


def zone_features(units):
    keys = ["unit_id", "mine_id", "role"]
    def zone(geom, u, name, a, b):
        return ee.Feature(ee.Feature(geom).copyProperties(u, keys)).set({"zone": name, "inner_m": a, "outer_m": b})

    d = units.map(lambda u: zone(u.geometry(), u, "D", 0, 0))

    def rings_of(u):
        g = u.geometry()
        return ee.FeatureCollection([zone(ring(g, a, b), u, name, a, b) for name, a, b in RINGS])

    return ee.FeatureCollection(d), units.map(rings_of).flatten()


def stage_extract(args) -> None:
    init_ee()
    ensure_folder()
    controls = read_csv(OUT_DIR / "controls_selected.csv")
    by_mine = defaultdict(list)
    for c in controls:
        by_mine[c["mine_id"]].append(c["unit_id"])
    excl = exclusion_image()
    stack = loss_stack()
    ring_stack = stack.updateMask(excl.Not()).addBands(ee.Image.pixelArea().divide(1e4).multiply(excl).rename("excluded_ha"))

    def reducer(img):
        def fn(z):
            vals = img.reduceRegion(ee.Reducer.sum(), z.geometry(), crs="EPSG:4326", crsTransform=HANSEN_TRANSFORM, maxPixels=1e10, tileScale=4)
            return ee.Feature(z.geometry().centroid(10), z.toDictionary()).set(vals)  # table assets need a geometry
        return fn

    tasks = []
    for m in selected_mines(args):
        mid = m["mine_id"]
        if mid not in by_mine:
            print(f"skip {mid}: no controls selected")
            continue
        units = ee.FeatureCollection(asset_id(f"cov_{mid}")).filter(ee.Filter.inList("unit_id", [mid] + by_mine[mid]))
        d, r = zone_features(units)
        out = d.map(reducer(stack)).merge(r.map(reducer(ring_stack)))
        tasks.append(export_table(out, f"loss_{mid}", args.overwrite))
    if args.wait:
        wait_for(tasks, poll=120)
    print("next: python research/coal_offsite/pipeline.py collect")


# =============================================================================
# Stage: collect (local)
# =============================================================================


def stage_collect(args) -> None:
    init_ee()
    weights = {c["unit_id"]: c["weight"] for c in read_csv(OUT_DIR / "controls_selected.csv")}
    rows = []
    for m in selected_mines(args):
        aid = asset_id(f"loss_{m['mine_id']}")
        if not asset_exists(aid):
            print(f"skip {m['mine_id']}: {aid} missing")
            continue
        for r in fetch_rows(ee.FeatureCollection(aid)):
            r["weight"] = 1.0 if r["role"] == "mine" else weights.get(r["unit_id"], "")
            r["expansion_year"] = m.get("expansion_year", "")
            r["env_area_ha"] = (num(m.get("area_km2")) or 0) * 100
            r["footprint_growth_ha"] = m.get("op_change_ha", "")
            rows.append(r)
    first = ["mine_id", "unit_id", "role", "weight", "zone", "inner_m", "outer_m", "expansion_year", "env_area_ha",
             "footprint_growth_ha", "area_ha", "excluded_ha", "f2000_ha", "f2015_ha"]
    yearly = [f"hl_{y}" for y in range(HANSEN_FIRST, HANSEN_LAST + 1)] + [f"{p}_{y}" for p in ("nd", "cf") for y in STUDY_YEARS]
    rows.sort(key=lambda r: (r["mine_id"], r["role"] != "mine", r["unit_id"], ZONES.index(r["zone"])))
    write_csv(OUT_DIR / "forest_loss_by_zone.csv", rows, first + yearly)


# =============================================================================
# Stage: validation
# =============================================================================


def stage_validation(args) -> None:
    init_ee()
    controls = read_csv(OUT_DIR / "controls_selected.csv")
    by_mine = defaultdict(list)
    for c in controls:
        by_mine[c["mine_id"]].append(c["unit_id"])
    parts = [ee.FeatureCollection(asset_id(f"cov_{mid}")).filter(ee.Filter.inList("unit_id", [mid] + ids)) for mid, ids in by_mine.items()]
    units = parts[0]
    for p in parts[1:]:
        units = units.merge(p)

    def buffered(fc, dist):
        return fc.map(lambda u: u.buffer(dist, 50))

    def zone_img(fc):
        img = ee.Image(0).byte()
        for code, dist in ((5, 10000), (4, 5000), (3, 2000), (2, 1000)):  # paint outer -> inner
            img = img.paint(buffered(fc, dist), code)
        return img.paint(fc, 1)  # 1 = D, 2..5 = R1..R4

    zm = zone_img(units.filter(ee.Filter.eq("role", "mine")))
    zc = zone_img(units.filter(ee.Filter.eq("role", "candidate")))
    code = ee.Image(0).where(zc.gt(0), zc.add(20)).where(zm.gt(0), zm.add(10))  # 11-15 mine, 21-25 control
    ly = lossyear()
    nd = ndvi_loss_year()
    hl = forest2000().And(ly.gte(STUDY_YEARS[0] - 2000)).And(ly.lte(HANSEN_LAST - 2000))
    cls = ee.Image(0).where(forest2015().And(ly.eq(0)).And(nd.eq(0)), 3).where(nd.gt(0).And(hl.Not()), 2).where(hl, 1)
    valid = exclusion_image().Not().Or(code.mod(10).eq(1))
    stratum = code.multiply(10).add(cls).updateMask(code.gt(0).And(cls.gt(0)).And(valid)).rename("stratum").int()
    # stratum = role(1 mine, 2 control) * 100 + zone(1 D .. 5 R4) * 10 + class(1 Hansen loss, 2 NDVI-only loss, 3 stable forest)
    values, points = [], []
    for role in (1, 2):
        for zone in range(1, 6):
            for c in (1, 2, 3):
                values.append(role * 100 + zone * 10 + c)
                points.append(VAL_POINTS_STABLE if c == 3 else VAL_POINTS_LOSS)
    region = units.map(lambda u: u.buffer(10000, 100)).union(100).geometry()
    sample = stratum.addBands([ly.rename("hansen_lossyear"), nd]).stratifiedSample(
        numPoints=0, classBand="stratum", region=region, scale=30, seed=SEED, classValues=values, classPoints=points,
        geometries=True, tileScale=8)
    buffered = units.map(lambda u: u.buffer(10000, 100))
    zone_names = ee.Dictionary({"1": "D", "2": "R1", "3": "R2", "4": "R3", "5": "R4"})
    cls_names = ee.Dictionary({"1": "hansen_loss", "2": "ndvi_only_loss", "3": "stable_forest"})

    def annotate(p):
        s = ee.Number(p.get("stratum"))
        hit = ee.Feature(buffered.filterBounds(p.geometry()).first())
        xy = p.geometry().coordinates()
        ly_v = ee.Number(p.get("hansen_lossyear"))
        return p.set({
            "role": ee.Algorithms.If(s.divide(100).floor().eq(1), "mine", "control"),
            "zone": zone_names.get(s.divide(10).floor().mod(10).toInt().format()),
            "loss_class": cls_names.get(s.mod(10).toInt().format()),
            "hansen_year": ee.Algorithms.If(ly_v.gt(0), ly_v.add(2000), ""),
            "unit_id": hit.get("unit_id"), "mine_id": hit.get("mine_id"), "lon": xy.get(0), "lat": xy.get(1),
            "driver_label": "", "imagery_date": "", "confidence": "", "interpreter": "", "notes": "",
        })

    sample = sample.map(annotate)
    sel = ["stratum", "mine_id", "unit_id", "role", "zone", "loss_class", "hansen_year", "ndvi_year", "lon", "lat",
           "driver_label", "imagery_date", "confidence", "interpreter", "notes"]
    tasks = []
    for fmt in ("CSV",):  # KML export timed out on the full sample; the CSV has lon/lat for Google Earth
        t = ee.batch.Export.table.toDrive(collection=sample, description=f"validation_sample_{fmt.lower()}", folder=DRIVE_FOLDER,
                                          fileFormat=fmt, selectors=sel if fmt == "CSV" else None)
        t.start()
        tasks.append(t)
        print(f"started validation_sample_{fmt.lower()} -> Google Drive/{DRIVE_FOLDER}")
    if args.wait:
        wait_for(tasks, poll=120)


# =============================================================================
# Stage: summarize (local)
# =============================================================================


def forest_start(row: dict, year: int):
    f = num(row.get("f2000_ha"))
    if f is None:
        return None
    return f - sum(num(row.get(f"hl_{y}")) or 0 for y in range(HANSEN_FIRST, year))


def period_rate(row: dict, metric: str, years) -> float | None:
    """% of forest present at the start of the period lost during it."""
    base = forest_start(row, years[0])
    if not base:
        return None
    return 100 * sum(num(row.get(f"{metric}_{y}")) or 0 for y in years) / base


def bootstrap_ci(vals, n=2000, seed=SEED):
    vals = np.asarray([v for v in vals if v is not None], float)
    if len(vals) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n, len(vals)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_rows(rows: list[dict], metric: str = "hl"):
    """Attributable loss by mine x zone over the study period: mine minus weighted controls (main) and
    mine minus the plain average of its controls (equal weights, the robustness check)."""
    by = defaultdict(lambda: {"mine": None, "controls": []})
    for r in rows:
        key = (r["mine_id"], r["zone"])
        if r["role"] == "mine":
            by[key]["mine"] = r
        else:
            by[key]["controls"].append(r)
    out = []
    for (mid, zone), g in sorted(by.items()):
        m = g["mine"]
        if m is None or not g["controls"]:
            continue
        mr = period_rate(m, metric, STUDY_YEARS)
        cs = [(num(c["weight"]) or 0, period_rate(c, metric, STUDY_YEARS)) for c in g["controls"]]
        cs = [(w, v) for w, v in cs if v is not None]
        if mr is None or not cs or sum(w for w, _ in cs) == 0:
            continue
        cr = sum(w * v for w, v in cs) / sum(w for w, _ in cs)
        ce = sum(v for _, v in cs) / len(cs)
        base = forest_start(m, STUDY_YEARS[0])
        raw = sum(num(m.get(f"{metric}_{y}")) or 0 for y in STUDY_YEARS)
        out.append({"metric": metric, "mine_id": mid, "zone": zone, "mine_forest2015_ha": base, "mine_loss_ha": raw,
                    "mine_rate_pct": mr, "control_rate_pct": cr, "control_rate_eq_pct": ce,
                    "diff_pp": mr - cr, "diff_eq_pp": mr - ce,
                    "attributable_ha": (mr - cr) / 100 * base, "attributable_eq_ha": (mr - ce) / 100 * base,
                    "n_controls": len(cs)})
    return out


def stage_summarize(args) -> None:
    rows = read_csv(OUT_DIR / "forest_loss_by_zone.csv")
    per_mine, profile, ratios, events = [], [], [], []
    for metric in ("hl", "nd", "cf"):
        pm = summarize_rows(rows, metric)
        per_mine += pm
        reach_open = True
        for zone in ZONES:
            zr = [r for r in pm if r["zone"] == zone]
            diffs = [r["diff_pp"] for r in zr]
            diffs_eq = [r["diff_eq_pp"] for r in zr]
            lo, hi = bootstrap_ci(diffs)
            lo_eq, hi_eq = bootstrap_ci(diffs_eq)
            avg = lambda k: float(np.mean([r[k] for r in zr])) if zr else None
            excl0 = lo is not None and lo > 0
            if zone != "D":
                reach_open = reach_open and excl0
            profile.append({"metric": metric, "zone": zone, "n_mines": len(diffs),
                            "mine_loss_pct": avg("mine_rate_pct"), "control_loss_pct": avg("control_rate_pct"),
                            "control_loss_eq_pct": avg("control_rate_eq_pct"),
                            "mean_diff_pp": avg("diff_pp"), "ci95_lo": lo, "ci95_hi": hi,
                            "mean_diff_eq_pp": avg("diff_eq_pp"), "ci95_lo_eq": lo_eq, "ci95_hi_eq": hi_eq,
                            "ci_excludes_zero": int(excl0),
                            "within_reach": int(reach_open) if zone != "D" else "",
                            "attributable_ha_total": sum(r["attributable_ha"] for r in pm if r["zone"] == zone)})
        mine_info = {r["mine_id"]: r for r in rows if r["role"] == "mine" and r["zone"] == "D"}
        mrows = []
        for mid in sorted({r["mine_id"] for r in pm}):
            direct = next((r["mine_loss_ha"] for r in pm if r["mine_id"] == mid and r["zone"] == "D"), None)
            off = sum(r["attributable_ha"] for r in pm if r["mine_id"] == mid and r["zone"] != "D")
            env = num(mine_info.get(mid, {}).get("env_area_ha"))
            grow = num(mine_info.get(mid, {}).get("footprint_growth_ha"))
            mrows.append({"metric": metric, "mine_id": mid, "direct_loss_ha": direct, "offsite_attributable_ha": off,
                          "envelope_ha": env, "footprint_growth_ha": grow,
                          "offsite_to_direct": off / direct if direct else None,
                          "offsite_per_envelope_ha": off / env if env else None,
                          "offsite_per_footprint_growth_ha": off / grow if grow else None})
        ratios += mrows
        tot = {k: sum(r[k] or 0 for r in mrows) for k in ("direct_loss_ha", "offsite_attributable_ha", "envelope_ha", "footprint_growth_ha")}
        ratios.append({"metric": metric, "mine_id": "POOLED", **tot,
                       "offsite_to_direct": tot["offsite_attributable_ha"] / tot["direct_loss_ha"] if tot["direct_loss_ha"] else None,
                       "offsite_per_envelope_ha": tot["offsite_attributable_ha"] / tot["envelope_ha"] if tot["envelope_ha"] else None,
                       "offsite_per_footprint_growth_ha": tot["offsite_attributable_ha"] / tot["footprint_growth_ha"] if tot["footprint_growth_ha"] else None})

    # Event time (Hansen, R1-R3 combined): annual rate mine - weighted controls, by years since expansion.
    near = {"R1", "R2", "R3"}
    years = list(range(PRE_YEARS[0], HANSEN_LAST + 1))
    by_mine = defaultdict(list)
    for r in rows:
        if r["zone"] in near:
            by_mine[r["mine_id"]].append(r)
    for mid, rs in by_mine.items():
        e = num(rs[0].get("expansion_year"))
        if e is None:
            continue
        for y in years:
            def rate(group):
                loss = sum(num(r.get(f"hl_{y}")) or 0 for r in group)
                base = sum(forest_start(r, y) or 0 for r in group)
                return 100 * loss / base if base else None
            mrate = rate([r for r in rs if r["role"] == "mine"])
            ctrl = defaultdict(list)
            for r in rs:
                if r["role"] != "mine":
                    ctrl[r["unit_id"]].append(r)
            cw = [(num(g[0]["weight"]) or 0, rate(g)) for g in ctrl.values()]
            cw = [(w, v) for w, v in cw if v is not None]
            if mrate is None or not cw or not sum(w for w, _ in cw):
                continue
            crate = sum(w * v for w, v in cw) / sum(w for w, _ in cw)
            events.append({"mine_id": mid, "expansion_year": int(e), "year": y, "event_time": y - int(e),
                           "mine_rate_pct": mrate, "control_rate_pct": crate, "diff_pp": mrate - crate})
    pooled_events = []
    for k in sorted({ev["event_time"] for ev in events}):
        d = [ev["diff_pp"] for ev in events if ev["event_time"] == k]
        lo, hi = bootstrap_ci(d)
        pooled_events.append({"event_time": k, "n_mines": len(d), "mean_diff_pp": float(np.mean(d)), "ci95_lo": lo, "ci95_hi": hi})

    write_csv(OUT_DIR / "attributable_by_mine_zone.csv", per_mine)
    write_csv(OUT_DIR / "distance_profile.csv", profile)
    write_csv(OUT_DIR / "offsite_vs_direct.csv", ratios)
    write_csv(OUT_DIR / "event_time_by_mine.csv", events)
    write_csv(OUT_DIR / "event_time_pooled.csv", pooled_events)
    print("metrics: hl = Hansen, nd = NDVI-drop algorithm, cf = NDVI drop confirmed by Hansen")


# =============================================================================
# Stage: status
# =============================================================================


def stage_cancel(args) -> None:
    """Cancel this pipeline's queued/running Earth Engine tasks (before re-running stages with --overwrite)."""
    init_ee()
    prefixes = ("mine_candidates", "s2_mine_patches", "cov_", "loss_", "validation_sample")
    n = 0
    for t in ee.data.getTaskList():
        if t.get("state") in ("READY", "RUNNING") and t.get("description", "").startswith(prefixes):
            ee.data.cancelTask(t["id"])
            n += 1
            print(f"cancelled {t['description']}")
    print(f"{n} task(s) cancelled")


def stage_status(args) -> None:
    init_ee()
    for t in ee.data.getTaskList()[:25]:
        print(f"{t.get('state', ''):10s} {t.get('description', '')[:50]:50s} {t.get('error_message', '')}")


# =============================================================================
# CLI
# =============================================================================

STAGES = {
    "check": stage_check, "mines": stage_mines, "select": stage_select, "s2mines": stage_s2mines,
    "candidates": stage_candidates, "match": stage_match, "extract": stage_extract, "collect": stage_collect,
    "validation": stage_validation, "summarize": stage_summarize, "status": stage_status, "cancel": stage_cancel,
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--wait", action="store_true", help="block until the Earth Engine tasks finish")
    p.add_argument("--overwrite", action="store_true", help="delete and re-export existing assets")
    p.add_argument("--only", help="comma-separated mine_ids to run (testing)")
    p.add_argument("--limit", type=int, help="run only the first N selected mines (testing)")
    p.add_argument("--n", type=int, help=f"number of mines to select (default {N_MINES})")
    args = p.parse_args(argv)
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
