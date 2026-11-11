"""Offline tests for the coal offsite-loss pipeline's selection and summary logic (no Earth Engine calls)."""

import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("coal_pipeline", ROOT / "research" / "coal_offsite" / "pipeline.py")
P = importlib.util.module_from_spec(spec)
sys.modules["coal_pipeline"] = P
spec.loader.exec_module(P)

ALLOWED = {("Chhattisgarh", "Korba"), ("Chhattisgarh", "Bilaspur")}


def raw(**kw):
    """Raw export row whose derived covariates equal the given values (areas in ha)."""
    a = 1000.0
    base = {
        "a30_ha": a, "a100_ha": a, "a100w_ha": a,
        "f2015_ha": kw.get("forest", 40) / 100 * a, "slope_x": kw.get("slope", 5) * a, "elev_x": kw.get("elev", 300) * a,
        "hwy_x": kw.get("hwy", 4000) * a, "sett_x": kw.get("sett", 8000) * a, "pa_ha": kw.get("pa", 0) * a,
        "built_ha": kw.get("built", 0.02) * a, "water_ha": kw.get("water", 0.02) * a,
        "fpre_ha": 500.0, "losspre_ha": kw.get("pre", 0.5) / 100 * 4 * 500.0, "a1_count": kw.get("a1", 0),
        "state": kw.get("state", "Chhattisgarh"), "district": kw.get("district", "Korba"),
        "unit_id": kw.get("uid", "u"), "role": kw.get("role", "candidate"), "round": kw.get("round", 1),
        "cx": kw.get("cx", 82.6), "cy": kw.get("cy", 22.6), "r_m": 1000, "mine_id": "M1",
    }
    return P.derive_covariates(base)


def mine():
    m = raw(role="mine", uid="M1", cx=82.6, cy=22.3)
    m["mine_id"] = "M1"
    return m


def test_derive_covariates():
    r = raw(forest=40, pre=0.5, pa=0.3)
    assert math.isclose(r["forest2015_pct"], 40)
    assert math.isclose(r["pretrend_pct_yr"], 0.5)
    assert r["pa_cat"] == "partial"
    assert raw(pa=0.0)["pa_cat"] == "none" and raw(pa=0.7)["pa_cat"] == "mostly"


def test_checklist_rules():
    m = mine()
    ok = raw()
    assert all(P.evaluate_candidate(ok, m, ALLOWED, 0.5).values())
    assert not P.evaluate_candidate(raw(a1=1), m, ALLOWED, 0.5)["A1"]
    assert not P.evaluate_candidate(raw(built=0.06), m, ALLOWED, 0.5)["A3"]
    assert not P.evaluate_candidate(raw(water=0.11), m, ALLOWED, 0.5)["A5"]
    assert not P.evaluate_candidate(raw(forest=51), m, ALLOWED, 0.5)["B1"]
    assert not P.evaluate_candidate(raw(slope=8.5), m, ALLOWED, 0.5)["B2"]
    assert not P.evaluate_candidate(raw(elev=460), m, ALLOWED, 0.5)["B3"]
    assert not P.evaluate_candidate(raw(hwy=6500), m, ALLOWED, 0.5)["B4a"]
    assert P.evaluate_candidate(raw(hwy=6500), m, ALLOWED, 0.75)["B4a"]  # relaxed tolerance
    assert not P.evaluate_candidate(raw(pa=0.6), m, ALLOWED, 0.5)["B8"]
    assert not P.evaluate_candidate(raw(district="Ranchi", state="Jharkhand"), m, ALLOWED, 0.5)["B9"]
    assert not P.evaluate_candidate(raw(pre=1.0), m, ALLOWED, 0.5)["C1"]  # mine 0.5 %/yr, +100 %


def test_pretrend_low_rate_rule():
    m = raw(role="mine", pre=0.05)
    assert P.evaluate_candidate(raw(pre=0.15), m, ALLOWED, 0.5)["C1"]  # both below 0.2 %/yr


def test_sector_cap_max_controls_and_weights():
    m = mine()
    cands = []
    for i in range(30):  # all due north -> one sector
        cands.append(raw(uid=f"n{i}", cx=82.6, cy=22.7 + i * 0.001, forest=40 + i * 0.1))
    for i in range(12):  # spread around the compass
        ang = math.radians(i * 30 + 5)
        cands.append(raw(uid=f"s{i}", cx=82.6 + 0.4 * math.sin(ang), cy=22.3 + 0.4 * math.cos(ang), forest=41 + i * 0.1))
    chosen, log, _ = P.select_for_mine(m, cands, ALLOWED)
    assert log["status"] == "ok" and len(chosen) == P.MAX_CONTROLS
    sectors = [c["sector"] for c in chosen]
    assert max(sectors.count(s) for s in set(sectors)) <= P.MAX_PER_SECTOR
    assert math.isclose(sum(c["weight"] for c in chosen), 1.0)
    d = [c["mahalanobis"] for c in chosen]
    w = [c["weight"] for c in chosen]
    assert all(d[i] <= d[i + 1] for i in range(len(d) - 1))
    assert all(w[i] >= w[i + 1] for i in range(len(w) - 1))


def test_fallbacks_widen_then_relax():
    m = mine()
    # round 1: everything fails B1; round 2: only B4-relaxed candidates
    r1 = [raw(uid=f"a{i}", round=1, forest=80) for i in range(5)]
    r2 = [raw(uid=f"b{i}", round=2, hwy=6500, cx=82.6 + 0.1 * i, cy=22.8) for i in range(4)]
    chosen, log, _ = P.select_for_mine(m, r1 + r2, ALLOWED)
    assert log["widened"] == 1 and log["relaxed_B4"] == 1 and log["status"] == "ok"
    assert {c["unit_id"] for c in chosen} <= {f"b{i}" for i in range(4)}
    chosen, log, _ = P.select_for_mine(m, r1, ALLOWED)
    assert log["status"] == "insufficient_controls" and not chosen


def test_balance_smd():
    m = mine()
    cands = [raw(uid=f"c{i}", cx=82.6 + 0.05 * (i % 8), cy=22.8 - 0.1 * (i // 8), forest=35 + i) for i in range(10)]
    chosen, _, pool = P.select_for_mine(m, cands, ALLOWED)
    rows = P.balance_rows(m, chosen, pool)
    b1 = next(r for r in rows if r["variable"] == "B1")
    assert math.isclose(b1["smd"], (b1["mine"] - b1["control_wmean"]) / b1["pool_sd"])


def test_expansion_year_and_mine_rules():
    row = {"mine_id": "M9", "area_km2": 2.0, "op_zone_ha": 600, "env_ha": 200, "dark_ha": 20}
    for y in P.STUDY_YEARS:
        row[f"new_{y}"] = {2018: 15, 2020: 40}.get(y, 1)
    y, inc = P.expansion_year(row)
    assert y == 2020 and inc == 40
    chosen = P.apply_mine_rules([row], {}, 40)
    assert chosen and math.isclose(row["op_change_ha"], 15 + 40 + 7)  # 2025 is not counted
    row2 = dict(row, mine_id="M10", **{f"new_{y}": 1 for y in P.STUDY_YEARS})  # 9 ha < 20 ha
    assert P.expansion_year(row2)[0] is None
    assert not P.apply_mine_rules([row2], {}, 40)
    assert P.apply_mine_rules([dict(row2)], {"M10": "keep"}, 40)
    assert not P.apply_mine_rules([dict(row)], {"M9": "exclude"}, 40)


def test_lossyear_is_unmasked():
    import inspect
    assert ".unmask(0)" in inspect.getsource(P.lossyear)


def test_summarize_attributable():
    def zone_row(role, uid, zone, loss_per_year, weight):
        r = {"mine_id": "M1", "unit_id": uid, "role": role, "zone": zone, "weight": weight, "f2000_ha": 1000}
        for y in range(P.HANSEN_FIRST, P.HANSEN_LAST + 1):
            r[f"hl_{y}"] = loss_per_year if y >= 2016 else 0
        return r

    rows = [zone_row("mine", "M1", "R1", 10, 1), zone_row("candidate", "c1", "R1", 2, 0.5), zone_row("candidate", "c2", "R1", 4, 0.5)]
    out = P.summarize_rows(rows, "hl")
    assert len(out) == 1
    r = out[0]
    assert math.isclose(r["mine_rate_pct"], 10.0) and math.isclose(r["control_rate_pct"], 3.0)
    assert math.isclose(r["attributable_ha"], 70.0)


def test_a1_variant_rule_and_choice(monkeypatch):
    m = mine()
    c = raw(a1=4)
    c.update({"a1_ha_r30": 120.0, "a1_ha_r20": 30.0, "a1_ha_r10": 0.0})
    assert not P.evaluate_candidate(c, m, ALLOWED, 0.5, (30, 0))["A1"]
    assert not P.evaluate_candidate(c, m, ALLOWED, 0.5, (20, 0))["A1"]
    assert P.evaluate_candidate(c, m, ALLOWED, 0.5, (20, 50))["A1"]
    assert P.evaluate_candidate(c, m, ALLOWED, 0.5, (10, 0))["A1"]

    # Two mines; candidates are clean only within 20 km -> (20, 0) is the strictest variant giving both 3 controls.
    def cands(tag):
        out = []
        for i in range(4):
            x = raw(uid=f"{tag}{i}", cx=82.6 + 0.1 * i, cy=22.8)
            x.update({"a1_ha_r30": 100.0, "a1_ha_r20": 0.0, "a1_ha_r10": 0.0})
            out.append(x)
        return out
    monkeypatch.setattr(P, "A1_MIN_MINES", 2)
    data = [(mine(), cands("a"), ALLOWED), (dict(mine(), mine_id="M2"), cands("b"), ALLOWED)]
    v, results, summary, met = P.choose_a1_variant(data)
    assert met and v == (20, 0)
    assert [r["mines_ok"] for r in summary] == [0, 0, 2]
    assert all(log["status"] == "ok" and log["a1_variant"] == "r20km_tol0ha" for _, log, _ in results)
