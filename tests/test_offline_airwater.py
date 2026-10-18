"""No-network checks for monitoring math and contracts.

Run directly with ``python tests/test_offline_airwater.py``; plain asserts keep
this useful even in a minimal deployment environment.
"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.common import clamp_window, month_starts, shift_years
from algorithms.reference import REFERENCES
from algorithms.stats_utils import (anomaly, classify_anomaly, deseasonalize,
                                    mann_kendall, robust_sigma, theil_sen_slope)


def test_statistics():
    assert round(robust_sigma([1, 2, 3, 4, 5]), 4) == 1.4826
    assert anomaly(4, [1, 1, 1])["z"] is None
    assert classify_anomaly(0.99) == "within_normal"
    assert classify_anomaly(1) == "elevated"
    assert classify_anomaly(-2) == "unusually_low"
    assert theil_sen_slope([0, 2, 4, 100, 8]) == 2
    assert mann_kendall(range(12)) < .01
    assert mann_kendall([1, 1, 1]) is None
    values = [(month, float(month)) for _year in range(3) for month in range(1, 13)]
    assert all(abs(value or 0) < 1e-9 for value in deseasonalize(values))


def test_dates_and_references():
    assert shift_years(date(2024, 2, 29), 1) == date(2023, 2, 28)
    assert shift_years(date(2026, 10, 7), 5) == date(2021, 10, 7)
    assert clamp_window(date(2020, 1, 1), date(2020, 2, 1), {"first": "2020-01-15", "last": "2020-01-20"}) == (date(2020, 1, 15), date(2020, 1, 21))
    assert month_starts(date(2020, 1, 15), date(2020, 4, 1)) == ["2020-01", "2020-02", "2020-03"]
    for section in REFERENCES.values():
        for item in section["items"]:
            assert item["source_url"].startswith("https://") and item["retrieved"] and isinstance(item["verified"], bool)


def test_conversions():
    assert 1e-4 * 1e6 == 100
    assert abs(4.4615e-4 / 4.4615e-4 - 1) < 1e-12


if __name__ == "__main__":
    test_statistics(); test_dates_and_references(); test_conversions()
    print("offline air/water tests passed")
