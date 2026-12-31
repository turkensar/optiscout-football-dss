"""Lig katsayısı ölçümü: regresyon, birleştirme ve üretilen dosyanın uygulamayla tutarlılığı."""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import data_processor as dp  # noqa: E402
from scripts import calibrate_leagues as cal  # noqa: E402


def test_poisson_recovers_league_effect():
    rng = np.random.default_rng(1)
    n = 6000
    X = pd.DataFrame({"const": 1.0, "L": rng.choice([-1.0, 0.0, 1.0], n), "form": rng.normal(0, 0.3, n)})
    off = pd.Series(np.log(rng.uniform(8, 30, n)))
    y = pd.Series(rng.poisson(np.exp(off - 1.5 + 0.25 * X["L"] + 0.6 * X["form"])))
    b, se = cal.poisson(X, y, off, pd.Series(np.arange(n)))
    assert abs(b["L"] - 0.25) < 0.03 and abs(b["form"] - 0.6) < 0.06 and 0 < se["L"] < 0.03


def _frame(log, se):
    return pd.DataFrame({"log": log, "se": se}, index=["x"])


def test_combine_weights_by_precision_and_handles_missing_sources():
    assumed = pd.Series({"x": 0.70})
    sure = cal.combine(_frame(np.log(0.85), 0.01), _frame(np.nan, np.nan), assumed)["x"]
    vague = cal.combine(_frame(np.log(0.85), 0.30), _frame(np.nan, np.nan), assumed)["x"]
    assert 0.80 < sure < 0.85 and 0.70 < vague < 0.74          # belirsiz ölçüm varsayıma yaklaşır
    assert np.isclose(cal.combine(_frame(np.nan, np.nan), _frame(np.nan, np.nan), assumed)["x"], 0.70)
    assert cal.combine(_frame(np.log(1.6), 0.01), _frame(np.nan, np.nan), assumed)["x"] == cal.LIMITS[1]


def test_app_uses_calibrated_values_and_report_is_in_sync():
    with open(cal.JSON_PATH, encoding="utf-8") as f:
        rep = json.load(f)
    assert len(rep["leagues"]) == 17 and rep["movers"] > 2000
    for name, x in rep["leagues"].items():
        assert dp.DEFAULT_LEAGUE_STRENGTH[name] == x["strength"]
        assert cal.LIMITS[0] <= x["strength"] < 1.0
    # Ölçümü olmayan ligde eski varsayım kalır
    assert dp.DEFAULT_LEAGUE_STRENGTH["Serie B"] == dp.ASSUMED_LEAGUE_STRENGTH["Serie B"]
    # Doğrulama: ölçülen katsayılar, hiç görülmeyen transferlerde eski varsayımdan kötü olmamalı
    for col in ("GA", "SH"):
        v = rep["validation"][col]
        assert v["calibrated"]["error"] <= v["assumed"]["error"] < v["none"]["error"]
    with open(cal.MD_PATH, encoding="utf-8") as f:
        assert f.read() == cal.to_markdown(rep)


def test_missing_file_falls_back_to_assumptions(tmp_path):
    assert dp.load_league_strength(str(tmp_path / "yok.json")) == {}


def test_validation_inputs_do_not_see_the_future():
    """Sınav döneminin üretimi değişince önceki çiftlerin girdileri değişmez."""
    def inputs(future):
        d = pd.DataFrame({"pid": [1, 1, 1], "lig": "super_lig", "team": "A", "P": "ST", "born": 2000.0, "min": 900.0,
                          "n90": 10.0, "t": [2023.6, 2024.6, 2025.6], "GA": [5, 4, future]})
        q = cal.pairs(d, "GA", before=2025)
        return q[q["t2"] < 2025][["mu", "shr"]].to_numpy()
    assert np.array_equal(inputs(0), inputs(20))
