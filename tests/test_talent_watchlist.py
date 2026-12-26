"""Genç yetenek göstergesi ve izleme listesi yardımcıları."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import talent  # noqa: E402
import watchlist as wlm  # noqa: E402


def _df():
    return pd.DataFrame({
        "Row_Key": [f"k{i}" for i in range(6)], "Player_ID": [f"p{i}" for i in range(6)],
        "Player": [f"P{i}" for i in range(6)], "Squad": ["A"] * 6, "League": ["L"] * 6,
        "Score_Group": ["CB", "CB", "CB", "ST", "ST", "CB"], "Age": [19, 20, 21, 20, 18, 28],
        "Min": [900, 700, 650, 800, 300, 1500], "OptiScout_Score": [60, 50, 40, 70, 90, 95],
        "Min%": [80, 60, 50, 70, 20, 99], "Market_Value_EUR": [5e6, 2e6, 1e6, 30e6, 1e6, 50e6],
        "Is_Current_Club": [True] * 6,
    })


def test_young_talents_cohort_and_ranking():
    hist = pd.DataFrame({"Player_ID": ["p0", "p0", "p1", "p1"], "Date": pd.to_datetime(["2026-11-01", "2026-12-01"] * 2),
                         "Min": [400, 900, 400, 700], "OptiScout_Score": [50, 60, 55, 50]})
    t = talent.young_talents(_df(), hist, max_age=21, min_minutes=600)
    assert set(t["Player"]) == {"P0", "P1", "P2", "P3"}  # 28 yaşındaki ve 300 dk oynayan dışarıda
    # Yaş grubu sıralaması rol içinde: CB'lerde en iyisi P0, tek ST olan P3 %100
    pct = dict(zip(t["Player"], t["Age_Group_Pct"]))
    assert pct["P0"] > pct["P1"] > pct["P2"] and pct["P3"] == 100
    trend = dict(zip(t["Player"], t["Form_Trend"]))
    assert trend["P0"] == 10 and trend["P1"] == -5 and pd.isna(trend["P2"])
    assert t["Talent_Index"].is_monotonic_decreasing


def test_trend_needs_new_minutes():
    """Oynamadan değişen skor form sayılmaz: 89 yeni dakika yetmez, 90 yeter."""
    hist = pd.DataFrame({"Player_ID": ["p0", "p0", "p1", "p1", "p2", "p2"],
                         "Date": pd.to_datetime(["2026-11-01", "2026-12-01"] * 3),
                         "Min": [800, 800, 700, 789, 700, 790], "OptiScout_Score": [50, 60, 50, 60, 50, 60]})
    t = talent.form_trend(hist)
    assert t["Player_ID"].tolist() == ["p2"]


def test_young_talents_value_and_role_filters():
    t = talent.young_talents(_df(), None, max_age=21, min_minutes=600, max_value_eur=10e6, roles=["CB"])
    assert set(t["Player"]) == {"P0", "P1", "P2"}


def test_watchlist_roundtrip_merge_and_resolve():
    wl = wlm.add({}, "k0", "P0", "A", note="iyi")
    wl = wlm.add(wl, "k3", "P3", "A", tags=["forvet"])
    back = wlm.from_json(wlm.to_json(wl))
    assert back["k0"]["note"] == "iyi" and back["k3"]["tags"] == ["forvet"]
    merged = wlm.merge(back, {"k0": {"note": "", "tags": ["genç"]}, "k9": {"player": "Gone", "squad": "X"}})
    assert merged["k0"]["note"] == "iyi" and merged["k0"]["tags"] == ["genç"]
    # Row_Key değişse de ad + kulüp ile bulunur; bulunamayan Missing
    merged["old_key"] = {"player": "P1", "squad": "A", "note": "", "tags": [], "added": ""}
    res = wlm.resolve(merged, _df()).set_index("WL_Key")
    assert res.loc["old_key", "Row_Key"] == "k1" and not res.loc["old_key", "Missing"]
    assert res.loc["k9", "Missing"]
    assert wlm.remove(merged, "k9").get("k9") is None


def test_watchlist_rejects_foreign_json():
    with pytest.raises(ValueError):
        wlm.from_json('{"foo": 1}')
    with pytest.raises(ValueError):
        wlm.from_json("not json")
