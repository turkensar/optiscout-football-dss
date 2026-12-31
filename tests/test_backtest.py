"""Geriye dönük test betiği: geleceği görmeme, eşleştirme ve istatistik yardımcıları."""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from scripts import backtest as bt  # noqa: E402


def test_values_at_never_uses_later_records():
    val = pd.DataFrame({"player_id": [1, 1, 1, 2], "market_value_in_eur": [1e6, 2e6, 9e6, 5e6],
                        "date": pd.to_datetime(["2025-01-10", "2025-06-01", "2025-07-02", "2024-01-01"])})
    v = bt.values_at(val, pd.Timestamp("2025-07-01"))
    assert v[1] == 2e6           # 2 Temmuz'daki €9M görülmez
    assert 2 not in v.index      # çok eski kayıt güncel değer sayılmaz


def test_fresh_leagues_drops_leagues_with_performance_after_scrape():
    v = {"big5_updated": "2026-12-14", "sofascore_updated": "2026-12-10",
         "leagues": {"super_lig": "2026-12-20", "eredivisie": "2026-12-11"},
         "transfermarkt_live": {"GB1": "2026-12-17", "TR1": "2026-12-16", "NL1": "2026-12-16", "ES1": "2026-12-01"}}
    assert bt.fresh_leagues(v) == {"Premier League", "Eredivisie"}


def test_ols_effect_recovers_known_effect_and_ignores_noise():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.normal(size=2000), "z": rng.normal(size=2000), "g": rng.choice(list("abc"), 2000)})
    d["y"] = 0.5 * d["x"] + 2 * d["z"] + d["g"].map({"a": 0, "b": 1, "c": 3}) + rng.normal(size=2000)
    r = bt.ols_effect(d, "y", "x", ["z"], ["g"])
    assert abs(r["effect"] - 0.5) < 0.08 and r["t"] > 10
    d["noise"] = rng.normal(size=2000)
    assert abs(bt.ols_effect(d, "y", "noise", ["z"], ["g"])["t"]) < 3.5


def test_match_fotmob_uses_name_and_minutes():
    app = pd.DataFrame({"season": 2024, "competition_type": "domestic_league", "competition_id": "GB1",
                        "player_id": [1, 2, 3], "player_name": ["Éderson Silva", "Bruno Costa", "Bruno Costa"],
                        "minutes_played": [2000, 1500, 300]})
    fm = pd.DataFrame({"comp": "GB1", "FotMob_Name": ["Ederson Silva", "Bruno Costa", "Someone Else"],
                       "FM_Min": [2010, 310, 1500]})
    m = bt.match_fotmob(fm, app, 2024)
    assert m[0] == 1 and m[1] == 3 and np.isnan(m[2])


def test_quintiles_and_summary():
    d = pd.DataFrame({"Ratio": np.linspace(0.1, 3, 100), "Chg": [0.3] * 50 + [-0.3] * 50})
    q = bt.quintiles(d)
    assert [r["n"] for r in q] == [20] * 5
    assert q[0]["up"] == 1 and q[-1]["down"] == 1 and q[0]["ratio"] < q[-1]["ratio"]


def test_committed_report_is_complete_and_aggregate_only():
    with open(os.path.join(BASE, "data", "backtest_report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    assert rep["year"]["n"] > 5000 and rep["next_update"]["n"] > 3000
    assert len(rep["year"]["effects"]) == 4            # üç sezon + hepsi
    md = bt.to_markdown(rep)
    with open(os.path.join(BASE, "data", "backtest_report.md"), encoding="utf-8") as f:
        assert f.read() == md                          # .md, .json'dan üretilmiştir
    assert "%nan" not in md and " nan " not in md      # ("sınandı" kelimesi serbest)


def test_old_fotmob_files_unknown_is_not_zero():
    fm = pd.DataFrame({"League_Folder": ["a", "a", "b"], "FM_Acc_Pass_p90": [30.0, np.nan, 20.0],
                       "FM_Recoveries": [40.0, 0.0, 0.0], "FM_xG": [1.2, 0.0, 0.0]})
    out = bt.unknown_not_zero(fm)
    assert out["FM_Recoveries"].isna().tolist() == [False, True, False]   # eşiğin altı: bilinmiyor
    assert out["FM_xG"].isna().tolist() == [False, False, True]           # b ligi xG vermiyor


def test_report_uses_data_from_before_the_scrape():
    with open(os.path.join(BASE, "data", "backtest_report.json"), encoding="utf-8") as f:
        nxt = json.load(f)["next_update"]
    assert nxt["data_commit"] and len(nxt["leagues"]) >= 19
