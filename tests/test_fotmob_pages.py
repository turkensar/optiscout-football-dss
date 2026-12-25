"""FotMob oyuncu sayfalari: ayristirma, kiyas ve gol dagilimi."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import player_profile as pp  # noqa: E402
from scripts import update_fotmob_pages as fp  # noqa: E402


def _page(stats, goals=(), minutes="900"):
    return {"statSeasons": [{"tournaments": [{"tournamentId": 71}]}], "firstSeasonStats": {
        "topStatCard": {"items": [{"title": "Minutes", "statValue": minutes}]},
        "statsSection": {"items": [{"items": [{"localizedTitleId": k, "statValue": v} for k, v in stats.items()]}]},
        "shotmap": [{"eventType": "Goal", "isOwnGoal": False, "shotType": t, "box": b, "situation": s}
                    for t, b, s in goals]}}


def test_parse_outfield_and_keeper():
    r = fp.parse_page(_page({"goals": "2", "dribbled_past": "7", "non_penalty_xg": "1.20"},
                            [("LeftFoot", "OutsideBox", "FreeKick"), ("Header", "InsideBox", "RegularPlay")], "1,250"))
    assert r["FP_Min"] == 1250 and r["FP_Dribbled_Past"] == 7 and r["FP_Crosses"] == 0
    assert r["FP_Cross_Pct"] is None  # hic isabet yoksa oran bilinmez
    assert (r["FP_Goals_Left"], r["FP_Goals_Head"], r["FP_Goals_OutBox"], r["FP_Goals_FK"]) == (1, 1, 1, 1)
    k = fp.parse_page(_page({"saves": "40", "keeper_high_claim": "5", "error_led_to_goal": "1"}))
    assert k["FP_Errors_Goal"] == 1 and "FP_Dribbled_Past" not in k
    assert fp.parse_page({}) == {}


def test_same_league_check():
    row = {"League_Id": 71, "FP_Min": 900.0, "FP_MP": 10.0}
    assert fp.same_league(row, 71, 810, 9) and not fp.same_league(row, 71, 300, 4)
    other = {**row, "League_Id": 46}                       # sayfada once eski ligi var
    assert not fp.same_league(other, 71, 810, 9) and fp.same_league(other, 71, 900, 10)
    keeper = {"League_Id": 71, "FP_Min": None, "FP_MP": 16.0}
    assert fp.same_league(keeper, 71, 1440, 16) and not fp.same_league(keeper, 71, 450, 5)


def test_goal_split_skipped_when_shotmap_incomplete():
    r = fp.parse_page(_page({"goals": "3"}, [("LeftFoot", "InsideBox", "RegularPlay")]))
    assert "FP_Goals" not in r


def test_stops_when_blocked_and_keeps_file(monkeypatch, tmp_path):
    out = tmp_path / "p.csv"
    out.write_text("eski")

    def blocked(_):
        raise fp.Blocked("HTTP 403")
    monkeypatch.setattr(fp, "fetch_page", blocked)
    assert fp.main(["--out", str(out), "--pause", "0"]) == 1 and out.read_text() == "eski"


def test_page_table_compares_same_league_only():
    n = 20
    keys = [f"p{i}" for i in range(n)] + ["x"]
    pool = pd.DataFrame({"Row_Key": keys, "Score_Group": "CB", "Primary_Pos": "DF"})
    pages = pd.DataFrame({"Row_Key": keys, "League_Folder": ["a"] * n + ["b"], "FP_Min": 900.0,
                          "FP_Dribbled_Past": [float(i) for i in range(n)] + [500.0]})
    t = pp.page_table(pool, "p0", pages).set_index("Metric")
    assert t.loc["FP_Dribbled_Past", "Percentile"] > 90 and t.loc["FP_Dribbled_Past", "Peers"] == n
    assert pp.page_table(pool, "x", pages)["Percentile"].isna().all()  # liginde yeterli kiyas yok
    assert pp.page_table(pool, "p0", pages.iloc[1:]).empty


def test_committed_pages_match_lists():
    pages = pp.load_pages()
    if pages.empty:
        pytest.skip("fotmob_pages.csv yok")
    base = os.path.dirname(pp.PAGES_PATH)
    m = pages.merge(pd.read_csv(os.path.join(base, "fotmob_players.csv")), on="Row_Key")
    assert len(m) > 0.9 * len(pages) and m["FP_Min"].corr(m["FM_Min"]) > 0.95
    g = pages.dropna(subset=["FP_Goals"])
    assert (g["FP_Goals_Left"] + g["FP_Goals_Right"] + g["FP_Goals_Head"] <= g["FP_Goals"]).all()
