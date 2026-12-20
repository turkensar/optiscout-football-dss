"""Veri kalite raporu: lig tablosu, önceki rapora göre düşüş uyarıları, olağan dışı değer değişimi."""
import datetime as dt
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import data_quality as dq  # noqa: E402


def _df():
    return pd.DataFrame({
        "League": ["A"] * 4 + ["B"] * 2,
        "Squad": ["x", "x", "y", "y", "z", "z"],
        "Player_ID": ["p1", "p2", "p3", "p1", "p5", "p6"],
        "Market_Value_EUR": [1e6, None, 2e6, 1e6, 3e6, 4e6],
        "TM_Sub_Position": ["Goalkeeper", None, "Centre-Back", "Goalkeeper", "Left Winger", "Right Winger"],
        "Left_Club": [False, False, False, True, False, False],
    })


def test_league_table_and_summary():
    rep = dq.build_report(_df(), today=dt.date(2026, 12, 20))
    a = next(r for r in rep["leagues"] if r["League"] == "A")
    assert a["Rows"] == 4 and a["Clubs"] == 2 and a["Value_%"] == 75.0
    assert a["Multi_Club_Rows"] == 2 and a["Left_Club"] == 1
    assert rep["summary"]["multi_club_players"] == 1


def test_drops_against_previous_report_warn():
    previous = {"leagues": [{"League": "A", "Rows": 10, "Value_%": 95.0},
                            {"League": "C", "Rows": 50, "Value_%": 90.0}]}
    rep = dq.build_report(_df(), previous=previous, today=dt.date(2026, 12, 20))
    text = " ".join(rep["warnings"])
    assert "A: piyasa değeri eşleşmesi %95.0 → %75.0" in text
    assert "A: oyuncu kaydı 10 → 4" in text
    assert "C: lig veriden kayboldu" in text


def test_unusual_value_jump_is_reported():
    prev = pd.DataFrame({"Row_Key": ["a", "b", "c"], "Market_Value_EUR": [20e6, 5e6, 1e6]})
    cur = pd.DataFrame({"Row_Key": ["a", "b", "d"], "Market_Value_EUR": [60e6, 6e6, 2e6]})
    ch = dq.value_changes(prev, cur)
    assert ch["new_matches"] == 1 and ch["lost_matches"] == 1
    assert [j["Row_Key"] for j in ch["unusual_jumps"]] == ["a"]  # b: küçük fark, uyarı yok


def test_markdown_renders(tmp_path):
    rep = dq.build_report(_df(), today=dt.date(2026, 12, 20))
    md = dq.to_markdown(rep)
    assert md.startswith("# Veri Kalite Raporu") and "| A | 4 | 2 | 75.0 |" in md
