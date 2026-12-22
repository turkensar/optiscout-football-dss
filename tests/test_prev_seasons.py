"""Geçmiş sezon özellikleri (scripts/build_prev_seasons.py) ve değer modeline katılması."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_prev_seasons import build, last_completed_season  # noqa: E402
import value_model as vmod  # noqa: E402


def _tables():
    games = pd.DataFrame({
        "game_id": [1, 2, 3, 4, 5],
        "season": [2024, 2025, 2025, 2025, 2025],
        "date": ["2025-03-01", "2025-09-01", "2026-03-01", "2026-03-10", "2026-06-20"],
        "competition_type": ["domestic_league", "domestic_league", "domestic_league", "international_cup",
                             "national_team_competition"],
    })
    app = pd.DataFrame({
        "game_id": [1, 2, 3, 4, 5, 2],
        "player_id": [10, 10, 10, 10, 10, 20],
        "date": ["2025-03-01", "2025-09-01", "2026-03-01", "2026-03-10", "2026-06-20", "2025-09-01"],
        "competition_id": ["GB1", "GB1", "GB1", "CL", "FIWC", "GB1"],
        "goals": [1, 1, 0, 1, 0, 0], "assists": [0, 0, 1, 0, 0, 0],
        "minutes_played": [90, 300, 200, 90, 90, 45],
    })
    return app, games


def test_last_completed_season_uses_league_calendar():
    _, games = _tables()
    # Son lig maçı Mart 2026: 2025-26 sezonu sürüyor sayılır -> 2024
    assert last_completed_season(games) == 2024
    games.loc[len(games)] = [6, 2025, "2026-06-01", "domestic_league"]
    assert last_completed_season(games) == 2025


def test_build_aggregates_league_national_team_and_europe_separately():
    app, games = _tables()
    out, season, end = build(app, games, season=2025)
    p = out.set_index("TM_Player_ID")
    assert season == 2025 and end == "2026-06-20"
    assert p.loc[10, "P1_Min"] == 500 and p.loc[10, "P1_Apps"] == 2
    assert np.isclose(p.loc[10, "P1_GA90"], 2 / 500 * 90)          # yalnızca lig maçları
    assert p.loc[10, "P2_Min"] == 90 and np.isnan(p.loc[10, "P2_GA90"])  # 450 dk altı: oran yok
    assert p.loc[10, "Career_Min"] == 590
    assert p.loc[10, "NT_Min"] == 90 and p.loc[10, "Europe_Min"] == 90
    assert p.loc[20, "P1_Min"] == 45 and np.isnan(p.loc[20, "P1_GA90"])


def test_value_model_merges_prev_seasons_without_changing_rows(tmp_path):
    df = pd.DataFrame({"TM_Player_ID": [10.0, 20.0, np.nan], "Age": [24, 30, 22], "Starts": [5, 5, 5],
                       "MP": [10, 10, 10], "Market_Value_EUR": [1e6, 2e6, 3e6],
                       **{c: [50.0] * 3 for c in vmod.SUB_SCORES}}, index=[7, 8, 9])
    prev = pd.DataFrame({"TM_Player_ID": [10], "P1_Min": [900], "Europe_Min": [0]})
    path = tmp_path / "prev.csv"
    prev.to_csv(path, index=False)
    d = vmod._prepare(df, vmod.load_prev_seasons(str(path)))
    assert list(d.index) == [7, 8, 9]
    assert d.loc[7, "P1_Min"] == 900 and pd.isna(d.loc[8, "P1_Min"]) and pd.isna(d.loc[9, "P1_Min"])
    assert vmod.load_prev_seasons(str(tmp_path / "yok.csv")) is None
