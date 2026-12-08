"""Kafa kafaya karşılaştırma: eşleşmeler, oyuncu kıyası, form geçmişi ve PNG kartları."""

import io
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import headtohead as h2h  # noqa: E402
from data_processor import FootballDataProcessor, add_decision_score  # noqa: E402
from squad_optimizer import SquadOptimizer  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return add_decision_score(FootballDataProcessor().clean_and_engineer(270), 0.7, 0.2)


@pytest.fixture(scope="module")
def derby(df):
    opt = SquadOptimizer(df, "Decision_Score")
    return opt.club_xi("Galatasaray")["squad"], opt.club_xi("Fenerbahçe")["squad"]


def test_team_matchups_pair_every_position(derby):
    a, b = derby
    m = h2h.team_matchups(a, b)
    assert len(m) == 11
    assert set(m["A_Player"]) == set(a["Player"]) and set(m["B_Player"]) == set(b["Player"])
    s = h2h.matchup_summary(m)
    assert s["a_wins"] + s["b_wins"] + s["draws"] == 11
    # Fark ve kazanan tutarlı
    assert ((m["Diff"] > 0) == (m["Winner"] == "B")).all()
    assert abs(s["b_avg"] - s["a_avg"] - m["Diff"].mean()) < 0.05


def test_club_xi_matches_transfer_plan_baseline(df):
    opt = SquadOptimizer(df, "Decision_Score")
    xi = opt.club_xi("Galatasaray")
    plan = opt.plan_transfers("Galatasaray", budget_eur=10e6, max_signings=1)
    assert set(xi["squad"]["Player_ID"]) == set(plan["baseline"]["squad"]["Player_ID"])


def test_player_comparison_respects_lower_is_better(df):
    gks = df[df["Score_Group"] == "GK"].sort_values("Min", ascending=False)
    a, b = gks["Player_ID"].iloc[0], gks["Player_ID"].iloc[1]
    c = h2h.player_comparison(df, a, b).set_index("Label")
    ga = c.loc["Maç başı yenilen gol"]
    if ga["A"] != ga["B"]:
        assert ga["Winner"] == ("A" if ga["A"] < ga["B"] else "B")
    assert c.loc["Dakika", "Winner"] == "="  # bilgi satırları kazanan belirlemez
    assert {"Skor", "Alt skor", "İstatistik"} <= set(c["Group"])


def test_form_movers_require_new_minutes():
    rows = []
    for date, mins, score in (("2026-11-30", 900, 50.0), ("2026-12-07", 990, 58.0)):
        rows.append({"Date": pd.Timestamp(date), "Player_ID": "a|1", "Player": "A", "Squad": "X", "League": "L",
                     "Score_Group": "W", "Min": mins, "OptiScout_Score": score})
    for date, score in (("2026-11-30", 60.0), ("2026-12-07", 40.0)):  # oynamadan skoru dustu
        rows.append({"Date": pd.Timestamp(date), "Player_ID": "b|1", "Player": "B", "Squad": "Y", "League": "L",
                     "Score_Group": "W", "Min": 900, "OptiScout_Score": score})
    m = h2h.form_movers(pd.DataFrame(rows))
    assert list(m["Player"]) == ["A"]
    assert m["Change"].iloc[0] == 8.0


def test_turkish_text_helpers():
    assert h2h.tr_upper("Beşiktaş") == "BEŞİKTAŞ"
    assert h2h.tr_upper("Disiplin") == "DİSİPLİN"
    assert h2h.score_texts(54.8, 54.6) == ("54,8", "54,6")
    assert h2h.score_texts(66.5, 58.1) == ("66", "58")


def test_cards_are_valid_png(df, derby):
    from PIL import Image
    m = h2h.team_matchups(*derby)
    team_png = h2h.render_team_card("Galatasaray", "Fenerbahçe", m, "test")
    ids = df.sort_values("OptiScout_Score", ascending=False)["Player_ID"].drop_duplicates().iloc[:2].tolist()
    player_png = h2h.render_player_card("A", "x", "B", "y", h2h.player_comparison(df, *ids), "test")
    for png in (team_png, player_png):
        img = Image.open(io.BytesIO(png))
        assert img.format == "PNG" and img.size == (1080, 1350)
