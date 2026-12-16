import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_market_values import match, normalize  # noqa: E402
from squad_optimizer import SquadOptimizer  # noqa: E402

POS_CYCLE = ["GK", "DF", "DF", "DF", "DF", "MF", "MF", "MF", "FW", "FW", "FW"]


def make_pool(n=66, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        score = float(rng.uniform(40, 95))
        rows.append(dict(
            Player=f"P{i}", Player_ID=f"P{i}|2000", Squad=f"S{i}", League="L",
            Primary_Pos=POS_CYCLE[i % len(POS_CYCLE)], Secondary_Pos="", Age=25, Min=900,
            OptiScout_Score=score,
            # Iyi oyuncu daha pahali (gercekci varsayim)
            Market_Value_EUR=float(score ** 2 * 10_000),
        ))
    return pd.DataFrame(rows)


def test_budget_is_respected():
    opt = SquadOptimizer(make_pool())
    unlimited = opt.optimize_starting_xi(max_avg_age=30)
    budget = unlimited["total_value_eur"] * 0.6
    limited = opt.optimize_starting_xi(max_avg_age=30, budget_eur=budget)
    assert limited["status"] == "Optimal"
    assert limited["total_value_eur"] <= budget + 1e-6
    assert limited["avg_score"] <= unlimited["avg_score"]


def test_budget_too_small_is_infeasible():
    res = SquadOptimizer(make_pool()).optimize_starting_xi(max_avg_age=30, budget_eur=1.0)
    assert res["status"] == "Infeasible"


def test_players_without_value_are_excluded_under_budget():
    pool = make_pool()
    pool.loc[0:5, "Market_Value_EUR"] = np.nan
    res = SquadOptimizer(pool).optimize_starting_xi(max_avg_age=30, budget_eur=1e12)
    assert res["excluded_no_value"] == 6
    assert res["squad"]["Market_Value_EUR"].notna().all()


def test_frontier_is_monotonic():
    opt = SquadOptimizer(make_pool())
    full_cost = opt.optimize_starting_xi(max_avg_age=30)["total_value_eur"]
    fr = opt.budget_frontier([full_cost * f for f in (0.6, 0.7, 0.8, 0.9, 1.0)], max_avg_age=30)
    scores = fr.loc[fr["Status"] == "Optimal", "Avg_Score"].tolist()
    assert len(scores) >= 2
    assert all(b >= a - 1e-9 for a, b in zip(scores, scores[1:]))


def test_normalize_handles_accents_and_special_letters():
    assert normalize("Vinícius Júnior") == "vinicius junior"
    assert normalize("Martin Ødegaard") == "martin odegaard"
    assert normalize("Kylian Mbappé-Lottin") == "kylian mbappe lottin"


def test_matcher_uses_birth_year_and_club():
    fb = pd.DataFrame([
        dict(Player="Vinícius Júnior", Squad="Real Madrid", Born=2000),
        dict(Player="Vitinha", Squad="Paris SG", Born=2000),
        dict(Player="Vitinha", Squad="Genoa", Born=2000),
        dict(Player="Nobody Known", Squad="X", Born=1999),
    ])
    fb["norm_name"] = fb["Player"].map(normalize)
    fb["Row_Key"] = fb["Player"] + "|" + fb["Born"].astype(str) + "|" + fb["Squad"]
    tm = pd.DataFrame([
        dict(player_id=1, name="Vinicius Junior", current_club_name="Real Madrid Club de Fútbol",
             birth_year=2000, market_value_in_eur=150_000_000, sub_position="Left Winger"),
        dict(player_id=2, name="Vitinha", current_club_name="Paris Saint-Germain Football Club",
             birth_year=2000, market_value_in_eur=90_000_000, sub_position="Central Midfield"),
        dict(player_id=3, name="Vitinha", current_club_name="Genoa Cricket and Football Club",
             birth_year=2000, market_value_in_eur=8_000_000, sub_position="Centre-Forward"),
        dict(player_id=4, name="Nobody Known", current_club_name="X",
             birth_year=1990, market_value_in_eur=1_000_000, sub_position=None),
    ])
    tm["norm_name"] = tm["name"].map(normalize)
    out = match(fb, tm).set_index("Row_Key")
    assert out.loc["Vinícius Júnior|2000|Real Madrid", "Market_Value_EUR"] == 150_000_000
    assert out.loc["Vitinha|2000|Paris SG", "Market_Value_EUR"] == 90_000_000
    assert out.loc["Vitinha|2000|Genoa", "Market_Value_EUR"] == 8_000_000
    assert "Nobody Known|1999|X" not in out.index  # dogum yili tutmuyor


def test_matcher_rejects_conflicting_position_and_keeps_position_only_records():
    fb = pd.DataFrame([
        dict(Player="Rafa Rodríguez", Squad="Málaga", Born=2003, Pos="MF"),
        dict(Player="Ilhan Fakili", Squad="Beşiktaş", Born=2006, Pos="MF"),
    ])
    fb["norm_name"] = fb["Player"].map(normalize)
    fb["Row_Key"] = fb["Player"] + "|" + fb["Born"].astype(str) + "|" + fb["Squad"]
    tm = pd.DataFrame([
        # ayni isimli bir kaleci: orta saha oyuncusuyla eslesmemeli
        dict(player_id=1, name="Rafa Rodríguez", current_club_name="Some Club", birth_year=2003,
             market_value_in_eur=500_000, sub_position="Goalkeeper", value_ok=True),
        # degeri olmayan eski kayit: yalnizca mevki icin kullanilir
        dict(player_id=2, name="Ilhan Fakili", current_club_name="Clermont Foot 63", birth_year=2006,
             market_value_in_eur=None, sub_position="Left Winger", value_ok=False),
    ])
    tm["norm_name"] = tm["name"].map(normalize)
    out = match(fb, tm).set_index("Row_Key")
    assert "Rafa Rodríguez|2003|Málaga" not in out.index
    row = out.loc["Ilhan Fakili|2006|Beşiktaş"]
    assert row["TM_Sub_Position"] == "Left Winger"
    assert pd.isna(row["Market_Value_EUR"])
    assert row["Match_Method"].endswith("_position_only")


def test_matcher_requires_club_for_first_name_only_match():
    """Tek kelimelik ad, digerinin yalnizca ILK ismiyse (ör. 'Rayan' <-> 'Rayan Kwedi Mandengue')
    bu ortak bir ilk isimdir: ancak kulup de tutuyorsa eslesir. Soyad olarak ortaksa eslesir."""
    fb = pd.DataFrame([
        dict(Player="Rayan Kwedi Mandengue", Squad="Auxerre", Born=2006, Nation="CMR"),
        dict(Player="Gabriel Magalhães", Squad="Arsenal", Born=1997, Nation="BRA"),
        dict(Player="Bremer", Squad="Juventus", Born=1997, Nation="BRA"),
        dict(Player="Ederson Moraes", Squad="Fenerbahçe", Born=1993, Nation="BRA"),  # transfer
        dict(Player="Pedro", Squad="Flamengo", Born=1997, Nation="BRA"),
        dict(Player="Pedro Perotti", Squad="Chapecoense", Born=1997, Nation="BRA"),
    ])
    fb["norm_name"] = fb["Player"].map(normalize)
    fb["Row_Key"] = fb["Player"] + "|" + fb["Born"].astype(str) + "|" + fb["Squad"]
    tm = pd.DataFrame([
        dict(player_id=1, name="Rayan", current_club_name="AFC Bournemouth",
             birth_year=2006, market_value_in_eur=60_000_000, sub_position="Right Winger"),
        dict(player_id=2, name="Gabriel", current_club_name="Arsenal Football Club",
             birth_year=1997, market_value_in_eur=75_000_000, sub_position="Centre-Back"),
        dict(player_id=3, name="Gleison Bremer", current_club_name="Juventus Football Club",
             birth_year=1997, market_value_in_eur=40_000_000, sub_position="Centre-Back"),
        dict(player_id=4, name="Ederson", current_club_name="Manchester City Football Club",
             birth_year=1993, market_value_in_eur=10_000_000, sub_position="Goalkeeper"),
        dict(player_id=5, name="Pedro", current_club_name="Clube de Regatas do Flamengo",
             birth_year=1997, market_value_in_eur=20_000_000, sub_position="Centre-Forward"),
    ])
    tm["country_of_citizenship"] = ["Brazil"] * len(tm)
    tm["norm_name"] = tm["name"].map(normalize)
    out = match(fb, tm).set_index("Row_Key")
    assert "Rayan Kwedi Mandengue|2006|Auxerre" not in out.index
    assert out.loc["Gabriel Magalhães|1997|Arsenal", "Match_Method"] == "tokens_first"
    assert out.loc["Bremer|1997|Juventus", "Match_Method"] == "tokens_inner"
    # Kulup farkli ama uyruk tutuyor: transfer olmus oyuncu korunur
    assert out.loc["Ederson Moraes|1993|Fenerbahçe", "Market_Value_EUR"] == 10_000_000
    # Ayni kaydi birebir isim eslesmesi sahiplendi: ilk-isim eslesmesi duser
    assert out.loc["Pedro|1997|Flamengo", "Match_Method"] == "exact"
    assert "Pedro Perotti|1997|Chapecoense" not in out.index


def test_single_word_inside_longer_name_needs_same_club():
    """'Arthur' (Palmeiras) soyadi Arthur olan Brentford'lu oyuncuya degil, Palmeiras'taki
    'Arthur Gabriel'e gitmeli; 'Santos' kaydi da 'Ayoni Santos'a baska kulupte baglanmamali."""
    fb = pd.DataFrame([
        dict(Player="Arthur", Squad="Palmeiras", Born=2006, Nation="BRA"),
        dict(Player="Benjamin Arthur", Squad="Brentford", Born=2006, Nation="ENG"),
        dict(Player="Ayoni Santos", Squad="PSV", Born=2006, Nation="BRA"),
    ])
    fb["norm_name"] = fb["Player"].map(normalize)
    fb["Row_Key"] = fb["Player"] + "|" + fb["Born"].astype(str) + "|" + fb["Squad"]
    tm = pd.DataFrame([
        dict(player_id=1, name="Benjamin Arthur", current_club_name="Brentford Football Club",
             birth_year=2006, market_value_in_eur=5_000_000, sub_position="Centre-Back"),
        dict(player_id=2, name="Arthur Gabriel", current_club_name="Sociedade Esportiva Palmeiras",
             birth_year=2006, market_value_in_eur=3_000_000, sub_position="Left-Back"),
        dict(player_id=3, name="Santos", current_club_name="Melbourne Victory",
             birth_year=2006, market_value_in_eur=500_000, sub_position="Centre-Forward"),
    ])
    tm["country_of_citizenship"] = ["England", "Brazil", "Brazil"]
    tm["norm_name"] = tm["name"].map(normalize)
    out = match(fb, tm).set_index("Row_Key")
    assert out.loc["Arthur|2006|Palmeiras", "TM_Name"] == "Arthur Gabriel"
    assert out.loc["Benjamin Arthur|2006|Brentford", "Match_Method"] == "exact"
    assert "Ayoni Santos|2006|PSV" not in out.index


def test_manual_exclusion_blocks_wrong_match():
    fb = pd.DataFrame([dict(Player="Pedro Castro", Squad="RB New York", Born=2006, Nation="BRA")])
    fb["norm_name"] = fb["Player"].map(normalize)
    fb["Row_Key"] = fb["Player"] + "|" + fb["Born"].astype(str) + "|" + fb["Squad"]
    tm = pd.DataFrame([dict(player_id=1004741, name="Pedro", current_club_name="Zenit",
                            birth_year=2006, market_value_in_eur=20_000_000, sub_position="Left Winger",
                            country_of_citizenship="Brazil")])
    tm["norm_name"] = tm["name"].map(normalize)
    assert match(fb, tm, exclusions={("Pedro Castro|2006|RB New York", 1004741)}).empty
