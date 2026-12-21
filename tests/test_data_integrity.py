"""Faz 1 doğruluk düzeltmeleri: tekrar eden oyuncu kayıtları, gruplu doğrulama, fırsat filtresi,
süre filtresinden muaf kulüp kadrosu ve çözüm bulunamama nedenleri."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import FootballDataProcessor, add_decision_score  # noqa: E402
from similarity_engine import PlayerSimilarityEngine  # noqa: E402
from squad_optimizer import SquadOptimizer  # noqa: E402
from value_model import MarketValueModel  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return add_decision_score(FootballDataProcessor().clean_and_engineer(min_minutes=270), 0.7)


@pytest.fixture(scope="module")
def everyone():
    """Süre filtresi yok: güncel kulüp ve kadro değeri bütün satırlar üzerinden belirlenir."""
    return FootballDataProcessor().clean_and_engineer(min_minutes=0)


@pytest.fixture(scope="module")
def full():
    return add_decision_score(FootballDataProcessor().clean_and_engineer(min_minutes=90), 0.7)


def test_one_current_club_per_player(everyone):
    cur = everyone[everyone["Is_Current_Club"]]
    assert not cur["Player_ID"].duplicated().any()
    # Güncel Transfermarkt kadrosuna göre kulübünden ayrılanlar dışında herkesin bir güncel kulübü var
    stayed = everyone.groupby("Player_ID")["Left_Club"].transform("all") == False  # noqa: E712
    assert set(cur["Player_ID"]) == set(everyone.loc[stayed, "Player_ID"])
    assert not cur["Left_Club"].any()


def test_club_value_counts_each_player_once(everyone):
    """Sezon içinde kulüp değiştiren oyuncunun değeri yalnızca güncel kulübüne yazılır."""
    cur = everyone[everyone["Is_Current_Club"]].drop_duplicates("Row_Key")
    moved_out = everyone[~everyone["Is_Current_Club"]]
    clubs = moved_out["Squad"].value_counts().index[:5]  # oyuncusu sezon içinde ayrılmış kulüpler
    for club in clubs:
        expected = cur.loc[cur["Squad"] == club, "Market_Value_EUR"].sum(min_count=1)
        got = everyone.loc[everyone["Squad"] == club, "Club_Value_EUR"].iloc[0]
        assert got == pytest.approx(expected) or (pd.isna(got) and pd.isna(expected))


def test_similarity_never_repeats_a_player(df):
    eng = PlayerSimilarityEngine(df)
    for name in ["Harry Kane", "Rodri", "William Saliba"]:
        rows = df[df["Player"] == name]
        if rows.empty:
            continue
        res = eng.find_similar_players(target_key=rows.iloc[0]["Row_Key"], top_n=40)
        assert not res["Player_ID"].duplicated().any()


def test_value_model_folds_keep_a_player_together(df):
    m = MarketValueModel(df)
    from sklearn.model_selection import GroupKFold
    groups = m._groups()
    ids = m.train["Player_ID"].to_numpy()
    for tr, te in GroupKFold(5).split(m.train, m.y, groups):
        assert not set(ids[tr]) & set(ids[te])


def test_opportunity_filters_apply_before_ranking(df):
    """Bir ligin fırsatları dünya genelindeki ilk N'e giremese de kaybolmaz."""
    vm = MarketValueModel(df).fit()
    league = "Süper Lig"
    filtered = vm.opportunities(max_age=36, leagues=[league], top_n=1000)
    old_way = vm.opportunities(max_age=36, top_n=200)
    old_way = old_way[old_way["League"] == league]
    assert len(filtered) >= len(old_way)
    assert (filtered["League"] == league).all()


def test_own_squad_ignores_minutes_filter_but_candidates_do_not(df, full):
    opt = SquadOptimizer(df, score_column="Decision_Score", own_pool=full)
    club = "Fenerbahçe" if "Fenerbahçe" in set(df["Squad"]) else df["Squad"].value_counts().index[0]
    own = opt.own_squad(club)
    in_full = full[(full["Squad"] == club) & full["Is_Current_Club"]]
    floor = SquadOptimizer.OWN_SQUAD_MIN_SHARE * in_full["Min"].max()
    expected = set(in_full.loc[in_full["Min"] >= floor, "Row_Key"]) | set(
        df.loc[(df["Squad"] == club) & df["Is_Current_Club"], "Row_Key"])
    assert set(own["Row_Key"]) == expected
    plan = opt.plan_transfers(club, budget_eur=30e6, max_signings=2, cost_column="Est_Fee_EUR")
    if not plan["signings"].empty:
        assert (plan["signings"]["Min"] >= 270).all()
    # Kullanıcının "sakat / ayrıldı" dediği oyuncu ne mevcut 11'de ne transfer sonrasında
    star = own.sort_values("Min", ascending=False).iloc[0]["Player_ID"]
    plan = opt.plan_transfers(club, budget_eur=30e6, max_signings=2, cost_column="Est_Fee_EUR",
                              unavailable_ids=[star])
    assert star not in set(plan["baseline"]["squad"]["Player_ID"])
    assert star not in set(plan["plan"]["squad"]["Player_ID"])


def test_players_who_left_per_live_squads_are_not_current(everyone):
    """Güncel Transfermarkt kadrosunda başka kulüpte görünen oyuncunun eski kulüp satırı güncel değil."""
    left = everyone[everyone["Left_Club"]]
    assert not left["Is_Current_Club"].any()
    # Hiçbir güncel kadroda görünmediği için işaretlenenler yalnızca güncel kadro verisi olan liglerde
    from data_processor import TM_CODE_TO_LEAGUE
    live = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                                    "tm_live_values.csv"))
    covered = {TM_CODE_TO_LEAGUE[c] for c in live["tm_league"].unique() if c in TM_CODE_TO_LEAGUE}
    live_club = dict(zip(pd.to_numeric(live["player_id"], errors="coerce"), live["current_club_name"]))
    in_live = pd.to_numeric(left["TM_Player_ID"], errors="coerce").isin(live_club)
    assert set(left.loc[~in_live, "League"]) <= covered
    # Güncel kadroda görünenler başka bir kulüpte görünüyor (ad yazımı farkı ayrılma sayılmaz)
    from data_processor import normalize_club
    for squad, pid in zip(left.loc[in_live, "Squad"], left.loc[in_live, "TM_Player_ID"]):
        cur = live_club[float(pid)]
        assert not set(normalize_club(squad).split()) & set(normalize_club(cur).split()), (squad, cur)


def test_infeasible_budget_is_explained(df):
    opt = SquadOptimizer(df, score_column="Decision_Score")
    r = opt.optimize_starting_xi(formation="4-3-3", budget_eur=1e5, cost_column="Est_Fee_EUR",
                                 selected_leagues=["Premier League"])
    assert r["status"] != "Optimal"
    d = r["diagnosis"]
    assert d["reason"] == "budget" and d["min_budget_eur"] > 1e5
    # Önerilen bütçeyle çözüm bulunur
    ok = opt.optimize_starting_xi(formation="4-3-3", budget_eur=d["min_budget_eur"] + 1,
                                  cost_column="Est_Fee_EUR", selected_leagues=["Premier League"])
    assert ok["status"] == "Optimal"


def test_infeasible_constraints_are_explained(df):
    opt = SquadOptimizer(df, score_column="Decision_Score")
    r = opt.optimize_starting_xi(formation="4-3-3", selected_leagues=["Süper Lig"], max_players_per_club=0)
    assert r["status"] != "Optimal" and r["diagnosis"]["reason"] == "constraints"
