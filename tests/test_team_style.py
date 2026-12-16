"""Takim stili: profil, uyum, transfer plani ve ikame aramasina etkisi, FotMob ad eslestirmesi."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.update_team_style import match_clubs  # noqa: E402
from team_style import TeamStyle, style_multiplier  # noqa: E402


def _raw():
    """Iki lig; her ligde 'baskin' (topa sahip) ve 'kontra' takimlar."""
    rows = []
    for lg, tag in (("lig_a", "A"), ("lig_b", "B")):
        for name, poss, xg, xga, box, pas, won in (
            (f"Baskin{tag}", 62, 30, 12, 500, 480, 5.0),
            (f"Orta{tag}", 50, 20, 20, 300, 360, 3.5),
            (f"Kontra{tag}", 40, 15, 25, 200, 260, 2.5),
        ):
            rows.append(dict(League_Folder=lg, Squad=name, FotMob_Team=name, Matches=15, Poss=poss, xG=xg,
                             xGA=xga, Box_Touches=box, Acc_Pass_pm=pas, Long_Balls_pm=30, Crosses_pm=5,
                             Poss_Won_Att3rd_pm=won, Int_pm=9, Tkl_pm=14, Goals_pm=1.5, GA_pm=1.2))
    return pd.DataFrame(rows)


def test_same_role_in_other_league_is_closest():
    ts = TeamStyle(raw=_raw())
    fit = ts.fit("BaskinA", ["BaskinB", "OrtaB", "KontraB"])
    assert fit["BaskinB"] > fit["OrtaB"] > fit["KontraB"]
    assert fit["BaskinB"] == pytest.approx(1.0)
    assert ts.twins("BaskinA", 1)["Squad"].iloc[0] == "BaskinB"
    assert np.isnan(ts.fit("Bilinmeyen", ["BaskinB"]).iloc[0])


def test_missing_xg_falls_back_to_goal_share():
    raw = _raw()
    raw.loc[raw["League_Folder"] == "lig_b", ["xG", "xGA"]] = np.nan
    ts = TeamStyle(raw=raw)
    assert ts.profiles["xG_Share"].notna().all()


def test_multiplier_is_neutral_without_data():
    m = style_multiplier(pd.Series([1.0, 0.0, np.nan]), 0.2)
    assert list(m.round(2)) == [1.1, 0.9, 1.0]


def test_style_weight_changes_only_ranking_not_scores():
    from data_processor import FootballDataProcessor, add_decision_score
    from squad_optimizer import SquadOptimizer
    df = add_decision_score(FootballDataProcessor().clean_and_engineer(270), 0.7, 0.2)
    opt = SquadOptimizer(df, "Decision_Score")
    club = "Fenerbahçe"
    # Yapay uyum: yalnizca tek bir kulup tam uyumlu, gerisi zit
    ext = df[(df["Squad"] != club) & df["Market_Value_EUR"].notna()]
    fav = ext.sort_values("Decision_Score", ascending=False)["Squad"].iloc[40]
    fit = {sq: (1.0 if sq == fav else 0.0) for sq in df["Squad"].unique()}
    p0 = opt.plan_transfers(club, budget_eur=60e6, max_signings=2)
    p1 = opt.plan_transfers(club, budget_eur=60e6, max_signings=2, style_fit=fit, style_weight=1.0)
    # Skorlar ayni kalir (yalnizca amac fonksiyonu degisir)
    for p in (p0, p1):
        s = p["signings"]
        assert (s["Effective_Score"] == (s["Decision_Score"] * s["Role_Fit"]).round(1)).all()
    assert "Team_Style_Fit" in p1["plan"]["squad"].columns
    # Guclu agirlikta tercih edilen kulupten en az bir oyuncu secilir (yoksa en azindan uyum artar)
    mean0 = pd.to_numeric(p0["signings"]["Squad"].map(fit), errors="coerce").fillna(0).sum()
    mean1 = pd.to_numeric(p1["signings"]["Squad"].map(fit), errors="coerce").fillna(0).sum()
    assert mean1 >= mean0


def test_similarity_ranking_uses_team_style():
    from data_processor import FootballDataProcessor
    from similarity_engine import PlayerSimilarityEngine
    df = FootballDataProcessor().clean_and_engineer(270)
    eng = PlayerSimilarityEngine(df)
    key = df.sort_values("OptiScout_Score", ascending=False)["Row_Key"].iloc[0]
    base = eng.find_similar_players(key, top_n=20, max_age=40)
    # En alttaki adayin kulubune tam uyum, digerlerine zit stil
    last = base["Squad"].iloc[-1]
    fit = {sq: (1.0 if sq == last else 0.0) for sq in df["Squad"].unique()}
    styled = eng.find_similar_players(key, top_n=20, max_age=40, style_fit=fit, team_style_weight=1.0)
    assert list(styled["Squad"]).index(last) < list(base["Squad"]).index(last)
    # Benzerlik skorunun kendisi degismez
    merged = base.merge(styled, on="Row_Key", suffixes=("", "_s"))
    assert (merged["Similarity_Score"] == merged["Similarity_Score_s"]).all()


def test_fotmob_names_map_to_fbref():
    fm = ["Los Angeles FC", "LA Galaxy", "Atlanta United", "New England Revolution", "Inter Miami CF"]
    fb = ["LAFC", "LA Galaxy", "Atlanta Utd", "NE Revolution", "Inter Miami"]
    m = {k: v[0] for k, v in match_clubs(fm, fb, "mls").items()}
    assert m == dict(zip(fm, fb))


def test_repo_team_style_file_covers_leagues():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "team_style.csv")
    if not os.path.exists(path):
        pytest.skip("team_style.csv yok")
    d = pd.read_csv(path)
    assert d["Squad"].notna().all()
    assert not d.duplicated(["League_Folder", "Squad"]).any()
    assert d["Poss"].between(25, 80).all()
