"""FotMob oyuncu metrikleri: eslestirme, veriye eklenme ve skorlamada eksik veri davranisi."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import data_processor as dp  # noqa: E402
from scripts.update_fotmob_players import match_players  # noqa: E402


def test_players_matched_within_club_only():
    fm = pd.DataFrame({"FotMob_Name": ["Victor Osimhen", "Leroy Sané", "Barış Alper Yılmaz"],
                       "Squad": ["Galatasaray"] * 3})
    fb = pd.DataFrame({"Player": ["Victor Osimhen", "Leroy Sane", "Barış Yılmaz", "Victor Osimhen"],
                       "Squad": ["Galatasaray", "Galatasaray", "Galatasaray", "Napoli"],
                       "Row_Key": ["vo|gs", "ls|gs", "by|gs", "vo|na"]})
    out = match_players(fm, fb)
    assert list(out) == ["vo|gs", "ls|gs", "by|gs"]


def test_unrelated_names_are_not_matched():
    fm = pd.DataFrame({"FotMob_Name": ["Mauro Icardi"], "Squad": ["Galatasaray"]})
    fb = pd.DataFrame({"Player": ["Kerem Demirbay"], "Squad": ["Galatasaray"], "Row_Key": ["kd|gs"]})
    assert match_players(fm, fb).isna().all()


@pytest.fixture(scope="module")
def df():
    return dp.FootballDataProcessor().clean_and_engineer(270)


def test_fotmob_metrics_attached(df):
    if not os.path.exists(dp.FOTMOB_PATH):
        pytest.skip("fotmob_players.csv yok")
    assert df["xG_p90"].notna().mean() > 0.85
    st = df[df["Score_Group"] == "ST"]
    # Santrforlarin xG'si stoperlerinkinden belirgin yuksek
    assert st["xG_p90"].median() > 3 * df[df["Score_Group"] == "CB"]["xG_p90"].median()
    assert (df["Pass_Pct"].dropna().between(0, 100)).all()


def test_missing_fotmob_metric_does_not_drag_score(df, monkeypatch):
    """FotMob verisi olmayan oyuncunun skoru, metrik 50 sayilarak degil, kalan metriklerle hesaplanir."""
    if not os.path.exists(dp.FOTMOB_PATH):
        pytest.skip("fotmob_players.csv yok")
    raw = dp.FootballDataProcessor()
    full = raw.clean_and_engineer(270)
    star = full[full["Score_Group"] == "ST"].sort_values("OptiScout_Score", ascending=False).iloc[0]
    fm = pd.read_csv(dp.FOTMOB_PATH)
    tmp = os.path.join(os.path.dirname(dp.FOTMOB_PATH), "_test_fotmob.csv")
    fm[fm["Row_Key"] != star["Row_Key"]].to_csv(tmp, index=False)
    monkeypatch.setattr(dp, "FOTMOB_PATH", tmp)
    try:
        without = dp.FootballDataProcessor().clean_and_engineer(270)
    finally:
        os.remove(tmp)
    row = without[without["Row_Key"] == star["Row_Key"]].iloc[0]
    assert np.isnan(row["xG_p90"])
    # Yildiz forvet, FotMob verisi olmasa da rolunun ust dilimindedir
    st = without[without["Score_Group"] == "ST"]["OptiScout_Score"]
    assert row["OptiScout_Score"] >= st.quantile(0.95)


def test_similarity_uses_fotmob_metrics_and_neutral_fill(df):
    from similarity_engine import PlayerSimilarityEngine
    assert "xG_adj" in PlayerSimilarityEngine.POSITION_FEATURES["FW"]
    eng = PlayerSimilarityEngine(df)
    st = df[df["Score_Group"] == "ST"].sort_values("OptiScout_Score", ascending=False)
    res = eng.find_similar_players(st["Row_Key"].iloc[0], top_n=10, max_age=40)
    assert len(res) == 10 and (res["Similarity_Score"] > 0).all()
    # FotMob verisi olmayan hedef de hata vermeden sonuc alir (eksik metrikler notr doldurulur)
    df2 = df.copy()
    key = st["Row_Key"].iloc[1]
    df2.loc[df2["Row_Key"] == key, ["xG_adj", "xA_adj", "Box_Touches_adj", "Chances_adj"]] = np.nan
    res2 = PlayerSimilarityEngine(df2).find_similar_players(key, top_n=5, max_age=40)
    assert len(res2) == 5


def test_sofascore_metrics_attached_and_poss_lost_inverse(df):
    if not os.path.exists(dp.SOFASCORE_PATH):
        pytest.skip("sofascore_players.csv yok")
    assert df["Duels_Won_p90"].notna().mean() > 0.85
    assert df["Aerial_Pct"].dropna().between(0, 100).all()
    # Stoperler hava topunda forvet disindaki herkesten ustundur
    cb = df[df["Score_Group"] == "CB"]["Aerials_Won_p90"].median()
    w = df[df["Score_Group"] == "W"]["Aerials_Won_p90"].median()
    assert cb > 2 * w
    assert "Poss_Lost_adj" in dp.LEAGUE_INVERSE_METRICS


def test_confidence_pulls_low_minute_scores_toward_average():
    """Az dakikalı oyuncunun skoru 50'ye çekilir; eşiği geçen oyuncu değişmez."""
    import pandas as pd
    from data_processor import FootballDataProcessor
    df = pd.DataFrame({"Min": [300, 900, 1500], "OptiScout_Score": [80.0, 80.0, 30.0]})
    out = FootballDataProcessor._apply_confidence(df.copy())
    assert out.loc[0, "OptiScout_Score"] < 72 and out.loc[0, "OptiScout_Raw"] == 80.0
    assert out.loc[1, "OptiScout_Score"] == 80.0 and out.loc[2, "OptiScout_Score"] == 30.0
    assert out.loc[1, "Score_Confidence"] == 100
