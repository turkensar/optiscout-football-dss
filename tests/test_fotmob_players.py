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
    assert "npxG_adj" in PlayerSimilarityEngine.POSITION_FEATURES["FW"]
    eng = PlayerSimilarityEngine(df)
    st = df[df["Score_Group"] == "ST"].sort_values("OptiScout_Score", ascending=False)
    res = eng.find_similar_players(st["Row_Key"].iloc[0], top_n=10, max_age=40)
    assert len(res) == 10 and (res["Similarity_Score"] > 0).all()
    # FotMob verisi olmayan hedef de hata vermeden sonuc alir (eksik metrikler notr doldurulur)
    df2 = df.copy()
    key = st["Row_Key"].iloc[1]
    df2.loc[df2["Row_Key"] == key, ["npxG_adj", "xA_adj", "Box_Touches_adj", "Chances_adj"]] = np.nan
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
    """Lig bilgisi yokken az dakikalı oyuncunun skoru 50'ye çekilir; eşiği geçen oyuncu değişmez."""
    import pandas as pd
    from data_processor import FootballDataProcessor
    df = pd.DataFrame({"Min": [300, 900, 1500], "OptiScout_Score": [80.0, 80.0, 30.0]})
    out = FootballDataProcessor._apply_confidence(df.copy())
    assert out.loc[0, "OptiScout_Score"] < 72 and out.loc[0, "OptiScout_Raw"] == 80.0
    assert out.loc[1, "OptiScout_Score"] == 80.0 and out.loc[2, "OptiScout_Score"] == 30.0
    assert out.loc[1, "Score_Confidence"] == 100


def test_confidence_target_is_the_players_own_league():
    """Aynı ham skor ve dakika: zayıf ligdeki oyuncu kendi liginin ortalamasına çekilir; küçük ligde 50 kullanılır."""
    import pandas as pd
    from data_processor import MIN_LEAGUE_PLAYERS, FootballDataProcessor
    n = MIN_LEAGUE_PLAYERS
    def league(name, level, size):
        return [{"League": name, "Min": 1500.0, "OptiScout_Score": level}] * size \
            + [{"League": name, "Min": 225.0, "OptiScout_Score": 60.0}]
    df = pd.DataFrame(league("Guclu", 50.0, n) + league("Zayif", 30.0, n) + league("Kucuk", 30.0, 5))
    out = FootballDataProcessor._apply_confidence(df)
    low = out[out["Min"] == 225].set_index("League")["OptiScout_Score"]
    assert abs(low["Guclu"] - 55) < 0.2 and abs(low["Zayif"] - 45) < 0.3 and low["Kucuk"] == 55.0
    assert (out.loc[out["Min"] == 1500, "OptiScout_Score"] == out.loc[out["Min"] == 1500, "OptiScout_Raw"]).all()


def test_low_minute_players_do_not_outscore_regulars_in_any_league(df):
    """Az oynayanların lig ortalaması düzenli oynayanlarınkini geçmemeli (50'ye çekerken 3 ligde geçiyordu)."""
    low = df[df["Min"] < 900].groupby("League")["OptiScout_Score"].mean()
    reg = df[df["Min"] >= 900].groupby("League")["OptiScout_Score"].mean()
    assert (low < reg + 1.0).all(), (low - reg).round(1).to_dict()


def _fake_lists(monkeypatch, lists):
    import scripts.update_fotmob_players as up
    monkeypatch.setattr(up, "fetch_json", lambda url, tries=3: lists.get(url.rsplit("/", 1)[1][:-5]))
    return up.fetch_league_players(1, 1, pause=0).set_index("FotMob_Player_Id")


def _lst(*rows):
    return {"TopLists": [{"StatList": [
        {"ParticiantId": p, "ParticipantName": f"P{p}", "TeamName": "T", "StatValue": v, "SubStatValue": s,
         "MinutesPlayed": m} for p, v, s, m in rows]}]}


def test_detail_zero_only_when_known(monkeypatch):
    """Listede olmayan oyuncu: mac esigini gectiyse 0, gecmediyse bos; lig listeyi vermiyorsa herkes bos."""
    out = _fake_lists(monkeypatch, {
        "mins_played": _lst(
            (1, 900, 10, 900), (2, 900, 10, 900), (3, 600, 7, 600), (4, 900, 10, 900)),
        # 3 numara 600 dakikaya ragmen esigin altinda; 1 numara yalnizca 107 dakikayla listede
        "accurate_pass": _lst((1, 20.0, 80, 107), (2, 30.0, 85, 900), (4, 15.0, 70, 900)),
        "total_tackle": _lst((1, 2.0, 5.0, 107)),
        "accurate_long_balls": _lst((2, 3.0, 50.0, 900)),
        "total_high_claim": _lst((4, 1.0, 10.0, 900)),
        "penalty_won": _lst((3, 1.0, 0.5, 600)),
        "ball_recovery": _lst((1, 3.0, 4.0, 107), (4, 1.0, 10.0, 900)),
        "poss_won_att_3rd": _lst((2, 1.0, 0.5, 900)),
        "_goals_prevented": _lst((4, -1.5, 12.0, 900)),
    })
    assert out.loc[1, "FM_Tackles"] == 5 and out.loc[2, "FM_Tackles"] == 0
    assert np.isnan(out.loc[3, "FM_Tackles"])                      # bilinmiyor, 0 degil
    assert out.loc[2, "FM_Acc_Long_Balls"] == 30 and out.loc[1, "FM_Acc_Long_Balls"] == 0
    assert np.isnan(out.loc[4, "FM_Acc_Long_Balls"])               # kaleci: listede hic yer almaz
    assert out["FM_Pens_Won"].tolist() == [0, 0, 1, 0]
    # Skora giren metriklerde de ayni kural
    assert out.loc[2, "FM_Recoveries"] == 0 and np.isnan(out.loc[3, "FM_Recoveries"])
    assert out.loc[2, "FM_Poss_Won_Att3rd"] == 10 and out.loc[1, "FM_Poss_Won_Att3rd"] == 0
    assert np.isnan(out.loc[3, "FM_Poss_Won_Att3rd"])
    assert out.loc[4, "FM_Goals_Prevented"] == -1.5 and out["FM_Goals_Prevented"].notna().sum() == 1
    # Lig listeyi hic vermiyorsa (404): 0 degil, bos
    assert not {"FM_xG", "FM_xA", "FM_Errors_Shot"} & set(out.columns)


def test_committed_data_has_no_fake_zeros():
    """300+ dakika oynayip hicbir top kazanma ve savunma aksiyonu olmayan oyuncu olamaz; xG vermeyen
    ligde herkesin xG'si 0 olamaz (0 ile "bilinmiyor" karismis demektir)."""
    fm = pd.read_csv(dp.FOTMOB_PATH)
    fake = fm[(fm["FM_Min"] >= 300) & (fm["FM_Recoveries"] == 0) & (fm["FM_Def_Actions"] == 0)]
    assert len(fake) <= 3, fake["Row_Key"].head(10).tolist()
    for col in ["FM_xG", "FM_xA", "FM_Chances", "FM_Box_Touches", "FM_Recoveries"]:
        top = fm.groupby("League_Folder")[col].max()
        assert (top.dropna() > 0).all(), (col, top[top == 0].index.tolist())


def test_detail_metrics_attached_but_not_scored(df, monkeypatch):
    """Profil ayrintilari veriye eklenir ama hicbir skoru degistirmez."""
    fm = pd.read_csv(dp.FOTMOB_PATH)
    if "FM_Tackles" not in fm.columns:
        pytest.skip("fotmob_players.csv henuz ayrinti sutunlarini icermiyor")
    cb = df[df["Score_Group"] == "CB"]
    st = df[df["Score_Group"] == "ST"]
    assert cb["Clearances_p90"].median() > 3 * st["Clearances_p90"].median()
    assert st["BigChances_Missed_p90"].median() > cb["BigChances_Missed_p90"].median()
    assert not any(c.endswith("_adj") for c in dp.FOTMOB_DETAIL.values())
    tmp = os.path.join(os.path.dirname(dp.FOTMOB_PATH), "_test_fotmob_detail.csv")
    fm.drop(columns=[c for c in dp.FOTMOB_DETAIL if c in fm.columns]).to_csv(tmp, index=False)
    monkeypatch.setattr(dp, "FOTMOB_PATH", tmp)
    try:
        without = dp.FootballDataProcessor().clean_and_engineer(270)
    finally:
        os.remove(tmp)
    assert without["Tackles_p90"].isna().all()
    for col in ["OptiScout_Score", "Defensive_Score", "Attacking_Score", "Goalkeeping_Score"]:
        pd.testing.assert_series_equal(df[col], without[col])
