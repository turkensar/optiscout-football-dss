"""Benzer oyuncu aramasında kanat yönü / baskın ayak tercihi ve karışık tarih biçimleri."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_processor import FootballDataProcessor  # noqa: E402
from scripts.build_market_values import load_transfermarkt  # noqa: E402
from similarity_engine import PlayerSimilarityEngine as Engine  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return FootballDataProcessor().clean_and_engineer(270)


@pytest.fixture(scope="module")
def target(df):
    """En çok oynayan, sol ayaklı sağ kanat (güncel kulübünde)."""
    m = (df["TM_Sub_Position"] == "Right Winger") & (df["TM_Foot"] == "left") & df["Is_Current_Club"].astype(bool)
    return df[m].sort_values("Min", ascending=False).iloc[0]["Row_Key"]


def test_only_mode_keeps_same_side_and_foot(df, target):
    res = Engine(df).find_similar_players(target, top_n=100, max_age=99, side="only", foot="only")
    assert len(res) >= 20
    assert res["TM_Sub_Position"].map(Engine.SIDES).eq("right").all()
    assert res["TM_Foot"].isin(["left", "both"]).all()


def test_prefer_mode_reorders_but_keeps_scores_and_players(df, target):
    eng = Engine(df)
    a = eng.find_similar_players(target, top_n=5000, max_age=99).set_index("Row_Key")
    b = eng.find_similar_players(target, top_n=5000, max_age=99, side="prefer", foot="prefer").set_index("Row_Key")
    assert set(a.index) == set(b.index)
    pd.testing.assert_series_equal(a["Similarity_Score"].sort_index(), b["Similarity_Score"].sort_index())

    def share(t):
        top = t.head(20)
        return (top["TM_Sub_Position"].map(Engine.SIDES).eq("right") & top["TM_Foot"].isin(["left", "both"])).mean()
    assert share(b) > share(a)


def test_preference_factor_rules():
    v = pd.Series(["left", "right", "both", None])
    f = Engine._preference_factor
    assert f("left", v, "prefer").tolist() == [1.0, Engine.MISMATCH, 1.0, Engine.UNKNOWN]
    assert f("left", v, "only").tolist() == [1.0, 0.0, 1.0, 0.0]
    for unknown in (None, float("nan"), "both"):  # hedefin bilgisi yoksa / çift ayaklıysa süzme yok
        assert f(unknown, v, "only").eq(1.0).all()
    with pytest.raises(ValueError):
        f("left", v, "bilinmeyen")


def test_foot_is_on_by_default_only_for_wide_and_defensive_roles():
    assert {g for g in ("GK", "CB", "FB", "DM", "CM", "AM", "W", "ST", None)
            if Engine.default_foot_mode(g) == "prefer"} == {"W", "FB", "CB"}


def test_old_club_rows_are_not_suggested(df, target):
    eng = Engine(df)
    res = eng.find_similar_players(target, top_n=5000, max_age=99)
    current = df.set_index("Row_Key")["Is_Current_Club"].astype(bool)
    assert current.loc[res["Row_Key"]].all()
    assert len(eng.find_similar_players(target, top_n=5000, max_age=99, current_only=False)) >= len(res)


def test_birth_year_is_read_from_both_date_formats(tmp_path):
    cols = dict(sub_position="Left Winger", foot="right", contract_expiration_date=None)
    kaggle, live = tmp_path / "players.csv", tmp_path / "live.csv"
    pd.DataFrame([dict(player_id=1, name="Eski Kayit", date_of_birth="1998-06-09 00:00:00", last_season=2026,
                       current_club_name="A", market_value_in_eur=1e6, **cols)]).to_csv(kaggle, index=False)
    pd.DataFrame([dict(player_id=2, name="Yeni Kayit", date_of_birth="2005-05-15", scraped="2026-12-16",
                       current_club_name="B", market_value_in_eur=2e6, **cols)]).to_csv(live, index=False)
    tm = load_transfermarkt(str(kaggle), str(live)).set_index("player_id")
    assert tm["birth_year"].to_dict() == {1: 1998, 2: 2005}


def test_contract_dates_with_time_part_are_not_lost(df):
    raw = df["TM_Contract_Expiry"].dropna().astype(str)
    timed = raw[(raw.str.len() > 10) & (raw.str[:4].astype(int) >= 2028)].index
    if len(timed) == 0:
        pytest.skip("veride saatli tarih kalmadi")
    moved = df.loc[timed, "Contract_Status"].eq("moved")
    assert df.loc[timed, "Contract_Expiry"][~moved].notna().all()


def test_old_club_contract_is_dropped_when_live_club_differs(tmp_path):
    kaggle, live = tmp_path / "players.csv", tmp_path / "live.csv"
    base = dict(sub_position="Goalkeeper", foot="right", date_of_birth="2001-07-02")
    pd.DataFrame([
        dict(player_id=1, name="Tasinan", current_club_name="Brighton & Hove Albion", market_value_in_eur=1e6,
             contract_expiration_date="2027-06-30 00:00:00", last_season=2026, **base),
        dict(player_id=2, name="Kalan", current_club_name="1.FSV Mainz 05", market_value_in_eur=1e6,
             contract_expiration_date="2028-06-30 00:00:00", last_season=2026, **base)]).to_csv(kaggle, index=False)
    pd.DataFrame([
        dict(player_id=1, name="Tasinan", current_club_name="Coventry City", market_value_in_eur=2e6,
             contract_expiration_date=None, scraped="2026-12-16", **base),
        dict(player_id=2, name="Kalan", current_club_name="1.FSV Mainz 05", market_value_in_eur=2e6,
             contract_expiration_date=None, scraped="2026-12-16", **base)]).to_csv(live, index=False)
    tm = load_transfermarkt(str(kaggle), str(live)).set_index("player_id")
    assert pd.isna(tm.loc[1, "contract_expiration_date"])
    assert str(tm.loc[2, "contract_expiration_date"]).startswith("2028-06-30")
