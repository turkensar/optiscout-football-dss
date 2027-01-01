"""Değeri artacaklar: eğitim tablosu, sınav raporu ve canlı girdiler."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import value_growth as vg  # noqa: E402
from data_processor import FootballDataProcessor  # noqa: E402
from scripts.build_growth_data import cohort, label  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return FootballDataProcessor().clean_and_engineer(270)


@pytest.fixture(scope="module")
def pred(df):
    return vg.GrowthModel().predict(df)


def test_training_table_is_anonymous_and_complete():
    t = pd.read_csv(vg.TRAIN_PATH)
    assert list(t.columns) == ["Year"] + vg.FEATURES + ["Up", "Down"]  # ad / numara yok
    assert len(t) > 25000 and not (t["Up"] & t["Down"]).any()
    assert np.exp(t["LogV0"]).min() >= vg.MIN_VALUE_EUR * 0.99


def test_report_beats_simple_rules():
    r = vg.load_report()
    wf = r["walk_forward"]
    assert wf["top10"]["up"] > 2 * wf["all_up"]
    assert wf["top10"]["up"] > wf["youngest10_up"] + 0.05  # yalnızca yaşa bakmaktan iyi
    assert all(abs(b["predicted"] - b["up"]) < 0.06 for b in r["calibration"])  # olasılıklar tutuyor


def test_live_features_match_training_scale(df, pred):
    x, t = vg.live_features(df).loc[pred.index], pd.read_csv(vg.TRAIN_PATH)
    assert set(x["Pos"].dropna()) <= set(t["Pos"].dropna())
    for c in ("Age", "LogV0", "GA90", "Share", "TeamGD", "ClubV"):
        assert abs(x[c].median() - t[c].median()) < 0.5 * t[c].std(), c


def test_predictions_are_sensible(pred):
    assert len(pred) > 3000 and pred["P_Up"].between(0, 1).all() and pred["P_Down"].between(0, 1).all()
    assert 0.15 < pred["P_Up"].mean() < 0.45
    young, old = pred[pred["Age"] <= 21], pred[pred["Age"] >= 30]
    assert young["P_Up"].mean() > 2 * old["P_Up"].mean() and young["P_Down"].mean() < old["P_Down"].mean()
    assert pred["Min"].min() >= vg.MIN_MINUTES and pred["Is_Current_Club"].all()


def test_players_without_fresh_value_are_left_out(df, tmp_path):
    assert vg.GrowthModel().predict(df, live_path=str(tmp_path / "yok.csv")).empty
    live = set(pd.read_csv(vg.TM_LIVE_PATH)["player_id"])
    assert set(vg.GrowthModel().predict(df)["TM_Player_ID"]) <= live


def test_cohort_never_sees_the_future():
    """5 Ocak'tan sonraki maç ve değer girdilere karışmaz; sonraki değer yalnızca etikette kullanılır."""
    day = pd.Timestamp
    app = pd.DataFrame([dict(game_id=i, player_id=1, player_club_id=10, date=d, goals=g, assists=0, minutes_played=90, season=2022)
                        for i, (d, g) in enumerate([(day("2022-09-01") + pd.Timedelta(days=7 * k), 0) for k in range(10)]
                                                   + [(day("2023-02-01"), 5)])])
    games = pd.DataFrame([dict(game_id=i, season=2022, date=d, home_club_id=10, away_club_id=20, home_club_goals=1,
                               away_club_goals=0) for i, d in enumerate(app["date"])])
    val = pd.DataFrame([dict(player_id=1, date=day(d), market_value_in_eur=v)
                        for d, v in (("2022-12-20", 1e6), ("2023-03-01", 2e6), ("2023-12-20", 3e6), ("2024-06-01", 9e6))])
    players = pd.DataFrame({"date_of_birth": [day("2002-01-05")], "sub_position": ["Left Winger"]}, index=[1])
    row = label(cohort({"app": app, "games": games, "val": val, "players": players}, 2023)).iloc[0]
    assert row["Min"] == 900 and row["GA90"] == 0 and row["V0"] == 1e6 and row["V1"] == 3e6 and row["Up"] == 1
    assert row["Share"] == 1.0 and row["TeamGD"] == 1.0
