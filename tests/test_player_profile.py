"""Oyuncu profili: rol içi yüzdelikler, güçlü/zayıf yönler, okunur ifadeler."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import player_profile as pp  # noqa: E402
from data_processor import FootballDataProcessor  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return FootballDataProcessor().clean_and_engineer(min_minutes=270)


def test_percentiles_are_within_role_and_bounded(df):
    top = df.sort_values("OptiScout_Score", ascending=False).iloc[0]
    t = pp.profile_table(df, top["Row_Key"])
    assert not t.empty
    assert t["Percentile"].between(0, 100).all()
    peers = (df["Score_Group"] == top["Score_Group"]).sum()
    assert (t["Peers"] <= peers).all()


def test_lower_is_better_metric_is_inverted():
    pool = pd.DataFrame({
        "Row_Key": [f"p{i}" for i in range(20)], "Score_Group": ["DM"] * 20, "Primary_Pos": ["MF"] * 20,
        "Poss_Lost_p90": list(range(20)),  # p0 en az top kaybeden
    })
    t = pp.profile_table(pool, "p0")
    row = t[t["Metric"] == "Poss_Lost_p90"].iloc[0]
    assert row["Percentile"] >= 95  # en az kaybeden en iyisi


def test_strengths_and_weaknesses_thresholds():
    t = pd.DataFrame({"Label": list("abcdef"), "Percentile": [95, 80, 71, 50, 30, 10],
                      "Value_Text": [""] * 6})
    strong, weak = pp.strengths_weaknesses(t)
    assert strong["Label"].tolist() == ["a", "b", "c"]
    assert weak["Label"].tolist() == ["f", "e"]


def test_describe_wording():
    assert pp.describe(95) == "rolünde ilk %5"
    assert pp.describe(99.8) == "rolünde ilk %1"
    assert pp.describe(20) == "rolünde son %20"


def test_value_verdict_thresholds():
    assert pp.value_verdict(2.0)[1] == "green"
    assert pp.value_verdict(0.5)[1] == "red"
    assert pp.value_verdict(1.0)[1] == "blue"
    assert pp.value_verdict(float("nan"))[0] == "Tahmin yok"


def test_form_summary():
    s = pd.DataFrame({"Date": pd.to_datetime(["2026-11-17", "2026-12-01", "2026-12-14"]),
                      "OptiScout_Score": [55.0, 61.0, 58.5], "Min": [600, 780, 900]})
    f = pp.form_summary(s)
    assert f["points"] == 3 and f["change"] == 3.5 and f["added_minutes"] == 300 and f["best"] == 61.0
    assert pp.form_summary(s.iloc[:1])["points"] == 1


def test_detail_table_direction_and_missing():
    n = 20
    pool = pd.DataFrame({
        "Row_Key": [f"p{i}" for i in range(n)], "Score_Group": ["CB"] * n, "Primary_Pos": ["DF"] * n,
        "FM_Tackles": [float(i) for i in range(n)], "Tackles_p90": [i / 10 for i in range(n)],
        "FM_Errors_Shot": [float(i) for i in range(n)], "Errors_Shot_p90": [i / 10 for i in range(n)],
        "FM_Blocks": [None] + [1.0] * (n - 1), "Blocks_p90": [None] + [0.1] * (n - 1),
    })
    t = pp.detail_table(pool, "p0").set_index("Metric")
    assert t.loc["FM_Tackles", "Percentile"] < 10          # en az mudahale
    assert t.loc["FM_Errors_Shot", "Percentile"] > 90      # en az hata: az olan iyi
    assert "FM_Blocks" not in t.index                      # bilinmeyen metrik 0 diye yazilmaz
    assert t.loc["FM_Errors_Shot", "Direction"] == "az olan iyi"


def test_detail_table_role_lists(df):
    from data_processor import FOTMOB_DETAIL
    assert {c for c, _, _ in pp.DETAIL_GK + pp.DETAIL_DEFENSIVE} == set(FOTMOB_DETAIL)
    assert {c for c, _, _ in pp.DETAIL_ATTACKING} == {c for c, _, _ in pp.DETAIL_DEFENSIVE}
    top = df[df["Score_Group"] == "GK"].sort_values("Min", ascending=False).iloc[0]
    if pd.notna(top["FM_High_Claims"]):
        t = pp.detail_table(df, top["Row_Key"])
        assert t["Metric"].iloc[0] == "FM_High_Claims" and "FM_Tackles" not in set(t["Metric"])
