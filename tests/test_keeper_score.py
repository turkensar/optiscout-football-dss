"""Kaleci skoru: takımın değil kalecinin payı, lig ortalaması ve lig gücü."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_processor as dp  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return dp.FootballDataProcessor().clean_and_engineer(270)


def test_weights_sum_to_one_and_skip_team_driven_saves():
    assert abs(sum(w for w, _ in dp.GK_WEIGHTS.values()) - 1) < 1e-9
    assert "Saves_adj" not in dp.GK_WEIGHTS
    assert abs(sum(dp.ROLE_WEIGHTS["GK"].values()) - 1) < 1e-9
    own = dp.GK_WEIGHTS["SavePct_adj"][0] + dp.GK_WEIGHTS["Goals_Prevented_adj"][0]
    assert own >= 0.75


def _keepers(**over):
    base = dict(Primary_Pos="GK", Is_Reference=True, League="A", GA=30.0, SoTA=100.0)
    return pd.DataFrame([{**base, **over}, base, {**base, "League": "B", "GA": 40.0}, {**base, "League": "B", "GA": 40.0},
                         {**base, "Primary_Pos": "FW", "GA": np.nan, "SoTA": np.nan}])


def test_save_pct_is_relative_to_own_league():
    d = _keepers()
    dp.FootballDataProcessor._keeper_rates(d)
    # ikisi de kendi liginin ortalamasında: ham %70 ve %60 olsa da aynı puan
    assert np.allclose(d["SavePct_adj"].iloc[:4], 65.0)
    assert np.isnan(d["SavePct_adj"].iloc[4])
    better = _keepers(GA=20.0)
    dp.FootballDataProcessor._keeper_rates(better)
    assert better["SavePct_adj"].iloc[0] > better["SavePct_adj"].iloc[1]


def test_league_strength_changes_save_pct_only_mildly(df):
    gk = df[(df["Score_Group"] == "GK") & ~df["Is_Reference"]]
    out = dp.FootballDataProcessor()._league_adjust(gk.copy(), {lg: 0.8 for lg in gk["League"].unique()})
    drop = gk["SavePct_adj"] - out["SavePct_adj"]
    assert drop.between(0.2, 4.0).all()  # tam çarpan olsaydı ~7-8 puan düşerdi
    assert (out["Goals_Prevented_adj"].dropna() < gk["Goals_Prevented_adj"].dropna()).all()


def test_keeper_score_depends_less_on_team_strength(df):
    """Takım gücü (kaleci dışındaki oyuncuların +/-'si) ile lig içi ilişki; eski formülde 0,72 idi."""
    field = df[df["Score_Group"] != "GK"].groupby("Squad")[["+/-", "Min"]].sum()
    gk = df[(df["Score_Group"] == "GK") & (df["Min"] >= 900)].copy()
    gk["team"] = gk["Squad"].map(field["+/-"] / field["Min"])

    def within(s):
        return s - s.groupby(gk["League"]).transform("mean")
    assert within(gk["OptiScout_Score"]).corr(within(gk["team"])) < 0.68


def test_table_without_keepers_is_handled():
    d = _keepers().iloc[4:].reset_index(drop=True)
    dp.FootballDataProcessor._keeper_rates(d)
    assert d["SavePct_adj"].isna().all()
