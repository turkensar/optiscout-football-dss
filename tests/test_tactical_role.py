"""Oyun tarzı etiketi: tanımlar, skorlara dokunmama, kaliteyi değil tercihi ölçme, arama filtresi."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tactical_role as tr  # noqa: E402
from data_processor import FootballDataProcessor, ROLE_GROUP_LABELS  # noqa: E402
from similarity_engine import PlayerSimilarityEngine  # noqa: E402


@pytest.fixture(scope="module")
def base():
    return FootballDataProcessor().clean_and_engineer(270)


@pytest.fixture(scope="module")
def df(base):
    return tr.attach(base)


def test_definitions_are_consistent(base):
    known = set(base.columns) | {"Dribbles_p90"}
    names = [n for s in tr.STYLES.values() for n in s]
    assert len(names) == len(set(names)) and tr.ALL_ROUND not in names
    for group, styles in tr.STYLES.items():
        assert group in ROLE_GROUP_LABELS and len(styles) >= 3
        for weights in styles.values():
            assert abs(sum(weights.values()) - 1) < 1e-9
            assert set(weights) <= known


def test_scores_and_rows_are_untouched(base, df):
    pd.testing.assert_frame_equal(df[base.columns], base)


def test_labels_cover_most_players_and_respect_minutes(df):
    d = df[df["Score_Group"].isin(tr.STYLES)]
    assert d.loc[d["Min"] >= tr.MIN_MINUTES, "Play_Style"].notna().mean() > 0.8
    assert d.loc[d["Min"] < tr.MIN_MINUTES, "Play_Style"].isna().all()
    assert df.loc[df["Score_Group"] == "GK", "Play_Style"].isna().all()
    # Her tarz gerçekten kullanılıyor; hiçbiri rolü tek başına kaplamıyor
    for group, styles in tr.STYLES.items():
        share = d.loc[d["Score_Group"] == group, "Play_Style"].value_counts(normalize=True)
        assert all(0.05 < share.get(s, 0) < 0.60 for s in styles), (group, share.to_dict())


def test_style_is_not_quality(df):
    """Etiket "ne kadar iyi"yi söylemez: tarz puanları oyuncu içinde ortalanmıştır."""
    sc = df["Play_Style_Scores"].dropna()
    assert sc.map(lambda s: abs(sum(s.values())) < 0.06).all()


def test_label_text():
    assert tr.style_label({"Play_Style": "Pivot", "Play_Style_2": None}) == "Pivot"
    assert tr.style_label({"Play_Style": "Pivot", "Play_Style_2": "Bitirici"}) == "Pivot / Bitirici"
    assert tr.style_label({"Play_Style": float("nan")}) == "—"


def test_missing_metrics_give_no_label(base):
    bare = base.drop(columns=["Aerials_Won_p90", "Clearances_p90", "Blocks_p90", "Duels_Won_p90"])
    out = tr.attach(bare)
    assert out.loc[out["Score_Group"] == "ST", "Play_Style"].isna().all()


def test_same_style_filter_in_similarity(df):
    st = df[(df["Score_Group"] == "ST") & (df["Play_Style"] == "Pivot")].sort_values("Min", ascending=False).iloc[0]
    res = PlayerSimilarityEngine(df).find_similar_players(st["Row_Key"], top_n=20, max_age=99, same_play_style=True)
    assert len(res) == 20 and res["Play_Style"].eq("Pivot").all()
