"""Scout raporu: PNG ve PDF üretilir, boyut A4 (150 dpi)."""
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import player_profile as pp  # noqa: E402
import scout_report  # noqa: E402
from data_processor import FootballDataProcessor  # noqa: E402
from similarity_engine import PlayerSimilarityEngine  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return FootballDataProcessor().clean_and_engineer(min_minutes=270)


def test_report_png_and_pdf(df):
    from PIL import Image
    for group in ["ST", "GK"]:
        row = df[df["Score_Group"] == group].sort_values("OptiScout_Score", ascending=False).iloc[0]
        key = row["Row_Key"]
        sim = PlayerSimilarityEngine(df).find_similar_players(target_key=key, top_n=5)
        png, pdf = scout_report.render_scout_report(pp.header(row), pp.profile_table(df, key), sim, "test")
        assert Image.open(io.BytesIO(png)).size == (scout_report.W, scout_report.H)
        assert pdf[:5] == b"%PDF-" and len(pdf) > 10_000


def test_report_without_similar_players(df):
    row = df.iloc[0]
    png, pdf = scout_report.render_scout_report(pp.header(row), pp.profile_table(df, row["Row_Key"]), None, "")
    assert png and pdf[:5] == b"%PDF-"
