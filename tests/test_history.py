"""Form geçmişi: farklı tarihlerin skorları aynı yöntemle hesaplanmış olmalı."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import headtohead as h2h  # noqa: E402
from scripts.snapshot import build_snapshot  # noqa: E402


def test_players_who_did_not_play_keep_their_score():
    """Oynamayan oyuncunun skoru ancak rol havuzu değiştiği için az oynar. Büyük fark, skor yönteminin
    değiştiğini gösterir: `python scripts/snapshot.py --rebuild` ile geçmişi yeniden üretin."""
    hist = h2h.load_history()
    dates = [d for d in sorted(hist["Date"].unique()) if d >= pd.Timestamp("2026-11-17")]
    for a, b in zip(dates, dates[1:]):
        m = hist[hist["Date"] == a].merge(hist[hist["Date"] == b], on=["Player_ID", "Squad"], suffixes=("_a", "_b"))
        same = m[(m["Min_a"] == m["Min_b"]) & (m["Min_a"] >= 180)]
        diff = (same["OptiScout_Score_a"] - same["OptiScout_Score_b"]).abs().mean()
        assert len(same) < 50 or diff < 1.5, f"{a:%d.%m} -> {b:%d.%m}: ortalama fark {diff:.1f}"


def test_latest_snapshot_matches_current_code():
    """Son anlık görüntü bugünkü kod ve verinin sonucuyla aynı (yöntem değişip geçmiş unutulmasın)."""
    hist = h2h.load_history()
    last = hist[hist["Date"] == hist["Date"].max()]
    m = last.merge(build_snapshot(), on=["Player_ID", "Squad"], suffixes=("_a", "_b"))
    m = m[m["Min_a"] == m["Min_b"]]
    assert len(m) > 0.9 * len(last)
    assert (m["OptiScout_Score_a"] - m["OptiScout_Score_b"]).abs().mean() < 0.5
