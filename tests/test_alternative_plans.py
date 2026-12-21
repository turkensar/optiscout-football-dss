"""Alternatif transfer planları ve "bu oyuncuyu istemiyorum" (aday dışı bırakma)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import FootballDataProcessor, add_decision_score  # noqa: E402
from squad_optimizer import SquadOptimizer  # noqa: E402

KW = dict(formation="4-3-3", budget_eur=60e6, max_signings=3, max_signing_age=28)


@pytest.fixture(scope="module")
def opt():
    df = add_decision_score(FootballDataProcessor().clean_and_engineer(min_minutes=270), 0.7)
    return SquadOptimizer(df, score_column="Decision_Score")


@pytest.fixture(scope="module")
def club_and_plan(opt):
    for club in ["Fenerbahçe", "Rennes", "Brighton"]:
        if club in set(opt.df["Squad"]):
            res = opt.plan_transfers(club, **KW)
            if res["plan"]["status"] == "Optimal" and not res["signings"].empty:
                return club, res
    pytest.skip("uygun kulüp yok")


def test_excluded_player_is_never_signed(opt, club_and_plan):
    club, a = club_and_plan
    rejected = a["signings"]["Player_ID"].iloc[0]
    r = opt.plan_transfers(club, excluded_ids=[rejected], **KW)
    assert r["excluded_by_user"] == 1
    assert rejected not in set(r["signings"]["Player_ID"])
    for cand in r["candidates"].values():
        assert cand.empty or rejected not in set(cand["Player_ID"])
    # Reddetmek planı iyileştiremez (aday havuzu küçüldü)
    assert r["plan"]["avg_effective_score"] <= a["plan"]["avg_effective_score"] + 1e-9


def test_alternative_plans_use_disjoint_names_and_get_no_better(opt, club_and_plan):
    club, a = club_and_plan
    alts = opt.alternative_plans(club, n_plans=2, skip_ids=a["signings"]["Player_ID"].tolist(), **KW)
    assert alts, "en az bir alternatif plan bekleniyor"
    seen = set(a["signings"]["Player_ID"])
    prev = a["plan"]["avg_effective_score"]
    for p in alts:
        ids = set(p["signings"]["Player_ID"])
        assert not ids & seen
        seen |= ids
        assert p["plan"]["avg_effective_score"] <= prev + 1e-9
        prev = p["plan"]["avg_effective_score"]
        assert p["spent_eur"] <= KW["budget_eur"] + 1


def test_transfer_frontier_is_monotone_and_marks_pareto(opt, club_and_plan):
    club, _ = club_and_plan
    kw = {k: v for k, v in KW.items() if k != "budget_eur"}
    fr = opt.transfer_frontier(club, [0, 20e6, 60e6], **kw)
    ok = fr[fr["Score"].notna()]
    assert len(ok) == 3
    # Bütçe artınca skor düşmez, harcama bütçeyi aşmaz; en ucuz nokta (0 €) hep verimli
    assert ok["Score"].is_monotonic_increasing
    assert (ok["Spent_M"] <= ok["Budget_M"] + 1e-6).all()
    assert ok.iloc[0]["Efficient"] and ok.iloc[0]["N_Signings"] == 0
