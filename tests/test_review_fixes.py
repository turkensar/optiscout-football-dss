"""Aralık 2026 dış incelemesinde bulunan dört hatanın kalıcı testleri: satış bütçesi, fırsat eşiği,
lig filtresinin skoru değiştirmesi ve aynı adlı farklı oyuncular."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import FootballDataProcessor, add_decision_score  # noqa: E402
from squad_optimizer import SquadOptimizer  # noqa: E402
from value_model import UNDERPRICED_RATIO, MarketValueModel  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return FootballDataProcessor().clean_and_engineer(270)


# ---- 1) Satış geliri alımı aşabilir
def _small_club(sale_m):
    subs = ["Goalkeeper", "Left-Back", "Centre-Back", "Centre-Back", "Right-Back", "Defensive Midfield",
            "Central Midfield", "Central Midfield", "Left Winger", "Right Winger", "Centre-Forward"]
    pos = {"Goalkeeper": "GK", "Left-Back": "DF", "Centre-Back": "DF", "Right-Back": "DF",
           "Defensive Midfield": "MF", "Central Midfield": "MF"}

    def player(name, sub, score, value_m, squad="A"):
        return dict(Player=name, Player_ID=name, Row_Key=name, Age=25, Squad=squad, Primary_Pos=pos.get(sub, "FW"),
                    TM_Sub_Position=sub, OptiScout_Score=score, Market_Value_EUR=value_m * 1e6, Min=1000,
                    Key_Player=name != "yedek")
    rows = [player(str(i), s, 50, 2) for i, s in enumerate(subs)]
    rows += [player("yedek", "Goalkeeper", 20, sale_m), player("aday", "Centre-Forward", 90, 5, "B")]
    return SquadOptimizer(pd.DataFrame(rows))


@pytest.mark.parametrize("sale_m", [5, 10])
@pytest.mark.parametrize("required", [[], ["ST"]])
def test_sale_income_may_exceed_purchases(sale_m, required):
    r = _small_club(sale_m).plan_transfers("A", budget_eur=0, max_signings=1, allow_sales=True, max_sales=1,
                                           realistic=False, allow_out_of_position=False, priority_roles=required)
    assert r["plan"]["status"] == "Optimal"
    assert r["signings"]["Player_ID"].tolist() == ["aday"]
    assert r["sale_revenue_eur"] - r["spent_eur"] == pytest.approx((sale_m - 5) * 1e6)


def test_sale_still_cannot_exceed_budget():
    r = _small_club(4).plan_transfers("A", budget_eur=0, max_signings=1, allow_sales=True, max_sales=1,
                                      realistic=False, allow_out_of_position=False)
    assert r["signings"].empty and r["sold"].empty  # 4 M€ satış 5 M€'luk alıma yetmez


# ---- 2) Fırsat listesinde yalnızca gerçekten ucuz görünenler
def test_opportunities_are_underpriced(df):
    vm = MarketValueModel(df).fit()
    kw = dict(max_age=27, leagues=["Süper Lig"], top_n=1000)
    opp, everyone = vm.opportunities(**kw), vm.opportunities(min_ratio=0, **kw)
    assert (opp["Pred_Value_EUR"] / opp["Market_Value_EUR"] >= UNDERPRICED_RATIO).all()
    assert set(opp["Row_Key"]) < set(everyone["Row_Key"])
    assert opp["Is_Current_Club"].all()


# ---- 3) Lig filtresi skoru değiştirmez
def test_league_filter_does_not_change_scores():
    from ui import common
    pool = common._optimizer.__wrapped__ if hasattr(common._optimizer, "__wrapped__") else common._optimizer
    full = pool(270, (0.7, 0.2)).df.set_index("Row_Key")["Decision_Score"]
    res = common._cached_optimize.__wrapped__("tr", 270, (0.7, 0.2), ("Süper Lig",), ())
    xi = res["squad"]
    assert (xi["League"] == "Süper Lig").all()
    assert xi["Decision_Score"].tolist() == full.reindex(xi["Row_Key"]).tolist()


# ---- 4) Aynı ad ve doğum yılındaki farklı kişiler
def test_same_name_players_are_separate(df):
    tm = pd.to_numeric(df["TM_Player_ID"], errors="coerce")
    assert (tm.groupby(df["Player_ID"]).nunique() <= 1).all()
    vit = df[(df["Player"] == "Vitinha") & df["Squad"].isin(["Paris SG", "Genoa"])]
    if len(vit) == 2:
        assert vit["Player_ID"].nunique() == 2 and vit["Is_Current_Club"].all()
        opt = SquadOptimizer(add_decision_score(df, 0.7))
        res = opt.optimize_starting_xi(locked_ids=vit["Player_ID"].tolist())
        assert set(vit["Player_ID"]) <= set(res["squad"]["Player_ID"])


def test_one_transfermarkt_id_is_one_player(df):
    names = df.dropna(subset=["TM_Player_ID"]).groupby("TM_Player_ID")["Player_ID"].nunique()
    assert (names <= 1).all(), names[names > 1]


def test_split_keeps_transferred_player_together():
    d = pd.DataFrame({"Player_ID": ["a|2000"] * 2 + ["b|2000"] * 3, "TM_Player_ID": [1, 1, 2, 3, None]})
    out = FootballDataProcessor._split_same_name_players(d)["Player_ID"].tolist()
    assert out == ["a|2000", "a|2000", "b|2000#2", "b|2000#3", "b|2000"]


def test_negative_net_spend_is_readable():
    from ui.common import fmt_value
    assert fmt_value(-6) == "−€6M" and fmt_value(-0.5) == "−€500K" and fmt_value(6) == "€6M"


# ---- 2. adım: skor düzeltmeleri
def test_on_off_does_not_affect_scores(df):
    """On-Off tekrarlanmayan bir gürültü; hiçbir değeri skoru değiştirmez."""
    proc = FootballDataProcessor()
    raw = proc.load_raw_data()
    raw["On-Off"] = 50.0
    proc.load_raw_data = lambda: raw
    pd.testing.assert_series_equal(proc.clean_and_engineer(270)["OptiScout_Score"], df["OptiScout_Score"])


def test_keeper_save_rate_uses_fbref_definition(df):
    gk = df[(df["Score_Group"] == "GK") & (df["SoTA"] > 0)]
    assert (100 * (gk["SoTA"] - gk["GA"]) / gk["SoTA"] - gk["Save%"]).abs().max() < 0.06


def test_penalties_do_not_raise_attacking_score():
    """Aynı oyuncuya 5 penaltı golü eklemek hücum skorunu artırmaz."""
    proc = FootballDataProcessor(external_metrics=False)
    base = proc.clean_and_engineer(270)
    key = base[(base["Score_Group"] == "ST") & (base["PK"] == 0) & base["Is_Reference"]].iloc[0]["Row_Key"]
    raw = proc.load_raw_data()
    row = (raw["Player"] + "|" + pd.to_numeric(raw["Born"], errors="coerce").fillna(0).astype(int).astype(str) + "|"
           + raw["Squad"]) == key
    assert row.sum() == 1
    for col in ("Gls", "PK", "PKatt", "G+A"):
        raw.loc[row, col] = pd.to_numeric(raw.loc[row, col]) + 5
    proc.load_raw_data = lambda: raw
    after = proc.clean_and_engineer(270).set_index("Row_Key").loc[key]
    before = base.set_index("Row_Key").loc[key]
    assert after["Gls"] == before["Gls"] + 5
    assert after["Attacking_Score"] == before["Attacking_Score"]


def test_estimated_npxg_matches_real_one(df):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fotmob_pages.csv")
    m = df.merge(pd.read_csv(path)[["Row_Key", "FP_npxG", "FP_Min"]], on="Row_Key").dropna(subset=["FP_npxG", "FM_npxG"])
    m = m[(m["FP_Min"] - m["FM_Min"]).abs() < 5]  # iki dosya aynı maçları kapsıyorsa
    if len(m) < 50:
        pytest.skip("oyuncu sayfaları eski")
    assert m["FM_npxG"].corr(m["FP_npxG"]) > 0.98
    assert (m["FM_npxG"] - m["FP_npxG"]).abs().mean() < 0.1


def test_rates_use_exact_minutes(df):
    osi = df[df["Gls"] >= 5]
    assert ((osi["Gls"] * 90 / osi["Min"]).round(2) - osi["Gls_p90"]).abs().max() < 0.011


def test_rank_of_player_above_the_whole_reference():
    from data_processor import _rank_fraction
    assert _rank_fraction(3, 0, 3, [False])[0] == 1.0                      # üç referansı da geçti
    assert _rank_fraction(0, 0, 3, [False])[0] == 0.25                     # dört kişide sonuncu
    ref = pd.Series([1, 2, 2, 5])
    left, right = ref.searchsorted(ref, "left"), ref.searchsorted(ref, "right")
    assert list(_rank_fraction(left, right - left, 4, [True] * 4)) == ref.rank(pct=True).tolist()
