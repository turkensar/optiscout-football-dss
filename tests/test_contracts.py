import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data_processor as dp  # noqa: E402
from data_processor import FootballDataProcessor  # noqa: E402
from squad_optimizer import SquadOptimizer  # noqa: E402


@pytest.fixture(scope="module")
def df():
    out = FootballDataProcessor().clean_and_engineer(min_minutes=270)
    # Kilit oyuncu primi ve yaz transferi çarpanı bedeli piyasa değerinin üstüne çıkarabilir;
    # "indirim kadroyu kötüleştirmez" yalnızca değerle sınırlı bu sütun için kesin doğrudur.
    out["Discounted_EUR"] = np.minimum(out["Est_Fee_EUR"], out["Market_Value_EUR"])
    return out


def test_contract_classification_and_fee_factors():
    t = pd.DataFrame({
        "Min%": [50.0] * 5,  # rotasyon oyuncusu: rol carpani 1.0
        "Market_Value_EUR": [10e6, 10e6, 10e6, 10e6, 10e6],
        "TM_Contract_Expiry": ["2027-06-30", "2028-06-30", "2030-06-30", None, "2025-06-30"],
    })
    out = FootballDataProcessor._attach_contract_costs(t)
    assert out["Contract_Status"].tolist() == ["free", "last_year", "long", "unknown", "unknown"]
    assert out["Est_Fee_EUR"].tolist() == pytest.approx(
        [10e6 * dp.FEE_FACTOR_FREE, 10e6 * dp.FEE_FACTOR_LAST_YEAR, 10e6, 10e6, 10e6])
    # Veri tarihinden once bitmis gorunen sozlesme eskimis kayittir -> bilinmiyor (tam bedel)


def test_estimated_fee_bounds_and_key_player_premium(df):
    v = df[df["Market_Value_EUR"].notna()]
    max_factor = max(dp.IMPORTANCE_FACTORS.values())
    assert (v["Est_Fee_EUR"] <= v["Market_Value_EUR"] * max_factor + 1e-6).all()
    assert set(df["Contract_Status"]) <= {"free", "last_year", "long", "unknown", "moved"}
    # Uzun sozlesmeli kilit oyuncu piyasa degerinin ustunde, kenardaki oyuncu altinda satilir
    young = v["Age"] < dp.VETERAN_NO_PREMIUM_AGE
    key_long = v[(v["Importance"] == "key") & (v["Contract_Status"] == "long") & young]
    fringe_long = v[(v["Importance"] == "fringe") & (v["Contract_Status"] == "long")]
    assert (key_long["Est_Fee_EUR"] > key_long["Market_Value_EUR"]).all()
    # Kariyerinin sonundaki oyuncuya prim yok: bedel piyasa değerini geçmez
    vet = v[~young]
    assert (vet["Est_Fee_EUR"] <= vet["Market_Value_EUR"] + 1e-6).all()
    assert (fringe_long["Est_Fee_EUR"] < fringe_long["Market_Value_EUR"]).all()
    # Bedelsiz oyuncuya prim uygulanmaz
    free = v[v["Contract_Status"] == "free"]
    assert (free["Est_Fee_EUR"] <= free["Market_Value_EUR"] * dp.FEE_FACTOR_FREE + 1e-6).all()


@pytest.mark.parametrize("budget", [30e6, 100e6])
def test_optimizer_budget_uses_selected_cost_column(df, budget):
    opt = SquadOptimizer(df)
    r = opt.optimize_starting_xi(max_avg_age=26.5, budget_eur=budget, cost_column="Est_Fee_EUR")
    assert r["status"] == "Optimal"
    assert r["squad"]["Est_Fee_EUR"].sum() <= budget + 1e-6
    assert r["total_cost_eur"] == pytest.approx(r["squad"]["Est_Fee_EUR"].sum())
    # Indirimli maliyetle ayni butce en az piyasa degeri kadar iyi kadro kurar
    base = opt.optimize_starting_xi(max_avg_age=26.5, budget_eur=budget)
    cheap = opt.optimize_starting_xi(max_avg_age=26.5, budget_eur=budget, cost_column="Discounted_EUR")
    assert cheap["avg_effective_score"] >= base["avg_effective_score"] - 0.1


def test_transfer_plan_with_contract_costs(df):
    opt = SquadOptimizer(df)
    mv = opt.plan_transfers("Juventus", budget_eur=20e6, max_signings=2, cost_column="Market_Value_EUR")
    fee = opt.plan_transfers("Juventus", budget_eur=20e6, max_signings=2, cost_column="Est_Fee_EUR")
    assert fee["signings"]["Est_Fee_EUR"].sum() <= 20e6 + 1e-6
    assert fee["spent_eur"] == pytest.approx(fee["signings"]["Est_Fee_EUR"].sum())
    cheap = opt.plan_transfers("Juventus", budget_eur=20e6, max_signings=2, cost_column="Discounted_EUR")
    assert cheap["plan"]["avg_effective_score"] >= mv["plan"]["avg_effective_score"] - 0.1


@pytest.mark.parametrize("squad,tm_club", [
    ("Espanyol", "RCD Espanyol Barcelona"), ("Auxerre", "AJ Auxerre"), ("Paris FC", "Paris FC"),
])
def test_club_names_match(squad, tm_club):
    assert dp.normalize_club(squad) == dp.normalize_club(tm_club)


def test_different_clubs_do_not_match():
    for a, b in [("Paris FC", "Paris Saint-Germain"), ("Dundee", "Dundee United FC"),
                 ("Barcelona", "RCD Espanyol Barcelona")]:
        assert dp.normalize_club(a) != dp.normalize_club(b)


def test_moved_uses_squad_majority_for_unrecognised_names():
    t = pd.DataFrame({
        "Squad": ["AEK Athens"] * 7,
        "TM_Club": ["Athlitiki Enosi Konstantinoupoleos"] * 5 + ["PAOK", None],
    })
    assert dp.moved_since_snapshot(t).tolist() == [False] * 5 + [True, False]


def test_moved_player_gets_no_contract_discount():
    t = pd.DataFrame({
        "Min%": [20.0, 50.0, 90.0],
        "Market_Value_EUR": [10e6] * 3,
        "TM_Contract_Expiry": ["2028-06-30"] * 3,  # normalde "son yılı" indirimi
        "Moved_Since_Snapshot": [True] * 3,
    })
    out = FootballDataProcessor._attach_contract_costs(t)
    assert out["Contract_Status"].tolist() == ["moved"] * 3
    assert out["Contract_Expiry"].isna().all()
    assert out["Est_Fee_EUR"].tolist() == pytest.approx(
        [10e6 * dp.FEE_FACTOR_RECENT_MOVE, 10e6 * dp.FEE_FACTOR_RECENT_MOVE,
         10e6 * dp.IMPORTANCE_FACTORS["key"]])


def _write_squad(tmp_path, overrides):
    """Auxerre'den Paris FC'ye geçmiş iki oyuncu + contract_overrides.csv."""
    market = tmp_path / "mv.csv"
    pd.DataFrame({
        "Row_Key": ["A|2000|Paris FC", "B|2000|Paris FC"],
        "TM_Club": ["AJ Auxerre"] * 2,
        "Market_Value_EUR": [3e6, 4e6],
        "TM_Contract_Expiry": ["2028-06-30"] * 2,
    }).to_csv(market, index=False)
    path = tmp_path / "contract_overrides.csv"
    path.write_text(overrides, encoding="utf-8")
    proc = FootballDataProcessor(market_path=str(market), contract_overrides_path=str(path),
                                 overrides_path=str(tmp_path / "yok.csv"))
    players = pd.DataFrame({"Row_Key": ["A|2000|Paris FC", "B|2000|Paris FC"], "Player": ["A", "B"],
                            "Squad": ["Paris FC"] * 2, "Primary_Pos": ["FW"] * 2, "Min%": [50.0] * 2})
    return proc._attach_market_values(players)


def test_contract_overrides_beat_transfermarkt(tmp_path):
    out = _write_squad(tmp_path, "Player,Squad,Contract_Expiry,Market_Value_EUR,Note\n"
                                 "A,Paris FC,2029-06-30,8000000,x\n"
                                 "B,Paris FC,,15000000,y\n")
    assert out["Contract_Source"].tolist() == ["Elle düzeltme"] * 2
    # A: elle girilen tarih "moved" kuralını ezer
    assert out["Contract_Status"].tolist() == ["long", "moved"]
    assert out["Contract_Expiry"].iloc[0] == "2029-06"
    assert out["Market_Value_EUR"].tolist() == [8e6, 15e6]
    assert out["Est_Fee_EUR"].tolist() == pytest.approx([8e6, 15e6 * dp.FEE_FACTOR_RECENT_MOVE])


@pytest.mark.parametrize("date,expected", [("", 30e6), ("2026-12-01", 30e6), ("2026-12-20", 8e6)])
def test_manual_value_does_not_override_newer_live_value(tmp_path, monkeypatch, date, expected):
    # Yazın girilen €8M, 16 Aralık'ta çekilen €30M'yi ezmesin; çekimden sonraki düzeltme geçerli olsun
    live = tmp_path / "live.csv"
    pd.DataFrame({"player_id": [7], "market_value_in_eur": [30e6], "scraped": ["2026-12-16"]}).to_csv(live, index=False)
    monkeypatch.setattr(dp, "TM_LIVE_PATH", str(live))
    ov = tmp_path / "ov.csv"
    ov.write_text(f"Player,Squad,Contract_Expiry,Market_Value_EUR,Date\nA,Paris FC,2029-06-30,8000000,{date}\n",
                  encoding="utf-8")
    df = pd.DataFrame({"Player": ["A"], "Squad": ["Paris FC"], "TM_Player_ID": [7.0], "TM_Club": ["Paris FC"],
                       "Market_Value_EUR": [30e6], "Moved_Since_Snapshot": [False]})
    out = FootballDataProcessor(contract_overrides_path=str(ov))._apply_contract_overrides(df)
    assert out["Market_Value_EUR"].iloc[0] == expected
    assert out["Override_Expiry"].iloc[0] == pd.Timestamp("2029-06-30")   # tarih düzeltmesi hep geçerli


@pytest.mark.parametrize("content,message", [
    ("Player,Squad,Contract_Expiry\nA,Paris FC,30.06.2029\n", "YYYY-MM-DD"),
    ("Player,Squad,Contract_Expiry\nA,Paris FC,2029-13-01\n", "YYYY-MM-DD"),
    ("Player,Squad\nA,Paris FC\n", "eksik sütun"),
    ("Player,Squad,Contract_Expiry,Market_Value_EUR\nA,Paris FC,,8M\n", "pozitif"),
])
def test_invalid_contract_override_is_rejected(tmp_path, content, message):
    with pytest.raises(ValueError, match=message):
        _write_squad(tmp_path, content)


@pytest.mark.parametrize("full_min,light_min,expected", [
    (990, 1440, "light.csv"), (1440, 990, "full.csv"), (990, 990, "full.csv"),
])
def test_newest_big5_file_is_used(tmp_path, full_min, light_min, expected):
    for name, minutes in [("full.csv", full_min), ("light.csv", light_min)]:
        pd.DataFrame({"Player": ["A"], "Min": [minutes]}).to_csv(tmp_path / name, index=False)
    proc = FootballDataProcessor(full_path=str(tmp_path / "full.csv"), light_path=str(tmp_path / "light.csv"),
                                 leagues_dir=str(tmp_path / "yok"))
    assert proc.load_raw_data()["Min"].max() == max(full_min, light_min)
    assert proc.source_file == expected
