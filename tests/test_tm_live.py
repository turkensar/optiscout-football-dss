"""Transfermarkt'tan elle cekilen guncel degerler: ayrıştırma ve Kaggle verisinin ustune yazma."""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_market_values import apply_live_values  # noqa: E402
from scripts.import_tm_live import main as import_main, parse_date, parse_value  # noqa: E402


def test_parse_value_and_date():
    assert parse_value("€120.00M") == 120_000_000
    assert parse_value("€900k") == 900_000
    assert parse_value("€1.20bn") == 1_200_000_000
    assert np.isnan(parse_value("-"))
    assert parse_date("22/04/1992 (34)") == "1992-04-22"
    assert parse_date("30/06/2028") == "2028-06-30"
    assert parse_date("Jun 30, 2028") == "2028-06-30"
    assert parse_date("-") is None


def _rows():
    return [
        dict(league="ES1", club="Real Madrid", club_id="418", player_id="861410", name="Arda Güler",
             position="Attacking Midfield", dob="25/02/2005 (21)", foot="left", joined="", contract="30/06/2029",
             mv="€120.00M"),
        dict(league="ES1", club="Real Madrid", club_id="418", player_id="999999", name="Yeni Oyuncu",
             position="Centre-Back", dob="01/01/2006 (20)", foot="right", joined="", contract="-", mv="€5.00M"),
    ]


def test_import_and_overlay(tmp_path):
    src = tmp_path / "rows.json"
    src.write_text(json.dumps(_rows()), encoding="utf-8")
    out = tmp_path / "live.csv"
    assert import_main([str(src), "--date", "2026-12-16", "--out", str(out)]) == 0
    live = pd.read_csv(out)
    assert set(live["player_id"]) == {861410, 999999}

    kaggle = pd.DataFrame([
        dict(player_id=861410, name="Arda Güler", current_club_name="Real Madrid Club de Fútbol",
             market_value_in_eur=45_000_000, contract_expiration_date="2029-06-30", sub_position="Right Winger",
             foot="left", date_of_birth="2005-02-25", last_season=2025),
        dict(player_id=1, name="Baska Oyuncu", current_club_name="X", market_value_in_eur=1_000_000,
             contract_expiration_date="2027-06-30", sub_position="Goalkeeper", foot="right",
             date_of_birth="1990-01-01", last_season=2025),
    ])
    tm = apply_live_values(kaggle, str(out)).set_index("player_id")
    assert tm.loc[861410, "market_value_in_eur"] == 120_000_000
    assert tm.loc[861410, "current_club_name"] == "Real Madrid"
    assert tm.loc[861410, "sub_position"] == "Attacking Midfield"
    assert tm.loc[1, "market_value_in_eur"] == 1_000_000  # dokunulmaz
    # Kaggle'da olmayan yeni oyuncu eklenir; sozlesmesi bos kalir
    assert tm.loc[999999, "market_value_in_eur"] == 5_000_000
    assert pd.isna(tm.loc[999999, "contract_expiration_date"])


def test_reimport_replaces_league_rows(tmp_path):
    src = tmp_path / "rows.json"
    out = tmp_path / "live.csv"
    src.write_text(json.dumps(_rows()), encoding="utf-8")
    import_main([str(src), "--date", "2026-12-16", "--out", str(out)])
    # Ikinci cekimde yeni oyuncu kadrodan cikmis
    src.write_text(json.dumps(_rows()[:1]), encoding="utf-8")
    import_main([str(src), "--date", "2026-12-23", "--out", str(out)])
    live = pd.read_csv(out)
    assert list(live["player_id"]) == [861410]
    assert live["scraped"].iloc[0] == "2026-12-23"


def test_no_live_file_is_noop(tmp_path):
    kaggle = pd.DataFrame([dict(player_id=1, name="A", market_value_in_eur=1.0)])
    assert apply_live_values(kaggle, str(tmp_path / "yok.csv")).equals(kaggle)
