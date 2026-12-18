"""Veri guncelleme betiklerinin ag gerektirmeyen kisimlari."""

import json
import os

import pandas as pd
import pytest

from scripts import update_data
from scripts.add_league import read_fbref_table

from scripts.update_leagues import UpdateError as LeagueUpdateError, count_rows, table_html_to_csv

FBREF_HTML = """
<html><body>
<div id="all_stats_standard"><!--
<table id="stats_standard">
<thead>
<tr class="over_header"><th colspan="4"></th><th colspan="2" class="over_header">Playing Time</th></tr>
<tr><th data-stat="ranker">Rk</th><th data-stat="player">Player</th><th data-stat="team">Squad</th>
<th data-stat="position">Pos</th><th data-stat="minutes">Min</th><th data-stat="goals">Gls</th>
<th data-stat="matches">Matches</th></tr>
</thead>
<tbody>
<tr><th data-stat="ranker">1</th><td data-stat="player" data-append-csv="abc123"><a>Kerem Aktürkoğlu</a></td>
<td data-stat="team">Fenerbahçe</td><td data-stat="position">FW,MF</td><td data-stat="minutes">1,234</td>
<td data-stat="goals">5</td><td data-stat="matches">Matches</td></tr>
<tr class="thead"><th>Rk</th><th>Player</th><th>Squad</th><th>Pos</th><th>Min</th><th>Gls</th><th>Matches</th></tr>
<tr><th data-stat="ranker">2</th><td data-stat="player" data-append-csv="def456">Mauro Icardi</td>
<td data-stat="team">Galatasaray</td><td data-stat="position">FW</td><td data-stat="minutes">450</td>
<td data-stat="goals">3</td><td data-stat="matches">Matches</td></tr>
</tbody></table>
--></div></body></html>
"""


def test_html_table_inside_comment_converts_to_fbref_csv(tmp_path):
    pytest.importorskip("bs4")
    text = table_html_to_csv(FBREF_HTML, "stats_standard")
    assert count_rows(text) == 2
    path = tmp_path / "stats.csv"
    path.write_text(text, encoding="utf-8")
    df = read_fbref_table(str(path))
    assert list(df["Player"]) == ["Kerem Aktürkoğlu", "Mauro Icardi"]
    assert list(df["FBref_ID"]) == ["abc123", "def456"]
    # binlik ayirici temizlenir
    assert df.loc[0, "Min"] in (1234, "1234")


def test_missing_table_raises():
    pytest.importorskip("bs4")
    with pytest.raises(LeagueUpdateError):
        table_html_to_csv("<html></html>", "stats_keeper")


def test_build_light_keeps_existing_columns_in_order(tmp_path):
    light = pd.DataFrame({"Player": ["A", "B"], "Squad": ["X", "Y"], "Comp": ["eng Premier League"] * 2,
                          "Min": [900, 450], "Min%": [50.0, 25.0]})
    light_path = tmp_path / "light.csv"
    light.to_csv(light_path, index=False)
    full = light.assign(Min=[990, 540], Extra_stats_misc=[1, 2])[["Extra_stats_misc", "Min%", "Min", "Comp",
                                                                   "Squad", "Player"]]
    full_path = tmp_path / "full.csv"
    full.to_csv(full_path, index=False)

    new = update_data.build_light(str(full_path), str(light_path))
    assert list(new.columns) == list(light.columns)
    assert list(new["Min"]) == [990, 540]


def test_build_light_rejects_missing_columns_and_shrunken_files(tmp_path):
    light = pd.DataFrame({"Player": list("ABCDE"), "Squad": "X", "Comp": "c", "Min": 100, "onG": 1})
    light_path = tmp_path / "light.csv"
    light.to_csv(light_path, index=False)

    no_col = tmp_path / "no_col.csv"
    light.drop(columns="onG").to_csv(no_col, index=False)
    with pytest.raises(update_data.UpdateError, match="eksik"):
        update_data.build_light(str(no_col), str(light_path))

    small = tmp_path / "small.csv"
    light.head(2).to_csv(small, index=False)
    with pytest.raises(update_data.UpdateError, match="supheli"):
        update_data.build_light(str(small), str(light_path))


def test_committed_light_file_matches_versions_file():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base, "data", "data_versions.json"), encoding="utf-8") as fh:
        versions = json.load(fh)
    for key in ("big5_updated", "transfermarkt_snapshot"):
        pd.Timestamp(versions[key])  # gecerli tarih
    from scripts.update_leagues import LEAGUES
    assert set(versions["leagues"]) <= set(LEAGUES)  # yalnizca bilinen ligler
    for d in versions["leagues"].values():
        pd.Timestamp(d)


def test_saved_page_detection():
    pytest.importorskip("bs4")
    from scripts.update_leagues import detect_saved_page
    html = ('<html><head><link rel="canonical" href="https://fbref.com/en/comps/26/stats/Super-Lig-Stats">'
            '</head><body>' + FBREF_HTML + '</body></html>')
    assert detect_saved_page(html) == ("super_lig", "stats")
    assert detect_saved_page(FBREF_HTML) is None  # canonical yoksa taninmaz


def test_new_league_is_registered_from_saved_page(monkeypatch):
    pytest.importorskip("bs4")
    import scripts.update_leagues as ul
    monkeypatch.setattr(ul, "LEAGUES", dict(ul.BUILTIN_LEAGUES))
    page = ('<html><head><link rel="canonical" href="https://fbref.com/en/comps/10/stats/Championship-Stats">'
            '</head><body><a href="/en/country/AUT/Austria-Football">Austria Leagues</a>'  # ust menu
            '<p><strong>Governing Country</strong>: <a href="https://fbref.com/en/country/ENG/England-Football">'
            'England</a> <span class="f-i f-gb-eng" style="">eng</span></p>' + FBREF_HTML + '</body></html>')
    assert ul.detect_saved_page(page) is None  # kayit istenmezse taninmaz
    assert ul.detect_saved_page(page, register=True) == ("championship", "stats")
    assert ul.LEAGUES["championship"] == (10, "Championship", "eng Championship")
    assert ul.page_url(10, "Championship", "stats") == "https://fbref.com/en/comps/10/stats/Championship-Stats"
    # Big-5 adiyla cakisan lig ayristirilir
    br = (page.replace("comps/10/stats/Championship", "comps/24/stats/Serie-A")
          .replace("country/ENG", "country/BRA").replace(">eng<", ">br<"))
    assert ul.detect_saved_page(br, register=True) == ("brasileirao", "stats")
    folder, entry = ul.new_league_entry(99, "Serie-A", "XYZ")
    assert entry[2] == "xyz Serie A (XYZ)" and folder == "serie_a_xyz"


def test_pages_saved_at_different_times_are_flagged(monkeypatch):
    import scripts.update_leagues as ul
    day = 24 * 3600
    times = {("super_lig", n): 10 * day for n in ul.PAGES}
    times[("super_lig", "playingtime")] = 0  # haftalar once kaydedilmis
    monkeypatch.setattr(ul, "SAVED_MTIMES", times)
    assert ul.stale_pages("super_lig") == ["playingtime"]
    times[("super_lig", "playingtime")] = 10 * day - 3600  # ayni oturum
    assert ul.stale_pages("super_lig") == []


def test_stale_source_warning(capsys):
    import datetime as dt
    update_data.warn_if_stale("Transfermarkt", "2026-09-05", dt.date(2026, 11, 17))
    assert "73 gundur" in capsys.readouterr().out
    update_data.warn_if_stale("Big-5", "2026-11-16", dt.date(2026, 11, 17))
    update_data.warn_if_stale("Big-5", None, dt.date(2026, 11, 17))
    assert capsys.readouterr().out == ""


def test_stale_warning_mentions_live_leagues(capsys, monkeypatch):
    """Kaggle eski ama ligler elle guncellenmis: sari uyari yerine bilgi notu, ligler sayilir."""
    import datetime as dt
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    today = dt.date(2026, 12, 18)
    update_data.warn_if_stale("Transfermarkt (Kaggle)", "2026-07-06", today,
                              live_dates={"GB1": "2026-12-17", "ES1": "2026-12-16"})
    out = capsys.readouterr().out
    assert out.startswith("::notice::") and "2 ligin" in out and "ES1, GB1" in out
    # Elle cekilen degerler de eskidiyse yine sari uyari
    update_data.warn_if_stale("Transfermarkt (Kaggle)", "2026-07-06", today, live_dates={"GB1": "2026-08-01"})
    assert capsys.readouterr().out.startswith("::warning::")


def test_mhtml_saved_page_is_read_as_utf8(tmp_path):
    """Chrome'un 'Web sayfasi, tek dosya' (.mhtml) kaydi: quoted-printable, karakter kumesi yazilmamis."""
    pytest.importorskip("bs4")
    import quopri
    from scripts.update_leagues import detect_saved_page, index_saved_pages
    html = ('<html><head><link rel="canonical" href="https://fbref.com/en/comps/26/stats/Super-Lig-Stats">'
            '</head><body>' + FBREF_HTML + '</body></html>')
    body = quopri.encodestring(html.encode("utf-8")).decode("ascii")
    mhtml = ("From: <Saved by Blink>\r\nSnapshot-Content-Location: https://fbref.com/en/comps/26/stats/Super-Lig-Stats\r\n"
             "MIME-Version: 1.0\r\nContent-Type: multipart/related;\r\n\ttype=\"text/html\";\r\n\tboundary=\"----B\"\r\n\r\n"
             "------B\r\nContent-Type: text/html\r\nContent-Transfer-Encoding: quoted-printable\r\n"
             "Content-Location: https://fbref.com/en/comps/26/stats/Super-Lig-Stats\r\n\r\n"
             + body.replace("\n", "\r\n") + "\r\n------B--\r\n")
    # write_bytes: Windows'ta write_text "\n"i "\r\n"ye cevirip satir sonlarini bozar
    (tmp_path / "Süper Lig Player Stats _ FBref.com.mhtml").write_bytes(mhtml.encode("ascii"))
    found = index_saved_pages(str(tmp_path))
    assert list(found) == [("super_lig", "stats")]
    text = table_html_to_csv(found[("super_lig", "stats")], "stats_standard")
    assert "Kerem Aktürkoğlu" in text and "�" not in text


def test_transfermarkt_date_does_not_advance_when_source_unchanged():
    v = {"transfermarkt_sha256": "abc", "transfermarkt_snapshot": "2026-07-06"}
    assert update_data.transfermarkt_date("abc", "2026-12-03", v) == "2026-07-06"
    assert update_data.transfermarkt_date("def", "2026-12-03", v) == "2026-12-03"
    assert update_data.transfermarkt_date("abc", "2026-12-03", {}) == "2026-12-03"


def test_mark_updated_writes_only_updated_leagues(tmp_path, monkeypatch):
    from scripts import update_leagues
    (tmp_path / "data_versions.json").write_text(
        json.dumps({"leagues": {"super_lig": "2026-11-01", "eredivisie": "2026-11-01"}, "leagues_updated": "x"}),
        encoding="utf-8")
    monkeypatch.setattr(update_leagues, "DATA_DIR", str(tmp_path))
    update_leagues.mark_updated(["super_lig"])
    v = json.loads((tmp_path / "data_versions.json").read_text(encoding="utf-8"))
    assert v["leagues"]["eredivisie"] == "2026-11-01"
    assert v["leagues"]["super_lig"] != "2026-11-01"
    assert "leagues_updated" not in v


def test_snapshot_skips_unchanged_data_and_is_reproducible(tmp_path):
    from scripts.snapshot import save_snapshot, same_data
    snap = pd.DataFrame({"Player_ID": ["a|2000", "b|1999"], "Squad": ["X", "Y"], "Min": [900, 450],
                         "OptiScout_Score": [55.0, None]})
    p1 = save_snapshot(snap, "2026-11-30", history_dir=str(tmp_path))
    assert p1 and os.path.exists(p1)
    # Ayni veri -> yeni dosya yok
    assert save_snapshot(snap.copy(), "2026-12-07", history_dir=str(tmp_path)) is None
    # Dakika degisti -> yazilir
    snap2 = snap.assign(Min=[990, 450])
    assert not same_data(snap, snap2)
    p2 = save_snapshot(snap2, "2026-12-07", history_dir=str(tmp_path))
    assert p2.endswith("2026-12-07.csv.gz")
    # Ayni icerik ayni bayt dizisini uretir (gzip zaman damgasi yok): git gereksiz fark gormez
    before = open(p2, "rb").read()
    save_snapshot(snap2, "2026-12-07", history_dir=str(tmp_path), force=True)
    assert open(p2, "rb").read() == before


def test_committed_history_is_consistent():
    import glob
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(base, "data", "history", "*.csv.gz")))
    assert len(files) >= 3
    for f in files:
        h = pd.read_csv(f)
        assert {"Player_ID", "League", "Min", "OptiScout_Score"} <= set(h.columns)
        assert h["OptiScout_Score"].dropna().between(0, 100).all()
