"""Dil desteği: her metnin İngilizcesi var mı, değer yerleri aynı mı, etiketler çakışıyor mu, sayfalar açılıyor mu?"""
import ast
import json
import os
import string
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import i18n  # noqa: E402

TURKISH = set("çğıöşüÇĞİÖŞÜ")
SOURCES = ["app.py", "headtohead.py", "player_profile.py", "scout_report.py", "squad_optimizer.py",
           "scripts/backtest.py", "scripts/calibrate_leagues.py"] + \
          [f"ui/{n}" for n in sorted(os.listdir(os.path.join(ROOT, "ui"))) if n.endswith(".py")] + \
          [f"views/{n}" for n in sorted(os.listdir(os.path.join(ROOT, "views"))) if n.endswith(".py")]


@pytest.fixture(autouse=True)
def _reset_language():
    yield
    i18n.set_language("tr")


def _tree(path):
    with open(os.path.join(ROOT, path), encoding="utf-8-sig") as fh:
        return ast.parse(fh.read())


def _code_texts() -> dict:
    """Koddaki T("...") metinleri -> ilk geçtiği yer."""
    out = {}
    for path in SOURCES:
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "T" and node.args:
                arg = node.args[0]
                assert not isinstance(arg, ast.JoinedStr), f"{path}:{node.lineno} T içinde f-string"
                if isinstance(arg, ast.Constant):
                    out.setdefault(arg.value, f"{path}:{node.lineno}")
    return out


def _label_texts() -> dict:
    """Sözlüklerde ya da veri sütunlarında duran, ekrana yazılırken çevrilen etiketler."""
    import data_processor as dp
    import headtohead as h2h
    import player_profile as pp
    import scout_report as sr
    import tactical_role as tr
    import team_style as ts
    from scripts.import_tm_live import TM_LEAGUES
    from ui import common

    texts = {}

    def add(where, values):
        for v in values:
            texts.setdefault(v, where)

    for name in ("COLUMN_LABELS", "SUB_POSITION_TR", "AXIS_LABELS", "LEAGUE_FOLDER_NAMES", "FOOT_TR",
                 "ROLE_GROUP_LABELS"):
        add(name, getattr(common, name)._source.values())
    add("ROLE_TR", h2h.ROLE_TR._source.values())
    add("SUB_LABELS", h2h.SUB_LABELS._source.values())
    stats = [s for group in (h2h.ROLE_STATS, pp._EXTRA_STATS) for lst in group.values() for s in lst]
    add("ROLE_STATS", [s[1] for s in stats] + [s[2] for s in stats if "%" in s[2]])
    add("DETAIL", [d[1] for d in pp.DETAIL_GK + pp.DETAIL_DEFENSIVE + pp.PAGE_GK + pp.PAGE_OUTFIELD])
    add("DIRECTION_TR", pp.DIRECTION_TR.values())
    add("goal_breakdown", ["sol ayak", "sağ ayak", "kafa", "ceza sahası dışından", "serbest vuruştan", "penaltı"])
    add("scout_report", list(sr._RADAR_SHORT) + list(sr._RADAR_SHORT.values()) + list(sr._FOOT.values()))
    add("STYLES", [tr.ALL_ROUND] + [s for group in tr.STYLES.values() for s in group])
    add("TEAM_STYLE", [lab for lab, _ in ts.FEATURES.values()])
    add("contract", list(dp.CONTRACT_STATUS_LABELS.values()) + list(dp.IMPORTANCE_LABELS.values())
        + ["Yaz transferi", "Elle düzeltme"])
    add("TM_LEAGUES", TM_LEAGUES.values())
    add("comparison", ["Skor", "Alt skor", "İstatistik", "Bilgi", "OptiScout form skoru", "Karar skoru", "Dakika", "Yaş"])
    add("value_model", ["+10 OptiScout puanı"])
    add("watchlist", ["Dosya okunamadı (JSON değil).", "Bu bir OptiScout izleme listesi değil."])
    with open(os.path.join(ROOT, "data", "backtest_report.json"), encoding="utf-8") as fh:
        rep = json.load(fh)
    for part in ("year", "next_update"):
        add("backtest", [q["group"] for q in rep[part]["quintiles"] if not q["group"].isdigit()])
    add("backtest", [m["model"] for m in rep["year"]["growth"]["models"]] + ["hepsi"])
    for node in ast.walk(_tree("scripts/data_quality.py")):  # uyarılar: found.append(("metin", {...}))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "append" \
                and getattr(getattr(node.func, "value", None), "id", "") == "found":
            add("data_quality", [node.args[0].elts[0].value])
    return texts


def _needed() -> dict:
    return {**_label_texts(), **_code_texts()}


SAME_IN_BOTH = {"—"}


def _is_turkish(text: str) -> bool:
    return bool(set(text) & TURKISH)


def _fields(text: str) -> list:
    """Değer yerleri: [(ad, biçim)]. Tarih biçimi (%d.%m / %d %b) dile göre değişebilir."""
    return sorted((f, "tarih" if spec.startswith("%d") else spec)
                  for _, f, spec, _ in string.Formatter().parse(text) if f is not None)


def test_every_text_is_translated():
    en = i18n.catalog("en")
    missing = {t: where for t, where in _needed().items() if t not in en and t not in SAME_IN_BOTH}
    # Türkçe harf içermeyen ve sözlükte olmayan metin iki dilde aynı olabilir (ör. "OptiScout", "xG /90")
    missing = {t: w for t, w in missing.items() if _is_turkish(t) or w.split(":")[0].endswith(".py")}
    assert not missing, f"{len(missing)} metnin İngilizcesi yok (locales/en.json): {list(missing.items())[:10]}"


def test_no_stale_translations():
    needed = _needed()
    stale = [t for t in i18n.catalog("en") if t not in needed]
    assert not stale, f"Kodda kullanılmayan çeviri: {stale[:10]}"


def test_placeholders_match():
    for tr, en in i18n.catalog("en").items():
        if "%{" in tr and "<extra>" in tr:  # plotly şablonu: değişkenler aynı kalmalı
            continue
        try:
            a, b = _fields(tr), _fields(en)
        except ValueError:
            continue
        assert a == b, (tr, en)


def test_english_texts_are_english():
    allowed = ("Süper Lig", "Brasileirão", "Türkçe")
    for tr, en in i18n.catalog("en").items():
        text = en
        for a in allowed:
            text = text.replace(a, "")
        assert not _is_turkish(text), (tr, en)
        assert tr[:1].isspace() == en[:1].isspace() and tr[-1:].isspace() == en[-1:].isspace(), (tr, en)


def test_no_untranslated_ui_text():
    """Arayüz dosyalarında T dışında kalan Türkçe metin olmamalı (sözlükler ve açıklamalar hariç)."""
    own = {"Süper Lig", "Fenerbahçe", "Kerem Aktürkoğlu", "Atlético Madrid"}
    for path in [s for s in SOURCES if s.startswith(("views/", "ui/", "app.py"))]:
        tree, skip = _tree(path), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                skip.add(id(node.value))
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("T", "TMap"):
                skip |= {id(n) for a in node.args for n in ast.walk(a)}
            if isinstance(node, ast.keyword) and node.arg == "show_spinner":  # iki dilli yazılır
                skip.add(id(node.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip \
                    and _is_turkish(node.value) and node.value not in own:
                ok = path in ("views/methodology.py",) or node.value in ("_ctx", " yaş (26 yaşa göre)")
                assert ok, f"{path}:{node.lineno} T(...) ile sarılmamış: {node.value!r}"


def test_labels_stay_unique_in_english():
    """İki sütun aynı İngilizce adı alırsa tablo hata verir."""
    from ui import common
    i18n.set_language("en")
    for name in ("COLUMN_LABELS", "AXIS_LABELS", "SUB_POSITION_TR", "ROLE_GROUP_LABELS"):
        values = list(getattr(common, name).values())
        dup = {v for v in values if values.count(v) > 1}
        assert not dup, (name, dup)


def test_helpers_follow_language():
    assert i18n.T("Yaş") == "Yaş" and i18n.decimal("1.25") == "1,25" and i18n.thousands(7678) == "7.678"
    assert i18n.upper("Beşiktaş ışık") == "BEŞİKTAŞ IŞIK"
    i18n.set_language("en")
    assert i18n.T("Yaş") == "Age" and i18n.decimal("1.25") == "1.25" and i18n.thousands(7678) == "7,678"
    assert i18n.upper("Similar") == "SIMILAR"
    assert i18n.T("rolünde ilk %{pct}", pct=5) == "top 5% in role"
    assert i18n.T_any("Pivot / Bitirici") == "Target man / Poacher"
    assert i18n.T_any(None) is None and i18n.T("böyle bir metin yok") == "böyle bir metin yok"
    assert i18n.set_language("xx") == "tr"


def test_english_documents_cover_the_turkish_ones():
    def sections(path):
        with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
            return [ln for ln in fh.read().splitlines() if ln.startswith("## ")]

    for tr, en in (("README.md", "README.en.md"), ("data/backtest_report.md", "data/backtest_report.en.md"),
                   ("data/league_strength.md", "data/league_strength.en.md")):
        assert len(sections(tr)) == len(sections(en)), (tr, en)


def test_quality_warnings_in_both_languages():
    from data_processor import FootballDataProcessor
    from scripts import data_quality as dq
    df = FootballDataProcessor().clean_and_engineer(min_minutes=270)
    rep = dq.build_report(df, {"leagues": [{"League": "Olmayan Lig", "Rows": 10, "Value_%": 90.0}]})
    assert "Olmayan Lig: lig veriden kayboldu." in rep["warnings"]
    assert len(rep["warnings"]) == len(rep["warnings_en"]) and not any("lig veriden" in w for w in rep["warnings_en"])
