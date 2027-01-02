"""Uygulamanin kendisi icin acilis (smoke) testi.

Hesaplama modulleri ayri testlerde; bu test app.py'nin ve her sayfanin (views/) hatasiz
calistigini ve temel etkilesimlerin (oyuncu kilitleme, kulup secimi, butce egrisi, oyuncu
karsilastirma) hata vermedigini kontrol eder. Streamlit Cloud'daki import hatasi gibi sorunlari yakalar.
"""

import os
import sys

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data_processor import FootballDataProcessor  # noqa: E402


def _no_errors(at):
    assert not at.exception, [e.message for e in at.exception]


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=600).run()
    _no_errors(at)
    return at


PAGES = ["views/home.py", "views/discover.py", "views/profile.py", "views/similar.py", "views/young.py", "views/compare.py", "views/opportunities.py",
         "views/best_xi.py", "views/transfers.py", "views/watchlist_page.py", "views/methodology.py"]


def test_app_starts_and_every_page_runs(app):
    assert len(app.sidebar.slider) >= 3
    # varsayılan sayfa: Ana Sayfa (özet kartlar)
    for page in PAGES:
        app.switch_page(page).run()
        _no_errors(app)


def test_interactions_run_without_errors(app):
    # Kilitle: veri setindeki en yuksek skorlu oyuncu
    df = FootballDataProcessor().clean_and_engineer(min_minutes=270)
    top = df.sort_values("OptiScout_Score", ascending=False)["Player_ID"].iloc[0]
    app.switch_page("views/best_xi.py").run()
    app.multiselect(key="xi_locked").set_value([top]).run()
    _no_errors(app)

    # Butce-performans egrisini hesapla
    btn = next(b for b in app.button if "Eğriyi hesapla" in b.label)
    btn.click().run()
    _no_errors(app)

    # Transfer sayfasinda baska bir kulup sec
    app.switch_page("views/transfers.py").run()
    club = next(sb for sb in app.selectbox if sb.label and "Kulüp" in sb.label)
    club.set_value(club.options[1]).run()
    _no_errors(app)
    # Önerilen bir transferi reddet ve alternatif planları hesapla
    rej = next((m for m in app.multiselect if m.key == "plan_rejected"), None)
    if rej is not None:
        rej.set_value(rej.options[:1]).run()
        _no_errors(app)
    alt = next((t for t in app.toggle if t.key == "plan_alts"), None)
    if alt is not None:
        alt.set_value(True).run()
        _no_errors(app)
    fr = next((t for t in app.toggle if t.key == "plan_frontier"), None)
    if fr is not None:
        fr.set_value(True).run()
        _no_errors(app)

    # Kafa kafaya: oyuncu moduna gec (kart ve form grafigi uretilir)
    app.switch_page("views/compare.py").run()
    app.radio(key="h2h_mode").set_value("player").run()
    _no_errors(app)
    assert app.get("download_button"), "paylasilabilir kart indirme dugmesi yok"

    # Oyuncu profili: PDF/PNG scout raporu indirilebilir
    app.switch_page("views/profile.py").run()
    _no_errors(app)
    labels = [b.label for b in app.get("download_button")]
    assert any("PDF" in str(l) for l in labels), labels

    # İzleme listesi: profilden ekle, liste sayfasında görünsün
    next(b for b in app.button if b.key == "wl_toggle").click().run()
    _no_errors(app)
    assert len(app.session_state["watchlist"]) == 1
    app.switch_page("views/watchlist_page.py").run()
    _no_errors(app)


def test_every_page_runs_in_english():
    """?lang=en: bütün sayfalar İngilizce açılır; dil değişince kenar çubuğundaki seçim kaybolmaz."""
    import i18n
    i18n.set_language("en")  # test aracı format_func'ı kendi iş parçacığında da çağırır
    try:
        at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=600)
        at.query_params["lang"] = "en"
        at.run()
        _no_errors(at)
        assert at.sidebar.slider(key="side_min_mins").label == "Minimum Playing Time (Minutes)"
        for page in PAGES:
            at.switch_page(page).run()
            _no_errors(at)
        at.switch_page("views/opportunities.py").run()
        at.radio(key="opp_list").set_value("growth").run()
        _no_errors(at)
        at.sidebar.slider(key="side_min_mins").set_value(450).run()
        at.sidebar.radio(key="lang").set_value("tr").run()
        _no_errors(at)
        assert at.sidebar.slider(key="side_min_mins").label == "Minimum Süre Filtresi (Dakika)"
        assert at.sidebar.slider(key="side_min_mins").value == 450
    finally:
        i18n.set_language("tr")
