"""Metodoloji sayfası: skorlar, modeller ve veri kaynakları (README'nin yöntem bölümleri)."""
from ui import page_setup

globals().update(page_setup())

st.title("ℹ️ Metodoloji")
st.caption("Bu sayfa projenin README dosyasından otomatik oluşturulur; kurulum ve geliştirici bölümleri gösterilmez.")

_readme = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")
_skip = ("Kurulum", "Veri Güncelleme", "Ekran Görüntüleri", "Uygulama Yapısı", "Proje Yapısı", "Testler", "Lisans")
try:
    with open(_readme, encoding="utf-8") as _fh:
        _text = _fh.read()
except OSError:
    _text = ""
_sections, _current = [], None
for _line in _text.splitlines():
    if _line.startswith("## "):
        _current = [_line]
        _sections.append(_current)
    elif _current is not None:
        _current.append(_line)
_shown = [s for s in _sections if not any(k in s[0] for k in _skip)]
if not _shown:
    st.info("README bulunamadı.")
# Betiklerin ürettiği raporlar: modelin sınandığı sonuçlar (olumsuz olanlar dahil) ve ölçülen katsayılar
for _file, _label in (("backtest_report.md", "🧪 Geriye Dönük Test: Model Gerçekten İşe Yarıyor mu?"),
                      ("league_strength.md", "🌍 Lig Katsayıları Nasıl Ölçüldü?")):
    try:
        with open(os.path.join(os.path.dirname(_readme), "data", _file), encoding="utf-8") as _fh:
            _report = _fh.read().split("\n", 1)[1]
    except (OSError, IndexError):
        continue
    with st.expander(_label, expanded=False):
        st.markdown(_report.replace("\n## ", "\n#### "))
for _sec in _shown:
    _title = _sec[0][3:].strip()
    with st.expander(_title, expanded=False):
        st.markdown("\n".join(_sec[1:]).replace("\n---", ""))
