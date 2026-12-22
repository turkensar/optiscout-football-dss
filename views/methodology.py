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
# Geriye dönük test raporu (scripts/backtest.py): modelin sınandığı sonuçlar, olumsuz olanlar dahil
try:
    with open(os.path.join(os.path.dirname(_readme), "data", "backtest_report.md"), encoding="utf-8") as _fh:
        _backtest = _fh.read().split("\n", 1)[1]
except (OSError, IndexError):
    _backtest = ""
if _backtest:
    with st.expander("🧪 Geriye Dönük Test: Model Gerçekten İşe Yarıyor mu?", expanded=False):
        st.markdown(_backtest.replace("\n## ", "\n#### "))
for _sec in _shown:
    _title = _sec[0][3:].strip()
    with st.expander(_title, expanded=False):
        st.markdown("\n".join(_sec[1:]).replace("\n---", ""))
