"""Metodoloji sayfası: skorlar, modeller ve veri kaynakları (README'nin yöntem bölümleri)."""
from ui import page_setup

globals().update(page_setup())

st.title(T("ℹ️ Metodoloji"))
st.caption(T("Bu sayfa projenin README dosyasından otomatik oluşturulur; kurulum ve geliştirici bölümleri "
             "gösterilmez."))

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_suffix = "" if get_language() == "tr" else f".{get_language()}"
_skip = ("Kurulum", "Veri Güncelleme", "Ekran Görüntüleri", "Uygulama Yapısı", "Proje Yapısı", "Testler", "Lisans",
         "Installation", "Updating the Data", "Screenshots", "Application Structure")


def _read(*parts) -> str:
    """Dosyanın geçerli dildeki hali (README.en.md); yoksa Türkçesi; o da yoksa boş metin."""
    path = os.path.join(_root, *parts)
    base, ext = os.path.splitext(path)
    for candidate in dict.fromkeys((base + _suffix + ext, path)):
        try:
            with open(candidate, encoding="utf-8") as fh:
                return fh.read()
        except OSError:
            continue
    return ""


_sections, _current = [], None
for _line in _read("README.md").splitlines():
    if _line.startswith("## "):
        _current = [_line]
        _sections.append(_current)
    elif _current is not None:
        _current.append(_line)
_shown = [s for s in _sections if not any(k in s[0] for k in _skip)]
if not _shown:
    st.info(T("README bulunamadı."))
# Betiklerin ürettiği raporlar: modelin sınandığı sonuçlar (olumsuz olanlar dahil) ve ölçülen katsayılar
for _file, _label in (("backtest_report.md", T("🧪 Geriye Dönük Test: Model Gerçekten İşe Yarıyor mu?")),
                      ("league_strength.md", T("🌍 Lig Katsayıları Nasıl Ölçüldü?"))):
    _report = _read("data", _file).partition("\n")[2]
    if not _report:
        continue
    with st.expander(_label, expanded=False):
        st.markdown(_report.replace("\n## ", "\n#### "))
for _sec in _shown:
    _title = _sec[0][3:].strip()
    with st.expander(_title, expanded=False):
        st.markdown("\n".join(_sec[1:]).replace("\n---", ""))
