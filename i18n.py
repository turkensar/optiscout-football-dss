"""
Dil desteği (Türkçe / İngilizce).

Kodda metinler Türkçe yazılır ve `T(...)` ile gösterilir; İngilizceleri `locales/en.json` dosyasında
"Türkçe metin -> İngilizce metin" olarak durur. Çevirisi olmayan metin Türkçe gösterilir (hata vermez);
`tests/test_i18n.py` eksik çevirileri yakalar.

    T("Oyuncu bulunamadı")
    T("{n} oyuncu · ilk {top}", n=len(df), top=30)   # f-string yerine: metin sabit, değerler ayrı

Kurallar:
  * f-string'i T içine koymayın: T(f"{n} oyuncu") sözlükte bulunamaz.
  * Önbelleğe alınan (st.cache_*) fonksiyonlar metin üretiyorsa dil de anahtara girmelidir.
  * Veri sütunlarındaki etiketler (ör. Contract_Label) Türkçe kalır, ekrana yazılırken çevrilir.

Dil, Streamlit'ten bağımsız bir bağlam değişkeninde tutulur: her kullanıcı oturumu kendi iş parçacığında
çalıştığı için bir kullanıcının dili diğerini etkilemez.
"""
import json
import os
from collections.abc import Mapping
from contextvars import ContextVar
from functools import lru_cache

DEFAULT = "tr"
LANGUAGES = {"tr": "Türkçe", "en": "English"}
LOCALES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locales")
_lang: ContextVar = ContextVar("optiscout_lang", default=None)
_fallback = None


def set_language(code: str) -> str:
    """Geçerli dili ayarlar; tanınmayan kod varsayılana döner."""
    code = code if code in LANGUAGES else DEFAULT
    _lang.set(code)
    return code


def set_fallback(func) -> None:
    """Dil henüz ayarlanmamışken sorulacak fonksiyon. Streamlit, seçim kutularının format_func'ını sayfa kodu
    başlamadan (yeni iş parçacığında) da çağırabilir; o anda dil oturumdan okunmalıdır."""
    global _fallback
    _fallback = func


def get_language() -> str:
    code = _lang.get()
    if code is None and _fallback is not None:
        code = _fallback()
    return code if code in LANGUAGES else DEFAULT


def catalog_path(code: str) -> str:
    return os.path.join(LOCALES_DIR, f"{code}.json")


@lru_cache(maxsize=4)
def _load(path: str, mtime: int) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def catalog(code: str) -> dict:
    """Türkçe metin -> çeviri. Dosya değişince yeniden okunur."""
    path = catalog_path(code)
    try:
        return _load(path, os.stat(path).st_mtime_ns)
    except (OSError, ValueError):
        return {}


def translate(code: str, text: str, /, **values) -> str:
    """Metni verilen dilde döndürür (bkz. T)."""
    if code != DEFAULT:
        text = catalog(code).get(text, text)
    return text.format(**values) if values else text


def T(text: str, /, **values) -> str:
    """Metni geçerli dilde döndürür; `values` verilirse {ad} ya da {ad:biçim} yerlerine yazılır."""
    return translate(get_language(), text, **values)


def T_any(value):
    """Veri hücresi: metinse çevirir ("A / B" biçimindeki ikili etiketleri parça parça), değilse dokunmaz."""
    if not isinstance(value, str) or get_language() == DEFAULT:
        return value
    out = T(value)
    if out == value and " / " in value:
        return " / ".join(T(part) for part in value.split(" / "))
    return out


class TMap(Mapping):
    """Değerleri okunurken çevrilen sözlük (etiket sözlükleri için): TMap({"GK": "Kaleci"})["GK"]."""

    def __init__(self, source: dict):
        self._source = source

    def __getitem__(self, key):
        return T(self._source[key])

    def __iter__(self):
        return iter(self._source)

    def __len__(self):
        return len(self._source)


def decimal(text: str) -> str:
    """Biçimlenmiş sayının ondalık ayırıcısı: Türkçede 1,25, İngilizcede 1.25."""
    return text.replace(".", ",") if get_language() == "tr" else text


def thousands(n) -> str:
    """Binlik ayırıcı: Türkçede 7.678, İngilizcede 7,678."""
    text = f"{n:,.0f}"
    return text.replace(",", ".") if get_language() == "tr" else text


def upper(text: str) -> str:
    """Büyük harf. Türkçede i -> İ ('Beşiktaş' -> 'BEŞİKTAŞ'); İngilizcede i -> I."""
    text = str(text)
    if get_language() == "tr":
        text = text.replace("i", "İ").replace("ı", "I")
    return text.upper()
