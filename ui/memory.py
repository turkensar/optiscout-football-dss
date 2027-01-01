"""Bellek: Streamlit Community Cloud'da uygulama ~1 GB'ı aşınca kapatılır ("gone over its resource limits").

Önbellekteki veri 100-200 MB iken süreç 1 GB'a çıkıyordu. Streamlit her çalıştırmayı ayrı iş parçacığında yapar;
glibc her parçacığa ayrı bellek bölgesi açar ve boşalanı sisteme geri vermez. Burada bölge sayısı sınırlanır,
büyük tablolar boşalınca hemen iade edilecek biçimde ayrılır ve her çalıştırmanın sonunda kalan boşluk iade edilir.
Linux/glibc dışında (ör. Windows) bu işlevler hiçbir şey yapmaz."""
import ctypes
import sys

import pandas as pd
import streamlit as st

_M_MMAP_THRESHOLD, _M_ARENA_MAX = -3, -8  # malloc.h
_COPY_ON_WRITE = int(pd.__version__.split(".")[0]) >= 3


@st.cache_resource(show_spinner=False)
def _libc():
    """Ayarlanmış glibc ya da None. Süreç başına bir kez çalışır."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(_M_ARENA_MAX, 2)
        libc.mallopt(_M_MMAP_THRESHOLD, 256 * 1024)
        libc.malloc_trim  # musl'de yoktur
    except (OSError, AttributeError):
        return None
    try:  # metin sütunları pyarrow'da: onun havuzu da aynı ayırıcıyı kullansın
        import pyarrow as pa
        pa.set_memory_pool(pa.system_memory_pool())
    except Exception:  # noqa: BLE001 - eski/eksik pyarrow uygulamayı durdurmasın
        pass
    return libc


def setup() -> None:
    _libc()


def release() -> None:
    """Boşalmış belleği işletim sistemine geri verir (birkaç milisaniye)."""
    libc = _libc()
    if libc is not None:
        libc.malloc_trim(0)


def share(frame: pd.DataFrame) -> pd.DataFrame:
    """Önbellekteki tablonun değiştirilebilir görünümü. pandas 3'te yazınca kopyalama (copy-on-write) olduğu
    için veri paylaşılır ve önbellekteki asıl tablo bozulmaz; eski pandas'ta tam kopya gerekir."""
    return frame.copy(deep=not _COPY_ON_WRITE)
