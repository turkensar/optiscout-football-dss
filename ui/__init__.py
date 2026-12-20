"""Arayüz paketi. Her sayfa dosyası (views/*.py) en başta şunu çağırır:

    from ui import page_setup
    globals().update(page_setup())

Böylece sayfa; ortak yardımcıları (ui.common) ve kenar çubuğunda seçilen ayarları/veriyi
(app.py'nin her çalıştırmada `st.session_state["_ctx"]`e yazdığı) aynı adlarla kullanır.
"""
import streamlit as st


def page_setup() -> dict:
    from ui import common
    names = {k: v for k, v in vars(common).items() if not k.startswith("__")}
    names.update(st.session_state.get("_ctx", {}))
    return names
