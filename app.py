"""OptiScout: oyuncu izleme (scouting) ve kadro optimizasyonu karar destek sistemi.

Bu dosya yalnızca ortak kısmı kurar: sayfa ayarları, kenar çubuğu (temel ayarlar + Gelişmiş +
veri bilgisi), veri yükleme ve sayfa menüsü. Her sayfa `views/` altında ayrı bir dosyadır ve
yalnızca açıldığında çalışır; ortak yardımcılar `ui/common.py`dedir. Sayfalar kenar çubuğunda
seçilen ayarları `st.session_state["_ctx"]` üzerinden alır (bkz. `ui.page_setup`).
"""
import json
import os

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="OptiScout | Football Scouting DSS",
    page_icon="⚽",
    layout="wide",
)

from data_processor import (BIG5_LEAGUE_STRENGTH, DEFAULT_LEAGUE_STRENGTH,  # noqa: E402
                            UNKNOWN_LEAGUE_STRENGTH, load_data_versions)
from i18n import LANGUAGES, T, set_fallback, set_language  # noqa: E402
from ui import memory  # noqa: E402

memory.setup()
set_fallback(lambda: st.session_state.get("lang"))
from ui.common import (TM_LEAGUE_NAMES, _refresh_caches_if_data_changed, extra_leagues,  # noqa: E402
                       load_processed_data, team_style)

_names_before = set(globals())

# ---------------------------------------------------------------- Kenar çubuğu
st.sidebar.title("⚽ OptiScout")
# Dil bütün metinlerden önce seçilir. İlk açılışta bağlantıdaki ?lang=en okunur (CV'ye konacak İngilizce bağlantı)
if "lang" not in st.session_state:
    st.session_state["lang"] = st.query_params.get("lang") if st.query_params.get("lang") in LANGUAGES else "tr"
set_language(st.sidebar.radio("Dil / Language", list(LANGUAGES), format_func=LANGUAGES.get, horizontal=True,
                              key="lang", label_visibility="collapsed"))
if st.session_state["lang"] != st.query_params.get("lang", "tr"):  # adres çubuğu hep paylaşılabilir kalsın
    if st.session_state["lang"] == "tr":
        del st.query_params["lang"]
    else:
        st.query_params["lang"] = st.session_state["lang"]
_extra = extra_leagues()
st.sidebar.caption(T("2026-2027 · Big-5") + (T(" + {n} lig", n=len(_extra)) if _extra else "") + T(" · Karar Destek Sistemi"))

# Ekranda görünüş sırası: temel ayarlar, Gelişmiş, Veri. Gelişmiş ayarlar (lig katsayıları) veriyi
# yüklemeden önce okunmalı; kutular önce oluşturulup sonra doldurulur.
_basic = st.sidebar.container()
_advanced = st.sidebar.expander(T("⚙️ Gelişmiş ayarlar"))
_data_box = st.sidebar.expander(T("📦 Veri kaynakları ve güncellik"))

with _basic:
    min_mins = st.slider(T("Minimum Süre Filtresi (Dakika)"), key="side_min_mins", min_value=90, max_value=720, value=270, step=45)

league_items = []
with _advanced:
    st.markdown(T("**🏟️ Lig güç katsayıları**"))
    st.caption(
        T("Bir ligdeki üretim (gol, şut, top kapma, artı/eksi) Big-5 ile kıyaslanmadan önce bu katsayıyla çarpılır. "
          "1.00: Big-5 ortalaması seviyesinde. Premier League = 1.00; Big-5 içindeki farklar bilinçli olarak "
          "küçüktür (%2-3). Ek liglerin katsayıları lig değiştiren oyunculardan ve Avrupa kupası sonuçlarından "
          "ölçüldü; ayrıntı Metodoloji sayfasında.")
    )
    for _lg in _extra:
        _f = st.slider(
            f"{_lg}", 0.50, 1.00, float(DEFAULT_LEAGUE_STRENGTH.get(_lg, UNKNOWN_LEAGUE_STRENGTH)), 0.01,
            key=f"league_factor_{_lg}",
        )
        league_items.append((_lg, round(_f, 2)))
    for _lg, _default in BIG5_LEAGUE_STRENGTH.items():
        _f = st.slider(f"{_lg}", 0.85, 1.00, float(_default), 0.01, key=f"league_factor_{_lg}")
        league_items.append((_lg, round(_f, 2)))

data_key = (min_mins, tuple(league_items))
_refresh_caches_if_data_changed()
df, source_file, has_values = load_processed_data(data_key)

with _advanced:
    st.markdown(T("**💶 Transfer ve karar skoru**"))
    if has_values:
        use_contracts = st.checkbox(
            T("📝 Gerçekçi transfer bedeli"), key="side_use_contracts",
            value=True,
            help=T("Açıkken maliyet olarak piyasa değeri yerine tahmini bedel kullanılır. Sözleşme: 2027 yazında "
                   "bitiyorsa değerin %15'i, son yılındaysa %60'ı. Takımdaki rol: kilit oyuncu (dakikaların ≥ %65'i) "
                   "×1.4, kenarda kalan (< %40) ×0.75. Veri tarihinden sonra kulüp değiştirdiyse indirim yok, en az "
                   "×1.2. 32 yaş ve üstüne prim yok."),
        )
    else:
        use_contracts = False
    coach_pct = st.slider(
        T("🧑‍🏫 Hoca tercihi ağırlığı (%)"), 0, 50, 20, 5, key="side_coach_pct",
        help=T("Oyuncunun kulübünde oynanabilecek dakikaların yüzde kaçını aldığı (dakika payı). İstatistiklerin "
               "göremediğini (antrenman, taktik uyum) teknik direktörün tercihi üzerinden yansıtır: kenarda kalan "
               "bir yıldız yerine düzenli oynayan oyuncu öne çıkar. Karar skoru = (1 − ağırlık) × kalite + ağırlık × "
               "dakika payı. 0: dakika payı dikkate alınmaz."),
    )

with _basic:
    all_leagues = sorted(df["League"].unique().tolist())
    # Boş bırakılırsa bütün ligler (22 lig etiketi kenar çubuğunu doldurmasın)
    selected_leagues = st.multiselect(T("Lig Filtresi"), key="side_selected_leagues", options=all_leagues, default=[],
                                      placeholder=T("Tüm ligler")) or all_leagues
    if has_values:
        form_pct = st.slider(
            T("⚖️ Güncel form ağırlığı (%)"), 0, 100, 70, 5, key="side_form_pct",
            help=T("Kadro ve transfer kararlarında kullanılan skor: bu sezonun formu (OptiScout) ile oyuncunun "
                   "kalıcı kalitesinin (piyasa değerinin rolü içindeki sırası) karışımı. %100: yalnızca bu sezonun "
                   "verisi. Daha düşük değerler, sezonun ilk haftalarındaki gürültüye karşı oyuncunun yıllara "
                   "yayılan itibarını da hesaba katar."),
        )
    else:
        form_pct = 100
    if team_style().available:
        team_style_pct = st.slider(
            T("🎨 Takım stili uyumu (%)"), 0, 40, 20, 5, key="side_team_style_pct",
            help=T("Transfer planında ve ikame aramasında, kulübe benzer oynayan takımlardan gelen oyuncuları öne "
                   "çıkarır (topa sahip olma, xG payı, rakip ceza sahasında topla buluşma, pas, pres...). Uyum 0-1 "
                   "arasıdır; aday skoru 1 + ağırlık × (uyum − 0,5) ile çarpılır. %20'de en benzer takımdan gelen "
                   "oyuncu ×1,10, zıt stilde oynayan ×0,90 sayılır. 0: kapalı. Kaynak: FotMob takım istatistikleri."),
        )
    else:
        team_style_pct = 0

form_weight = form_pct / 100.0
score_mix = (form_weight, coach_pct / 100.0)
team_style_weight = team_style_pct / 100.0
cost_col = "Est_Fee_EUR" if use_contracts else "Market_Value_EUR"
cost_label = T("Tahmini Transfer Bedeli") if use_contracts else T("Piyasa Değeri")
cost_m_col = "Est_Fee_M" if use_contracts else "Market_Value_M"
filtered_df = memory.share(df) if len(selected_leagues) == len(all_leagues) else df[df["League"].isin(selected_leagues)].copy()

with _basic:
    st.metric(T("Analiz Edilen Oyuncu Havuzu"), T("{n} Oyuncu", n=len(filtered_df)))

# Veri bilgisi: kaynak, güncellik, eşleşme ve kalite
with _data_box:
    st.caption(T("Veri kaynağı: `{source_file}`", source_file=source_file))
    _versions = load_data_versions()
    if _versions:
        _league_names = {"super_lig": "Süper Lig", "primeira_liga": T("Portekiz"), "eredivisie": T("Hollanda"),
                         "belgian_pro_league": T("Belçika")}
        _lg_dates = _versions.get("leagues", {})
        if not _lg_dates and _versions.get("leagues_updated"):  # eski bicim
            _lg_dates = {k: _versions["leagues_updated"] for k in _league_names}
        _reg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "extra_leagues.json")
        if os.path.exists(_reg_path):  # update_leagues.py'nin sonradan tanıdığı ligler
            with open(_reg_path, encoding="utf-8") as _fh:
                for _k, (_id, _slug, _comp) in json.load(_fh).items():
                    _league_names.setdefault(_k, _comp.split(" ", 1)[-1])
        st.caption(
            T("Son güncelleme: Big-5 ") + _versions.get("big5_updated", "—")
            + "".join(f" · {name} {_lg_dates[k]}" for k, name in _league_names.items() if k in _lg_dates)
            + " · Transfermarkt " + _versions.get("transfermarkt_snapshot", "—")
            + "".join(f" · TM {T(TM_LEAGUE_NAMES.get(k, k))} {d}" for k, d in _versions.get("transfermarkt_live", {}).items())
            + (f" · Sofascore {_versions['sofascore_updated']}" if _versions.get("sofascore_updated") else "")
        )
        _tm_date = _versions.get("transfermarkt_snapshot")
        _tm_live = [T(TM_LEAGUE_NAMES.get(k, k)) for k in _versions.get("transfermarkt_live", {})]
        if _tm_date and (pd.Timestamp.today().normalize() - pd.Timestamp(_tm_date)).days > 60:
            st.warning(
                T("Transfermarkt Kaggle kopyası {tm_date} tarihli ve o tarihten beri güncellenmiyor; yaz "
                  "transferleri ve uzatmalar yok.",
                  tm_date=_tm_date)
                + (T(" Güncel değerler Transfermarkt'tan doğrudan alındı: {v}.", v=', '.join(_tm_live)) if _tm_live else "")
            )
    if has_values:
        _moved = df[df["Moved_Since_Snapshot"] & (df["Contract_Status"] == "moved")
                    & df["Market_Value_EUR"].notna()]["Player_ID"].nunique()
        if _moved:
            st.caption(T("Transfermarkt verisinden sonra kulüp değiştiren {moved} oyuncunun sözleşme indirimi "
                         "kapatıldı.",
                         moved=_moved))
        st.caption(T("Transfermarkt piyasa değeri eşleşmesi: %{v:.0f}", v=df['Market_Value_EUR'].notna().mean() * 100))

_qr_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "quality_report.json")
if os.path.exists(_qr_path):
    try:
        with open(_qr_path, encoding="utf-8") as _fh:
            _qr = json.load(_fh)
        _qw = (_qr.get("warnings_en") if st.session_state["lang"] == "en" else None) or _qr.get("warnings", [])
        with st.sidebar.expander(T("🩺 Veri kalitesi ({v})", v=_qr.get('date', '?')) + (f" · ⚠️ {len(_qw)}" if _qw else " · ✅")):
            _qs = _qr.get("summary", {})
            st.caption(T("{v:,} kayıt · piyasa değeri eşleşmesi %{v2} · sezon içi transfer {v3} oyuncu · güncel "
                         "kadroya göre ayrılan {v4} satır",
                         v=_qs.get('rows', 0), v2=_qs.get('value_%', '?'), v3=_qs.get('multi_club_players', 0),
                         v4=_qs.get('left_club_rows', 0)))
            for _w in _qw:
                st.markdown(f"- {_w}")
            if not _qw:
                st.caption(T("Son güncellemede sorun bulunmadı. Ayrıntılar: `data/quality_report.md`"))
    except (OSError, ValueError):
        pass

# ---------------------------------------------------------------- Sayfalar
# Kenar çubuğunda belirlenen her şey (veri, ayarlar) sayfalara aynı adlarla aktarılır
st.session_state["_ctx"] = {k: v for k, v in globals().items()
                            if k not in _names_before and not k.startswith("_")}

_pages = {
    T("Genel"): [
        st.Page("views/home.py", title=T("Ana Sayfa"), icon="🏠", default=True),
    ],
    T("Oyuncu"): [
        st.Page("views/discover.py", title=T("Oyuncu Keşfi"), icon="🔎", url_path="kesif"),
        st.Page("views/profile.py", title=T("Oyuncu Profili"), icon="👤", url_path="profil"),
        st.Page("views/similar.py", title=T("Benzer Oyuncular"), icon="🔁", url_path="benzer"),
        st.Page("views/young.py", title=T("Genç Yetenekler"), icon="🌱", url_path="gencler"),
        st.Page("views/compare.py", title=T("Karşılaştır"), icon="⚔️", url_path="karsilastir"),
        st.Page("views/opportunities.py", title=T("Piyasa Fırsatları"), icon="💎", url_path="firsatlar"),
    ],
    T("Kadro"): [
        st.Page("views/best_xi.py", title=T("En İyi 11"), icon="⭐", url_path="en-iyi-11"),
        st.Page("views/transfers.py", title=T("Transfer Planlayıcı"), icon="📋", url_path="transfer"),
    ],
    T("Kişisel"): [
        st.Page("views/watchlist_page.py", title=T("İzleme Listem"), icon="⭐", url_path="izleme-listesi"),
    ],
    T("Bilgi"): [
        st.Page("views/methodology.py", title=T("Metodoloji"), icon="ℹ️", url_path="metodoloji"),
    ],
}

try:
    st.navigation(_pages).run()
finally:
    memory.release()
