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
from ui import memory  # noqa: E402

memory.setup()
from ui.common import (TM_LEAGUE_NAMES, _refresh_caches_if_data_changed, extra_leagues,  # noqa: E402
                       load_processed_data, team_style)

_names_before = set(globals())

# ---------------------------------------------------------------- Kenar çubuğu
st.sidebar.title("⚽ OptiScout")
_extra = extra_leagues()
st.sidebar.caption("2026-2027 · Big-5" + (f" + {len(_extra)} lig" if _extra else "") + " · Karar Destek Sistemi")

# Ekranda görünüş sırası: temel ayarlar, Gelişmiş, Veri. Gelişmiş ayarlar (lig katsayıları) veriyi
# yüklemeden önce okunmalı; kutular önce oluşturulup sonra doldurulur.
_basic = st.sidebar.container()
_advanced = st.sidebar.expander("⚙️ Gelişmiş ayarlar")
_data_box = st.sidebar.expander("📦 Veri kaynakları ve güncellik")

with _basic:
    min_mins = st.slider("Minimum Süre Filtresi (Dakika)", min_value=90, max_value=720, value=270, step=45)

league_items = []
with _advanced:
    st.markdown("**🏟️ Lig güç katsayıları**")
    st.caption(
        "Bir ligdeki üretim (gol, şut, top kapma, artı/eksi) Big-5 ile kıyaslanmadan önce bu katsayıyla "
        "çarpılır. 1.00: Big-5 ortalaması seviyesinde. Premier League = 1.00; Big-5 içindeki farklar bilinçli "
        "olarak küçüktür (%2-3). Ek liglerin katsayıları lig değiştiren oyunculardan ve Avrupa kupası "
        "sonuçlarından ölçüldü; ayrıntı Metodoloji sayfasında."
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
    st.markdown("**💶 Transfer ve karar skoru**")
    if has_values:
        use_contracts = st.checkbox(
            "📝 Gerçekçi transfer bedeli",
            value=True,
            help="Açıkken maliyet olarak piyasa değeri yerine tahmini bedel kullanılır. "
                 "Sözleşme: 2027 yazında bitiyorsa değerin %15'i, son yılındaysa %60'ı. "
                 "Takımdaki rol: kilit oyuncu (dakikaların ≥ %65'i) ×1.4, kenarda kalan (< %40) ×0.75. "
                 "Veri tarihinden sonra kulüp değiştirdiyse indirim yok, en az ×1.2. 32 yaş ve üstüne prim yok.",
        )
    else:
        use_contracts = False
    coach_pct = st.slider(
        "🧑‍🏫 Hoca tercihi ağırlığı (%)", 0, 50, 20, 5,
        help="Oyuncunun kulübünde oynanabilecek dakikaların yüzde kaçını aldığı (dakika payı). "
             "İstatistiklerin göremediğini (antrenman, taktik uyum) teknik direktörün tercihi üzerinden "
             "yansıtır: kenarda kalan bir yıldız yerine düzenli oynayan oyuncu öne çıkar. "
             "Karar skoru = (1 − ağırlık) × kalite + ağırlık × dakika payı. 0: dakika payı dikkate alınmaz.",
    )

with _basic:
    all_leagues = sorted(df["League"].unique().tolist())
    # Boş bırakılırsa bütün ligler (22 lig etiketi kenar çubuğunu doldurmasın)
    selected_leagues = st.multiselect("Lig Filtresi", options=all_leagues, default=[],
                                      placeholder="Tüm ligler") or all_leagues
    if has_values:
        form_pct = st.slider(
            "⚖️ Güncel form ağırlığı (%)", 0, 100, 70, 5,
            help="Kadro ve transfer kararlarında kullanılan skor: bu sezonun formu (OptiScout) ile "
                 "oyuncunun kalıcı kalitesinin (piyasa değerinin rolü içindeki sırası) karışımı. "
                 "%100: yalnızca bu sezonun verisi. Daha düşük değerler, sezonun ilk haftalarındaki "
                 "gürültüye karşı oyuncunun yıllara yayılan itibarını da hesaba katar.",
        )
    else:
        form_pct = 100
    if team_style().available:
        team_style_pct = st.slider(
            "🎨 Takım stili uyumu (%)", 0, 40, 20, 5,
            help="Transfer planında ve ikame aramasında, kulübe benzer oynayan takımlardan gelen oyuncuları "
                 "öne çıkarır (topa sahip olma, xG payı, rakip ceza sahasında topla buluşma, pas, pres...). "
                 "Uyum 0-1 arasıdır; aday skoru 1 + ağırlık × (uyum − 0,5) ile çarpılır. %20'de en benzer "
                 "takımdan gelen oyuncu ×1,10, zıt stilde oynayan ×0,90 sayılır. 0: kapalı. "
                 "Kaynak: FotMob takım istatistikleri.",
        )
    else:
        team_style_pct = 0

form_weight = form_pct / 100.0
score_mix = (form_weight, coach_pct / 100.0)
team_style_weight = team_style_pct / 100.0
cost_col = "Est_Fee_EUR" if use_contracts else "Market_Value_EUR"
cost_label = "Tahmini Transfer Bedeli" if use_contracts else "Piyasa Değeri"
cost_m_col = "Est_Fee_M" if use_contracts else "Market_Value_M"
filtered_df = memory.share(df) if len(selected_leagues) == len(all_leagues) else df[df["League"].isin(selected_leagues)].copy()

with _basic:
    st.metric("Analiz Edilen Oyuncu Havuzu", f"{len(filtered_df)} Oyuncu")

# Veri bilgisi: kaynak, güncellik, eşleşme ve kalite
with _data_box:
    st.caption(f"Veri kaynağı: `{source_file}`")
    _versions = load_data_versions()
    if _versions:
        _league_names = {"super_lig": "Süper Lig", "primeira_liga": "Portekiz", "eredivisie": "Hollanda",
                         "belgian_pro_league": "Belçika"}
        _lg_dates = _versions.get("leagues", {})
        if not _lg_dates and _versions.get("leagues_updated"):  # eski bicim
            _lg_dates = {k: _versions["leagues_updated"] for k in _league_names}
        _reg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "extra_leagues.json")
        if os.path.exists(_reg_path):  # update_leagues.py'nin sonradan tanıdığı ligler
            with open(_reg_path, encoding="utf-8") as _fh:
                for _k, (_id, _slug, _comp) in json.load(_fh).items():
                    _league_names.setdefault(_k, _comp.split(" ", 1)[-1])
        st.caption(
            "Son güncelleme: Big-5 " + _versions.get("big5_updated", "—")
            + "".join(f" · {name} {_lg_dates[k]}" for k, name in _league_names.items() if k in _lg_dates)
            + " · Transfermarkt " + _versions.get("transfermarkt_snapshot", "—")
            + "".join(f" · TM {TM_LEAGUE_NAMES.get(k, k)} {d}" for k, d in _versions.get("transfermarkt_live", {}).items())
            + (f" · Sofascore {_versions['sofascore_updated']}" if _versions.get("sofascore_updated") else "")
        )
        _tm_date = _versions.get("transfermarkt_snapshot")
        _tm_live = [TM_LEAGUE_NAMES.get(k, k) for k in _versions.get("transfermarkt_live", {})]
        if _tm_date and (pd.Timestamp.today().normalize() - pd.Timestamp(_tm_date)).days > 60:
            st.warning(
                f"Transfermarkt Kaggle kopyası {_tm_date} tarihli ve o tarihten beri güncellenmiyor; yaz "
                "transferleri ve uzatmalar yok."
                + (f" Güncel değerler Transfermarkt'tan doğrudan alındı: {', '.join(_tm_live)}." if _tm_live else "")
            )
    if has_values:
        _moved = df[df["Moved_Since_Snapshot"] & (df["Contract_Status"] == "moved")
                    & df["Market_Value_EUR"].notna()]["Player_ID"].nunique()
        if _moved:
            st.caption(f"Transfermarkt verisinden sonra kulüp değiştiren {_moved} oyuncunun sözleşme "
                       "indirimi kapatıldı.")
        st.caption(f"Transfermarkt piyasa değeri eşleşmesi: %{df['Market_Value_EUR'].notna().mean() * 100:.0f}")

_qr_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "quality_report.json")
if os.path.exists(_qr_path):
    try:
        with open(_qr_path, encoding="utf-8") as _fh:
            _qr = json.load(_fh)
        _qw = _qr.get("warnings", [])
        with st.sidebar.expander(f"🩺 Veri kalitesi ({_qr.get('date', '?')})" + (f" · ⚠️ {len(_qw)}" if _qw else " · ✅")):
            _qs = _qr.get("summary", {})
            st.caption(f"{_qs.get('rows', 0):,} kayıt · piyasa değeri eşleşmesi %{_qs.get('value_%', '?')} · "
                       f"sezon içi transfer {_qs.get('multi_club_players', 0)} oyuncu · güncel kadroya göre "
                       f"ayrılan {_qs.get('left_club_rows', 0)} satır")
            for _w in _qw:
                st.markdown(f"- {_w}")
            if not _qw:
                st.caption("Son güncellemede sorun bulunmadı. Ayrıntılar: `data/quality_report.md`")
    except (OSError, ValueError):
        pass

# ---------------------------------------------------------------- Sayfalar
# Kenar çubuğunda belirlenen her şey (veri, ayarlar) sayfalara aynı adlarla aktarılır
st.session_state["_ctx"] = {k: v for k, v in globals().items()
                            if k not in _names_before and not k.startswith("_")}

_pages = {
    "Genel": [
        st.Page("views/home.py", title="Ana Sayfa", icon="🏠", default=True),
    ],
    "Oyuncu": [
        st.Page("views/discover.py", title="Oyuncu Keşfi", icon="🔎", url_path="kesif"),
        st.Page("views/profile.py", title="Oyuncu Profili", icon="👤", url_path="profil"),
        st.Page("views/similar.py", title="Benzer Oyuncular", icon="🔁", url_path="benzer"),
        st.Page("views/young.py", title="Genç Yetenekler", icon="🌱", url_path="gencler"),
        st.Page("views/compare.py", title="Karşılaştır", icon="⚔️", url_path="karsilastir"),
        st.Page("views/opportunities.py", title="Piyasa Fırsatları", icon="💎", url_path="firsatlar"),
    ],
    "Kadro": [
        st.Page("views/best_xi.py", title="En İyi 11", icon="⭐", url_path="en-iyi-11"),
        st.Page("views/transfers.py", title="Transfer Planlayıcı", icon="📋", url_path="transfer"),
    ],
    "Kişisel": [
        st.Page("views/watchlist_page.py", title="İzleme Listem", icon="⭐", url_path="izleme-listesi"),
    ],
    "Bilgi": [
        st.Page("views/methodology.py", title="Metodoloji", icon="ℹ️", url_path="metodoloji"),
    ],
}

try:
    st.navigation(_pages).run()
finally:
    memory.release()
