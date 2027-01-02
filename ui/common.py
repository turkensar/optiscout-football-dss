"""Sayfaların ortak parçaları: önbellekli hesaplamalar, tablo/grafik/saha çizimi yardımcıları.

app.py'den taşındı (Faz 2: sekmeler -> sayfalar). Sayfalar bunları `ui.page_setup()` ile alır."""
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_processor import (BIG5_LEAGUE_STRENGTH, DEFAULT_LEAGUE_STRENGTH,
                            ROLE_GROUP_LABELS as _ROLE_GROUP_LABELS,
                            UNKNOWN_LEAGUE_STRENGTH,
                            FootballDataProcessor, load_data_versions,
                            add_decision_score, applicable_sub_scores)
from similarity_engine import PlayerSimilarityEngine
import headtohead as h2h
from squad_optimizer import SquadOptimizer
import tactical_role
from team_style import FEATURES as TEAM_STYLE_FEATURES, TeamStyle

try:
    from scripts.import_tm_live import TM_LEAGUES as TM_LEAGUE_NAMES
except ImportError:  # betik yoksa adlar kod olarak gosterilir
    TM_LEAGUE_NAMES = {}
from i18n import T, T_any, TMap, get_language, thousands, upper
from ui.memory import share
from value_growth import GrowthModel, load_report as load_growth_report
from value_model import MarketValueModel

# Sayfalar rol adlarını geçerli dilde görür
ROLE_GROUP_LABELS = TMap(_ROLE_GROUP_LABELS)



# Büyük tablolar cache_resource'ta tek kopya tutulur (cache_data her çalıştırmada ve her oturumda yeni bir
# kopya çıkarır); sayfalara share() ile verilir. max_entries: her süre/katsayı ayarı ayrı tablo demektir.
@st.cache_resource(max_entries=3, show_spinner="Veri hazırlanıyor / Preparing data...")
def _processed(data_key):
    """data_key = (minimum dakika, ((lig, katsayı), ...)). Tek bir anahtar olarak
    taşınır; böylece aşağıdaki önbellekli fonksiyonlar her iki ayar değişince de yenilenir."""
    if isinstance(data_key, (int, np.integer)):
        data_key = (int(data_key), ())
    min_minutes, league_items = data_key
    processor = FootballDataProcessor()
    strength = dict(BIG5_LEAGUE_STRENGTH)
    strength.update(DEFAULT_LEAGUE_STRENGTH)
    strength.update(dict(league_items))
    df = processor.clean_and_engineer(min_minutes=min_minutes, league_strength=strength)
    df = tactical_role.attach(df)
    df["Play_Style_Label"] = df.apply(tactical_role.style_label, axis=1)
    return df, processor.source_file, processor.has_market_values


def load_processed_data(data_key):
    """(oyuncu tablosu, kaynak dosya, piyasa değeri var mı). Bkz. _processed."""
    if isinstance(data_key, (int, np.integer)):
        data_key = (int(data_key), ())
    df, source, has_market_values = _processed(data_key)
    return share(df), source, has_market_values


@st.cache_data
def extra_leagues() -> list:
    return FootballDataProcessor().extra_league_names()


# Streamlit her etkileşimde (kaydırıcı, filtre) bütün sayfayı baştan çalıştırır.
# Aşağıdaki fonksiyonlar sonuçlarını girdilerine göre önbelleğe alır; böylece örneğin
# 1. sekmedeki yaş filtresi değişince MILP ve benzerlik hesabı tekrar yapılmaz.
# Listeler önbellek anahtarı olabilmesi için tuple olarak geçirilir.
LEAGUE_FOLDER_NAMES = TMap({
    "premier_league": "Premier League", "la_liga": "La Liga", "bundesliga": "Bundesliga",
    "serie_a": "Serie A", "ligue_1": "Ligue 1", "super_lig": "Süper Lig",
    "primeira_liga": "Primeira Liga", "eredivisie": "Eredivisie", "belgian_pro_league": "Belçika",
    "championship": "Championship", "brasileirao": "Brasileirão", "liga_profesional_argentina": "Arjantin",
    "mls": "MLS", "austrian_bundesliga": "Avusturya", "swiss_super_league": "İsviçre",
    "danish_superliga": "Danimarka", "scottish_premiership": "İskoçya", "czech_first_league": "Çekya",
    "croatian_football_league": "Hırvatistan", "ekstraklasa": "Polonya",
    "super_league_greece": "Yunanistan", "serbian_superliga": "Sırbistan",
})


@st.cache_resource(show_spinner=False)
def team_style() -> TeamStyle:
    return TeamStyle()


@st.cache_data(max_entries=64, show_spinner=False)
def cached_style_fit(club: str) -> dict:
    """Kulübe takım stili uyumu: kulüp -> 0-1 (veri yoksa boş)."""
    return team_style().fit_map(club)


@st.cache_data(max_entries=64, show_spinner=False)
def cached_similar_players(min_minutes: int, target_key: str, top_n: int, max_age: int, leagues: tuple,
                           team_style_weight: float = 0.0, side: str = "prefer", foot: str | None = None,
                           same_play_style: bool = False):
    df, _, _ = load_processed_data(min_minutes)
    target_squad = df.loc[df["Row_Key"] == target_key, "Squad"]
    if foot is None:  # role göre varsayılan
        group = df.loc[df["Row_Key"] == target_key, "Score_Group"]
        foot = PlayerSimilarityEngine.default_foot_mode(group.iloc[0] if len(group) else None)
    fit = cached_style_fit(target_squad.iloc[0]) if len(target_squad) else {}
    return PlayerSimilarityEngine(df).find_similar_players(
        target_key=target_key, top_n=top_n, max_age=max_age, leagues=list(leagues),
        style_fit=fit, team_style_weight=team_style_weight, side=side, foot=foot,
        same_play_style=same_play_style,
    )


FOOT_TR = TMap({"left": "Sol", "right": "Sağ", "both": "Çift"})


# Kulübün kendi kadrosu için alt süre eşiği: süre filtresine takılan kendi oyuncuları da mevcut
# 11'e aday olur (tamamen oynamamış/sakat oyuncunun istatistiği olmadığından 90 dk alt sınır)
OWN_SQUAD_MIN_MINUTES = 90


def _optimizer(min_minutes, score_mix: tuple, own_pool: bool = False) -> SquadOptimizer:
    """Karar skoru eklenmiş havuzla optimizer kurar. score_mix = (form ağırlığı, hoca tercihi ağırlığı).
    own_pool=True: kulüp kadrosu süre filtresinden muaf (bkz. SquadOptimizer.own_squad).
    Skor her zaman bütün liglerle hesaplanır; lig filtresi yalnızca adayları süzer (optimize_starting_xi
    `selected_leagues`). Önce süzülseydi piyasa değeri yüzdeliği değişir, aynı oyuncunun skoru oynardı."""
    df, _, _ = load_processed_data(min_minutes)
    form_w, coach_w = score_mix
    pool = None
    if own_pool:
        key = min_minutes if isinstance(min_minutes, tuple) else (int(min_minutes), ())
        if key[0] > OWN_SQUAD_MIN_MINUTES:
            full, _, _ = load_processed_data((OWN_SQUAD_MIN_MINUTES, key[1]))
            pool = add_decision_score(full, form_w, coach_w)
    return SquadOptimizer(add_decision_score(df, form_w, coach_w), score_column="Decision_Score",
                          own_pool=pool)


@st.cache_data(max_entries=64, show_spinner="Optimum 11 hesaplanıyor / Solving the best XI...")
def _cached_optimize(lang: str, min_minutes: int, score_mix: tuple, leagues: tuple, excluded_squads: tuple, **kwargs):
    return _optimizer(min_minutes, score_mix).optimize_starting_xi(
        selected_leagues=list(leagues), excluded_squads=list(excluded_squads), **kwargs
    )


def cached_optimize(*args, **kwargs):
    """Çözülemezse dönen açıklama geçerli dilde yazıldığı için dil önbellek anahtarına girer."""
    return _cached_optimize(get_language(), *args, **kwargs)


@st.cache_data(max_entries=16, show_spinner="Bütçe eğrisi hesaplanıyor / Solving the budget curve...")
def cached_frontier(min_minutes: int, score_mix: tuple, leagues: tuple, excluded_squads: tuple,
                    budgets: tuple, **kwargs):
    return _optimizer(min_minutes, score_mix).budget_frontier(
        list(budgets), selected_leagues=list(leagues), excluded_squads=list(excluded_squads), **kwargs
    )


@st.cache_data(max_entries=32, show_spinner="Transfer planı hesaplanıyor / Solving the transfer plan...")
def _cached_transfer_plan(lang: str, min_minutes: int, score_mix: tuple, leagues: tuple, club: str,
                          protected_ids: tuple = None, style_weight: float = 0.0, **kwargs):
    return _optimizer(min_minutes, score_mix, own_pool=True).plan_transfers(
        club, target_leagues=list(leagues),
        protected_ids=list(protected_ids) if protected_ids is not None else None,
        style_fit=cached_style_fit(club) if style_weight else None, style_weight=style_weight, **kwargs)


def cached_transfer_plan(*args, **kwargs):
    """Bkz. cached_optimize: dil anahtara girer."""
    return _cached_transfer_plan(get_language(), *args, **kwargs)


@st.cache_data(max_entries=16, show_spinner="Alternatif planlar hesaplanıyor / Solving alternative plans...")
def cached_alternative_plans(min_minutes: int, score_mix: tuple, leagues: tuple, club: str, skip_ids: tuple,
                             protected_ids: tuple = None, style_weight: float = 0.0, **kwargs):
    return _optimizer(min_minutes, score_mix, own_pool=True).alternative_plans(
        club, n_plans=2, skip_ids=list(skip_ids), target_leagues=list(leagues),
        protected_ids=list(protected_ids) if protected_ids is not None else None,
        style_fit=cached_style_fit(club) if style_weight else None, style_weight=style_weight, **kwargs)


@st.cache_data(max_entries=16, show_spinner="Bütçe eğrisi hesaplanıyor / Solving the plan for every budget...")
def cached_transfer_frontier(min_minutes: int, score_mix: tuple, leagues: tuple, club: str, budgets: tuple,
                             protected_ids: tuple = None, style_weight: float = 0.0, **kwargs):
    return _optimizer(min_minutes, score_mix, own_pool=True).transfer_frontier(
        club, list(budgets), target_leagues=list(leagues),
        protected_ids=list(protected_ids) if protected_ids is not None else None,
        style_fit=cached_style_fit(club) if style_weight else None, style_weight=style_weight, **kwargs)


@st.cache_data(show_spinner=False)
def backtest_summary() -> dict:
    """Değer modelinin son "bir sonraki güncelleme" sınavı (data/backtest_report.json) ya da boş sözlük."""
    try:
        with open(os.path.join(_APP_DIR, "data", "backtest_report.json"), encoding="utf-8") as fh:
            rep = json.load(fh).get("next_update") or {}
    except (OSError, ValueError):
        return {}
    return rep if {"start", "opportunities", "opportunity_good_peers"} <= set(rep) else {}


@st.cache_data(max_entries=32, show_spinner=False)
def cached_own_squad(min_minutes, score_mix: tuple, club: str) -> pd.DataFrame:
    """Kulübün mevcut kadrosu (süre filtresinin altındaki kendi oyuncuları dahil)."""
    own = _optimizer(min_minutes, score_mix, own_pool=True).own_squad(club)
    return own[["Player_ID", "Player", "Min", "Low_Minutes"]].sort_values("Min", ascending=False)


@st.cache_data(max_entries=64, show_spinner=False)
def cached_club_xi(min_minutes: int, score_mix: tuple, club: str, formation: str):
    """Kulübün kendi kadrosuyla kurulabilecek en iyi 11 (transfersiz)."""
    return _optimizer(min_minutes, score_mix, own_pool=True).club_xi(club, formation)


@st.cache_resource(max_entries=2, show_spinner=False)
def _decision_df(min_minutes, score_mix: tuple):
    return _optimizer(min_minutes, score_mix).df


def cached_decision_df(min_minutes, score_mix: tuple):
    return share(_decision_df(min_minutes, score_mix))


# Streamlit önbelleği yalnızca fonksiyonun koduna ve argümanlarına bakar; veri dosyaları
# (data/*.csv) ya da hesaplama modülleri GitHub'dan güncellendiğinde eski sonuçları göstermeye
# devam eder (uygulama yeniden başlatılana kadar). Bu yüzden her çalıştırmada veri ve modül
# dosyalarının imzasına bakılır; değişmişse bütün önbellek temizlenir.
_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo kökü
_WATCHED_MODULES = ["data_processor.py", "squad_optimizer.py", "similarity_engine.py", "value_model.py",
                    "headtohead.py", "team_style.py", "tactical_role.py", "value_growth.py", "i18n.py"]


def _data_signature() -> tuple:
    files = []
    data_dir = os.path.join(_APP_DIR, "data")
    for root, _, names in os.walk(data_dir):
        for n in names:
            files.append(os.path.join(root, n))
    files += [os.path.join(_APP_DIR, m) for m in _WATCHED_MODULES]
    sig = []
    for f in sorted(files):
        try:
            st_ = os.stat(f)
            sig.append((os.path.relpath(f, _APP_DIR), st_.st_size, int(st_.st_mtime)))
        except OSError:
            continue
    return tuple(sig)


@st.cache_resource(show_spinner=False)
def _cache_state() -> dict:
    return {"sig": None}


def _refresh_caches_if_data_changed() -> None:
    state = _cache_state()
    sig = _data_signature()
    # İlk çalıştırmada da temizlenir: yeni süreçte önbellek zaten boştur, ama bu kod GitHub'dan
    # canlı bir uygulamaya ilk kez geldiğinde önceki sürümün eski sonuçları silinmiş olur.
    if state["sig"] != sig:
        st.cache_data.clear()
        for cached in (team_style, _processed, _decision_df, _history, cached_value_model):
            cached.clear()
    state["sig"] = sig


@st.cache_resource(show_spinner=False)
def _history():
    return h2h.load_history()


def cached_history():
    return share(_history())


# Tablolarda kod adları yerine okunur başlıklar gösterilir (İngilizceleri locales/en.json)
COLUMN_LABELS = TMap({
    "Player": "Oyuncu", "Squad": "Kulüp", "League": "Lig", "Age": "Yaş", "Min": "Dakika",
    "Score_Group": "Rol", "TM_Sub_Position": "Alt Mevki (TM)", "TM_Foot": "Ayak", "Play_Style_Label": "Oyun Tarzı", "Assigned_Role": "Görev",
    "Gls": "Gol", "Ast": "Asist", "Gls_p90": "Gol/90", "Ast_p90": "Asist/90",
    "xG_p90": "xG/90", "xA_p90": "xA/90", "Chances_p90": "Şans/90", "Box_Touches_p90": "Ceza Sah. Temas/90",
    "Line_Breaking_p90": "Çizgi Kıran Pas/90", "Recoveries_p90": "Top Kazanma/90",
    "Poss_Won_Att3rd_p90": "Önde Top Kazanma/90", "Goals_Prevented_p90": "Önlenen Gol/90",
    "Pass_Pct": "Pas %", "FotMob_Rating": "FotMob Puanı",
    "Duels_Won_p90": "İkili Kazanma/90", "Aerials_Won_p90": "Hava Topu/90", "Poss_Lost_p90": "Top Kaybı/90",
    "Final_Third_Passes_p90": "Son 1/3 Pas/90", "Duel_Pct": "İkili %", "Aerial_Pct": "Hava Topu %",
    "Sofascore_Rating": "Sofascore Puanı",
    "Def_Actions_p90": "Savunma Aks./90", "GA_non_pk_p90": "PS'siz G+A/90",
    "OptiScout_Score": "OptiScout", "Effective_Score": "Rol Skoru", "Score_Confidence": "Güven %",
    "OptiScout_Raw": "Ham Skor", "P_Up": "Artma %", "P_Down": "Düşme %",
    "Similarity_Score": "Benzerlik", "Team_Style_Fit": "Takım Stili", "Style_Score": "Stil", "Level_Score": "Seviye", "Market_Value_M": "Piyasa Değeri",
    "Role_Fit": "Rol Uyumu", "Improvement": "Kazanç",
    "Pred_Value_M": "Tahmini Değer", "Value_Ratio": "Fırsat Katsayısı",
    "Contract_Label": "Sözleşme", "Contract_Source": "Sözleşme Kaynağı", "Sale_Value_M": "Satış Geliri", "Importance_Label": "Takımdaki Rolü",
    "Decision_Score": "Karar Skoru", "Reputation_Score": "Kalıcı Kalite", "Coach_Score": "Hoca Tercihi", "Impact_Score": "Takıma Etki", "Contract_Expiry": "Sözleşme Bitişi", "Est_Fee_M": "Tahmini Bedel",
    "Attacking_Score": "Hücum", "Creativity_Score": "Yaratıcılık", "Defensive_Score": "Savunma",
    "Goalkeeping_Score": "Kalecilik", "Discipline_Score": "Disiplin", "Saves_p90": "Kurtarış/90",
})
SUB_POSITION_TR = TMap({
    "Goalkeeper": "Kaleci", "Centre-Back": "Stoper", "Left-Back": "Sol Bek", "Right-Back": "Sağ Bek",
    "Defensive Midfield": "Ön Libero", "Central Midfield": "Merkez Orta Saha",
    "Attacking Midfield": "10 Numara", "Left Midfield": "Sol Orta Saha", "Right Midfield": "Sağ Orta Saha",
    "Left Winger": "Sol Kanat", "Right Winger": "Sağ Kanat", "Second Striker": "İkinci Forvet",
    "Centre-Forward": "Santrfor",
})


AXIS_LABELS = TMap({
    "Sh/90": "Şut/90", "SoT/90": "İsabetli Şut/90", "Gls_p90": "Gol/90", "Ast_p90": "Asist/90",
    "Crs_p90": "Orta/90", "TklW_p90": "Top Kapma/90", "Int_p90": "Araya Girme/90",
    "GA_non_pk_p90": "Penaltısız Gol+Asist/90", "Def_Actions_p90": "Savunma Aksiyonu/90",
    "xG_p90": "xG/90", "xA_p90": "xA/90", "Chances_p90": "Yaratılan Şans/90",
    "Box_Touches_p90": "Rakip Ceza Sahasında Topla Buluşma/90", "Line_Breaking_p90": "Çizgi Kıran Pas/90",
    "Recoveries_p90": "Top Kazanma/90", "Poss_Won_Att3rd_p90": "Son Üçte Birde Top Kazanma/90",
    "Duels_Won_p90": "Kazanılan İkili Mücadele/90", "Aerials_Won_p90": "Kazanılan Hava Topu/90",
    "Final_Third_Passes_p90": "Son Üçte Birde İsabetli Pas/90",
})


def show_table(frame, **kwargs):
    """st.dataframe sarmalayıcısı: okunur başlıklar, rol adları ve sayı biçimleri."""
    t = frame.copy()
    if "Score_Group" in t.columns:
        t["Score_Group"] = t["Score_Group"].map(lambda g: ROLE_GROUP_LABELS.get(g, g))
    if "TM_Sub_Position" in t.columns:
        t["TM_Sub_Position"] = t["TM_Sub_Position"].map(lambda v: SUB_POSITION_TR.get(v, v) if isinstance(v, str) else "—")
    for col in ("Play_Style_Label", "Contract_Label", "Contract_Source", "Importance_Label"):
        if col in t.columns:
            t[col] = t[col].map(T_any)
    if "Contract_Source" in t.columns:
        t["Contract_Source"] = t["Contract_Source"].replace("Yaz transferi", T("⚠️ Yaz transferi"))
    if "Age" in t.columns:
        t["Age"] = t["Age"].round(0).astype("Int64")
    t = t.rename(columns=dict(COLUMN_LABELS))
    config = {
        T("Piyasa Değeri"): st.column_config.NumberColumn(format="€%.1fM"),
        T("Tahmini Değer"): st.column_config.NumberColumn(format="€%.1fM"),
        T("Tahmini Bedel"): st.column_config.NumberColumn(format="€%.1fM"),
        T("Satış Geliri"): st.column_config.NumberColumn(format="€%.1fM"),
        T("Fırsat Katsayısı"): st.column_config.NumberColumn(format="%.1fx"),
        T("Artma %"): st.column_config.ProgressColumn(format=T("%%%d"), min_value=0, max_value=100),
        T("Düşme %"): st.column_config.NumberColumn(format=T("%%%d")),
        T("Rol Uyumu"): st.column_config.NumberColumn(format="%.2f"),
    }
    for col in ["OptiScout", T("Rol Skoru"), T("Benzerlik"), T("Karar Skoru"), T("Kalıcı Kalite"), T("Takıma Etki"),
                T("Kazanç"), T("Hücum"), T("Yaratıcılık"), T("Savunma"), T("Kalecilik"), T("Disiplin")]:
        config[col] = st.column_config.NumberColumn(format="%.1f")
    for col in [T("Gol/90"), T("Asist/90"), T("Savunma Aks./90"), T("PS'siz G+A/90"), T("Kurtarış/90")]:
        config[col] = st.column_config.NumberColumn(format="%.2f")
    config.update(kwargs.pop("column_config", {}) or {})
    kwargs.setdefault("hide_index", True)
    kwargs.setdefault("width", "stretch")
    return st.dataframe(t, column_config=config, **kwargs)


PROFILE_PAGE = "views/profile.py"


def open_profile(row_key: str) -> None:
    """Oyuncu profili sayfasına geçer (seçili oyuncu oturumda saklanır)."""
    st.session_state["profile_key"] = row_key
    st.switch_page(PROFILE_PAGE)


def player_table(frame, row_keys, key: str, **kwargs):
    """show_table + satıra tıklayınca oyuncu profili. row_keys: tablodaki satırlarla aynı sıradaki
    Row_Key değerleri. Aynı seçim tekrar işlenmez (profilden geri dönünce yeniden yönlendirmesin)."""
    row_keys = list(row_keys)
    event = show_table(frame, key=key, on_select="rerun", selection_mode="single-row", **kwargs)
    rows = getattr(getattr(event, "selection", None), "rows", []) or []
    if rows and rows[0] < len(row_keys):
        chosen = row_keys[rows[0]]
        if st.session_state.get(f"{key}__opened") != chosen:
            st.session_state[f"{key}__opened"] = chosen
            open_profile(chosen)
    else:
        st.session_state.pop(f"{key}__opened", None)
    return event


@st.cache_resource(max_entries=2, show_spinner="Değer modeli eğitiliyor / Training the value model...")
def cached_value_model(min_minutes):
    """Bütün oturumlar aynı nesneyi kullanır: sayfalar tablolarını değiştirmeden önce kopyalamalı."""
    df, _, _ = load_processed_data(min_minutes)
    return MarketValueModel(df).fit()


@st.cache_data(max_entries=4, show_spinner="Değer artışı hesaplanıyor / Estimating value growth...")
def cached_growth(min_minutes) -> pd.DataFrame:
    """Uygun oyuncular + bir yıl içinde %25+ artma / düşme olasılığı, yüzde (value_growth.py)."""
    df, _, _ = load_processed_data(min_minutes)
    try:
        out = GrowthModel().predict(df)
    except (OSError, ValueError):  # eğitim tablosu yoksa sayfa yine de açılsın
        return pd.DataFrame(columns=["Row_Key", "P_Up", "P_Down"])
    for c in ("P_Up", "P_Down"):
        out[c] = (out[c] * 100).round(0)
    return out[["Row_Key", "Player", "Squad", "League", "Score_Group", "Play_Style_Label", "Age", "Min",
                "OptiScout_Score", "Market_Value_EUR", "P_Up", "P_Down"]]


def fmt_value(v) -> str:
    """Piyasa değerini okunabilir biçimde yazar: 45.0 -> '€45M'."""
    if v is None or v != v:  # None veya NaN
        return "?"
    if abs(v) < 0.0005:
        return "€0"
    if v < 0:
        return "−" + fmt_value(-v)
    return f"€{v:,.0f}M" if v >= 1 else f"€{v * 1000:,.0f}K"


# Saha çizimi için yaklaşık ölçek (sahanın 1 x / y birimi kaç piksel): etiket kutularının
# çakışmasını tahmin etmek için. Gerçek genişlik ekrana göre değişir; tam genişlik ve yan yana
# iki saha (dar) için tipik masaüstü değerleri varsayılır.
_PX_PER_Y = 3.9
_PX_PER_X = {False: 8.2, True: 4.2}


def _label_box(x, y, text, below, dx, px_x):
    """Etiket kutusunun saha birimlerinde yaklaşık sınırları (x0, x1, y0, y1)."""
    lines = text.split("<br>")
    plain = [re.sub(r"<[^>]+>", "", ln) for ln in lines]
    w = (max(len(ln) for ln in plain) * 6.0 + 8) / px_x
    h = (len(lines) * 14 + 6) / _PX_PER_Y
    off = 16 / _PX_PER_Y
    y0, y1 = (y - off - h, y - off) if below else (y + off, y + off + h)
    cx = x + dx * w
    return cx - w / 2, cx + w / 2, y0, y1


def _overlap(a, b):
    w = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
    return w * h


def _place_pitch_labels(fig, placements, three_cb, narrow=False):
    """Etiketleri koyu zeminli kutularla yazar (saha çizgileri yazının üstünden geçip okunmayı
    zorlaştırmasın). Her etiket için sırayla oyuncunun üstü, altı ve iki yana kaydırılmış halleri
    denenir; başka bir oyuncunun yuvarlağını ya da önceki etiketleri en az kapatan yer seçilir.
    Kaleci 3'lü savunmada ortadaki stoperin etiketiyle çakışmasın diye önce altta denenir."""
    px_x = _PX_PER_X[narrow]
    marker_r = 15
    markers = [(x - marker_r / px_x, x + marker_r / px_x,
                y - marker_r / _PX_PER_Y, y + marker_r / _PX_PER_Y) for x, y, _, _ in placements]
    placed = []
    for i, (x, y, text, group) in enumerate(placements):
        sides = [True, False] if (group == "GK" and three_cb) else [False, True]
        options = [(below, dx) for dx in (0.0, -0.4, 0.4) for below in sides]
        best = None
        for rank, (below, dx) in enumerate(options):
            box = _label_box(x, y, text, below, dx, px_x)
            cost = sum(_overlap(box, m) for j, m in enumerate(markers) if j != i) * 3
            cost += sum(_overlap(box, p) for p in placed)
            cost += max(0.0, box[3] - 114) * 50 + max(0.0, -5 - box[2]) * 50  # sahanın dışına taşma
            cost += max(0.0, box[1] - 106) * 50 + max(0.0, -16 - box[0]) * 50
            cost += rank * 0.01  # eşitlikte doğal sıra (üst, alt, kaydırılmış)
            if best is None or cost < best[0]:
                best = (cost, below, dx, box)
            if cost < 0.05:
                break
        _, below, dx, box = best
        placed.append(box)
        fig.add_annotation(
            x=x, y=y, text=text, showarrow=False,
            yanchor="top" if below else "bottom", yshift=-16 if below else 16,
            xshift=dx * (box[1] - box[0]) * px_x,
            font=dict(color="white", size=11),
            bgcolor="rgba(17, 24, 39, 0.78)", borderpad=3,
        )



def _add_point_labels(fig, frame, x_col, y_col, label_col, max_labels=15, width_px=900, height_px=430):
    """Dağılım grafiğinde isimleri birbirinin üstüne binmeyecek şekilde yazar. En yüksek skorlu
    oyuncudan başlayarak her isim noktanın üstüne, altına, sağına ya da soluna denenir; hiçbir yere
    çakışmadan sığmıyorsa (ör. aynı noktada toplanmış kaleciler) yazılmaz, fareyle görülür."""
    xs = frame[x_col].astype(float)
    ys = frame[y_col].astype(float)
    if xs.empty:
        return
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    sx = width_px / ((x1 - x0) or 1.0)
    sy = height_px / ((y1 - y0) or 1.0)
    placed = []
    for _, r in frame.head(max_labels).iterrows():
        name = r[label_col]
        px_, py_ = (r[x_col] - x0) * sx, (r[y_col] - y0) * sy
        w, h = len(name) * 6.2 + 6, 15
        for dx, dy, xa, ya in ((0, 14, "center", "bottom"), (0, -14, "center", "top"),
                               (12, 0, "left", "middle"), (-12, 0, "right", "middle")):
            cx = px_ + dx + {"left": w / 2, "right": -w / 2}.get(xa, 0)
            cy = py_ + dy + {"bottom": h / 2, "top": -h / 2}.get(ya, 0)
            box = (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)
            if all(box[1] <= b[0] or box[0] >= b[1] or box[3] <= b[2] or box[2] >= b[3] for b in placed):
                placed.append(box)
                fig.add_annotation(x=r[x_col], y=r[y_col], text=name, showarrow=False,
                                   xshift=dx, yshift=dy, xanchor=xa, yanchor=ya,
                                   font=dict(size=11, color="white"))
                break


def draw_tactical_pitch(xi_df, has_values: bool = False,
                        title: str = None,
                        home_club: str = None, narrow: bool = False) -> go.Figure:
    """home_club verilirse o kulübün oyuncularında kulüp adı yazılmaz (dar sahada etiketler kısalır).
    narrow: saha yan yana iki sütundan birinde çiziliyor; etiket yerleşimi dar genişliğe göre yapılır."""
    title = title or T("⚽ Optimum İlk 11 Saha Dizilişi (Taktik Tahtası)")
    fig = go.Figure()

    pitch_shapes = [
        dict(type="rect", x0=0, y0=0, x1=100, y1=100, line=dict(color="white", width=2), fillcolor="#1b4d3e", layer="below"),
        dict(type="line", x0=50, y0=0, x1=50, y1=100, line=dict(color="white", width=2), layer="below"),
        dict(type="circle", x0=40, y0=38, x1=60, y1=62, line=dict(color="white", width=2), layer="below"),
        dict(type="rect", x0=0, y0=22, x1=16, y1=78, line=dict(color="white", width=2), layer="below"),
        dict(type="rect", x0=84, y0=22, x1=100, y1=78, line=dict(color="white", width=2), layer="below"),
    ]
    fig.update_layout(shapes=pitch_shapes)

    # Takım soldan sağa hücum eder: x = derinlik, y = genişlik (y yüksek = sol kanat)
    role_xy = {
        "GK": (5, [50]),
        "CB": (22, None), "LB": (27, [88]), "RB": (27, [12]),
        "LWB": (40, [86]), "RWB": (40, [14]),
        "DM": (40, None), "CM": (53, None), "AM": (66, None),
        "LM": (58, [86]), "RM": (58, [14]),
        "LW": (77, [84]), "RW": (77, [16]),
        "ST": (86, None),
    }
    central_spread = {1: [50], 2: [33, 67], 3: [26, 50, 74]}
    group_colors = {"GK": "#f59e0b", "DF": "#3b82f6", "MF": "#10b981", "FW": "#ef4444"}

    three_cb = int((xi_df["Assigned_Role"] == "CB").sum()) >= 3
    placements = []
    for group in ["GK", "DF", "MF", "FW"]:
        xs, ys, labels, ring_colors, ring_widths = [], [], [], [], []
        group_df = xi_df[xi_df["Assigned_Pos"] == group]
        for role, role_df in group_df.groupby("Assigned_Role", sort=False):
            x, fixed_y = role_xy[role]
            y_list = fixed_y or central_spread.get(len(role_df), [50] * len(role_df))
            for (_, row), y in zip(role_df.iterrows(), y_list):
                is_new = bool(row.get("New_Signing", False))
                xs.append(x)
                ys.append(y)
                ring_colors.append("#facc15" if is_new else "white")
                ring_widths.append(5 if is_new else 2)
                natural = row.get("TM_Sub_Position")
                natural_tr = (SUB_POSITION_TR.get(natural) if isinstance(natural, str) else None) \
                    or T("mevki bilinmiyor")
                labels.append(
                    f"<b>{'★ ' if is_new else ''}{'🔒 ' if row.get('Locked', False) else ''}{row['Player']}</b>"
                    f"{'*' if row['Out_Of_Position'] else ''}"
                    f"{T('<br><i>(asıl: ') + natural_tr + ')</i>' if row['Out_Of_Position'] else ''}"
                    f"<br>{role}{'' if row['Squad'] == home_club else ' · ' + row['Squad']} ("
                    f"{row['OptiScout_Score']}"
                    f"{'→' + str(row['Effective_Score']) if row['Out_Of_Position'] and 'Effective_Score' in row else ''})"
                    f"{' · ' + fmt_value(row['Market_Value_M']) if has_values else ''}"
                )
        if not xs:
            continue
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                marker=dict(size=26, color=group_colors[group], line=dict(width=ring_widths, color=ring_colors)),
                hovertext=labels,
                hoverinfo="text",
                name=group,
                cliponaxis=False,
            )
        )
        placements.extend(zip(xs, ys, labels, [group] * len(xs)))

    _place_pitch_labels(fig, placements, three_cb, narrow)

    # Kalecinin etiketi sahanın sol çizgisine yakın: kesilmemesi için solda ek boşluk
    fig.update_xaxes(range=[-16, 106], visible=False)
    # Üstte ek boşluk: sol bek / sol kanadın 3 satırlık etiketi sahanın üst çizgisinden taşmasın
    fig.update_yaxes(range=[-5, 114], visible=False)
    fig.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="#111827",
        paper_bgcolor="#111827",
        title=dict(text=title, font=dict(color="white")),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="white")),
    )
    return fig
