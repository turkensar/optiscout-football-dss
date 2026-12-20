import json
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_processor import (BIG5_LEAGUE_STRENGTH, DEFAULT_LEAGUE_STRENGTH, ROLE_GROUP_LABELS,
                            UNKNOWN_LEAGUE_STRENGTH,
                            FootballDataProcessor, load_data_versions,
                            add_decision_score, applicable_sub_scores)
from similarity_engine import PlayerSimilarityEngine
import headtohead as h2h
from squad_optimizer import SquadOptimizer
from team_style import FEATURES as TEAM_STYLE_FEATURES, TeamStyle

try:
    from scripts.import_tm_live import TM_LEAGUES as TM_LEAGUE_NAMES
except ImportError:  # betik yoksa adlar kod olarak gosterilir
    TM_LEAGUE_NAMES = {}
from value_model import MarketValueModel

st.set_page_config(
    page_title="OptiScout | Football Scouting DSS",
    page_icon="⚽",
    layout="wide",
)


@st.cache_data
def load_processed_data(data_key):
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
    return df, processor.source_file, processor.has_market_values


@st.cache_data
def extra_leagues() -> list:
    return FootballDataProcessor().extra_league_names()


# Streamlit her etkileşimde (kaydırıcı, filtre) bütün sayfayı baştan çalıştırır.
# Aşağıdaki fonksiyonlar sonuçlarını girdilerine göre önbelleğe alır; böylece örneğin
# 1. sekmedeki yaş filtresi değişince MILP ve benzerlik hesabı tekrar yapılmaz.
# Listeler önbellek anahtarı olabilmesi için tuple olarak geçirilir.
LEAGUE_FOLDER_NAMES = {
    "premier_league": "Premier League", "la_liga": "La Liga", "bundesliga": "Bundesliga",
    "serie_a": "Serie A", "ligue_1": "Ligue 1", "super_lig": "Süper Lig",
    "primeira_liga": "Primeira Liga", "eredivisie": "Eredivisie", "belgian_pro_league": "Belçika",
    "championship": "Championship", "brasileirao": "Brasileirão", "liga_profesional_argentina": "Arjantin",
    "mls": "MLS", "austrian_bundesliga": "Avusturya", "swiss_super_league": "İsviçre",
    "danish_superliga": "Danimarka", "scottish_premiership": "İskoçya", "czech_first_league": "Çekya",
    "croatian_football_league": "Hırvatistan", "ekstraklasa": "Polonya",
    "super_league_greece": "Yunanistan", "serbian_superliga": "Sırbistan",
}


@st.cache_resource(show_spinner=False)
def team_style() -> TeamStyle:
    return TeamStyle()


@st.cache_data(max_entries=64, show_spinner=False)
def cached_style_fit(club: str) -> dict:
    """Kulübe takım stili uyumu: kulüp -> 0-1 (veri yoksa boş)."""
    return team_style().fit_map(club)


@st.cache_data(max_entries=64, show_spinner=False)
def cached_similar_players(min_minutes: int, target_key: str, top_n: int, max_age: int, leagues: tuple,
                           team_style_weight: float = 0.0):
    df, _, _ = load_processed_data(min_minutes)
    target_squad = df.loc[df["Row_Key"] == target_key, "Squad"]
    fit = cached_style_fit(target_squad.iloc[0]) if len(target_squad) else {}
    return PlayerSimilarityEngine(df).find_similar_players(
        target_key=target_key, top_n=top_n, max_age=max_age, leagues=list(leagues),
        style_fit=fit, team_style_weight=team_style_weight,
    )


# Kulübün kendi kadrosu için alt süre eşiği: süre filtresine takılan kendi oyuncuları da mevcut
# 11'e aday olur (tamamen oynamamış/sakat oyuncunun istatistiği olmadığından 90 dk alt sınır)
OWN_SQUAD_MIN_MINUTES = 90


def _optimizer(min_minutes, score_mix: tuple, leagues: tuple = None, own_pool: bool = False) -> SquadOptimizer:
    """Karar skoru eklenmiş havuzla optimizer kurar. score_mix = (form ağırlığı, hoca tercihi ağırlığı).
    own_pool=True: kulüp kadrosu süre filtresinden muaf (bkz. SquadOptimizer.own_squad)."""
    df, _, _ = load_processed_data(min_minutes)
    if leagues is not None:
        df = df[df["League"].isin(leagues)]
    form_w, coach_w = score_mix
    pool = None
    if own_pool:
        key = min_minutes if isinstance(min_minutes, tuple) else (int(min_minutes), ())
        if key[0] > OWN_SQUAD_MIN_MINUTES:
            full, _, _ = load_processed_data((OWN_SQUAD_MIN_MINUTES, key[1]))
            pool = add_decision_score(full, form_w, coach_w)
    return SquadOptimizer(add_decision_score(df, form_w, coach_w), score_column="Decision_Score",
                          own_pool=pool)


@st.cache_data(max_entries=64, show_spinner="Optimum 11 hesaplanıyor...")
def cached_optimize(min_minutes: int, score_mix: tuple, leagues: tuple, excluded_squads: tuple, **kwargs):
    return _optimizer(min_minutes, score_mix, leagues).optimize_starting_xi(
        selected_leagues=list(leagues), excluded_squads=list(excluded_squads), **kwargs
    )


@st.cache_data(max_entries=16, show_spinner="Bütçe eğrisi hesaplanıyor...")
def cached_frontier(min_minutes: int, score_mix: tuple, leagues: tuple, excluded_squads: tuple,
                    budgets: tuple, **kwargs):
    return _optimizer(min_minutes, score_mix, leagues).budget_frontier(
        list(budgets), selected_leagues=list(leagues), excluded_squads=list(excluded_squads), **kwargs
    )


@st.cache_data(max_entries=32, show_spinner="Transfer planı hesaplanıyor...")
def cached_transfer_plan(min_minutes: int, score_mix: tuple, leagues: tuple, club: str,
                         protected_ids: tuple = None, style_weight: float = 0.0, **kwargs):
    return _optimizer(min_minutes, score_mix, own_pool=True).plan_transfers(
        club, target_leagues=list(leagues),
        protected_ids=list(protected_ids) if protected_ids is not None else None,
        style_fit=cached_style_fit(club) if style_weight else None, style_weight=style_weight, **kwargs)


@st.cache_data(max_entries=32, show_spinner=False)
def cached_own_squad(min_minutes, score_mix: tuple, club: str) -> pd.DataFrame:
    """Kulübün mevcut kadrosu (süre filtresinin altındaki kendi oyuncuları dahil)."""
    own = _optimizer(min_minutes, score_mix, own_pool=True).own_squad(club)
    return own[["Player_ID", "Player", "Min", "Low_Minutes"]].sort_values("Min", ascending=False)


@st.cache_data(max_entries=64, show_spinner=False)
def cached_club_xi(min_minutes: int, score_mix: tuple, club: str, formation: str):
    """Kulübün kendi kadrosuyla kurulabilecek en iyi 11 (transfersiz)."""
    return _optimizer(min_minutes, score_mix, own_pool=True).club_xi(club, formation)


@st.cache_data(max_entries=8, show_spinner=False)
def cached_decision_df(min_minutes: int, score_mix: tuple):
    return _optimizer(min_minutes, score_mix).df


# Streamlit önbelleği yalnızca fonksiyonun koduna ve argümanlarına bakar; veri dosyaları
# (data/*.csv) ya da hesaplama modülleri GitHub'dan güncellendiğinde eski sonuçları göstermeye
# devam eder (uygulama yeniden başlatılana kadar). Bu yüzden her çalıştırmada veri ve modül
# dosyalarının imzasına bakılır; değişmişse bütün önbellek temizlenir.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_WATCHED_MODULES = ["data_processor.py", "squad_optimizer.py", "similarity_engine.py", "value_model.py",
                    "headtohead.py", "team_style.py"]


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
        team_style.clear()
    state["sig"] = sig


@st.cache_data(show_spinner=False)
def cached_history():
    return h2h.load_history()


# Tablolarda kod adları yerine okunur Türkçe başlıklar gösterilir
COLUMN_LABELS = {
    "Player": "Oyuncu", "Squad": "Kulüp", "League": "Lig", "Age": "Yaş", "Min": "Dakika",
    "Score_Group": "Rol", "TM_Sub_Position": "Alt Mevki (TM)", "Assigned_Role": "Görev",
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
    "OptiScout_Raw": "Ham Skor",
    "Similarity_Score": "Benzerlik", "Team_Style_Fit": "Takım Stili", "Style_Score": "Stil", "Level_Score": "Seviye", "Market_Value_M": "Piyasa Değeri",
    "Role_Fit": "Rol Uyumu", "Improvement": "Kazanç",
    "Pred_Value_M": "Tahmini Değer", "Value_Ratio": "Fırsat Katsayısı",
    "Contract_Label": "Sözleşme", "Contract_Source": "Sözleşme Kaynağı", "Sale_Value_M": "Satış Geliri", "Importance_Label": "Takımdaki Rolü",
    "Decision_Score": "Karar Skoru", "Reputation_Score": "Kalıcı Kalite", "Coach_Score": "Hoca Tercihi", "Impact_Score": "Takıma Etki", "Contract_Expiry": "Sözleşme Bitişi", "Est_Fee_M": "Tahmini Bedel",
    "Attacking_Score": "Hücum", "Creativity_Score": "Yaratıcılık", "Defensive_Score": "Savunma",
    "Goalkeeping_Score": "Kalecilik", "Discipline_Score": "Disiplin", "Saves_p90": "Kurtarış/90",
}
SUB_POSITION_TR = {
    "Goalkeeper": "Kaleci", "Centre-Back": "Stoper", "Left-Back": "Sol Bek", "Right-Back": "Sağ Bek",
    "Defensive Midfield": "Ön Libero", "Central Midfield": "Merkez Orta Saha",
    "Attacking Midfield": "10 Numara", "Left Midfield": "Sol Orta Saha", "Right Midfield": "Sağ Orta Saha",
    "Left Winger": "Sol Kanat", "Right Winger": "Sağ Kanat", "Second Striker": "İkinci Forvet",
    "Centre-Forward": "Santrfor",
}


AXIS_LABELS = {
    "Sh/90": "Şut/90", "SoT/90": "İsabetli Şut/90", "Gls_p90": "Gol/90", "Ast_p90": "Asist/90",
    "Crs_p90": "Orta/90", "TklW_p90": "Top Kapma/90", "Int_p90": "Araya Girme/90",
    "GA_non_pk_p90": "Penaltısız Gol+Asist/90", "Def_Actions_p90": "Savunma Aksiyonu/90",
    "xG_p90": "xG/90", "xA_p90": "xA/90", "Chances_p90": "Yaratılan Şans/90",
    "Box_Touches_p90": "Rakip Ceza Sahasında Topla Buluşma/90", "Line_Breaking_p90": "Çizgi Kıran Pas/90",
    "Recoveries_p90": "Top Kazanma/90", "Poss_Won_Att3rd_p90": "Son Üçte Birde Top Kazanma/90",
    "Duels_Won_p90": "Kazanılan İkili Mücadele/90", "Aerials_Won_p90": "Kazanılan Hava Topu/90",
    "Final_Third_Passes_p90": "Son Üçte Birde İsabetli Pas/90",
}


def show_table(frame, **kwargs):
    """st.dataframe sarmalayıcısı: Türkçe başlıklar, rol adları ve sayı biçimleri."""
    t = frame.copy()
    if "Score_Group" in t.columns:
        t["Score_Group"] = t["Score_Group"].map(lambda g: ROLE_GROUP_LABELS.get(g, g))
    if "TM_Sub_Position" in t.columns:
        t["TM_Sub_Position"] = t["TM_Sub_Position"].map(lambda v: SUB_POSITION_TR.get(v, v) if isinstance(v, str) else "—")
    if "Contract_Source" in t.columns:
        t["Contract_Source"] = t["Contract_Source"].replace("Yaz transferi", "⚠️ Yaz transferi")
    if "Age" in t.columns:
        t["Age"] = t["Age"].round(0).astype("Int64")
    t = t.rename(columns=COLUMN_LABELS)
    config = {
        "Piyasa Değeri": st.column_config.NumberColumn(format="€%.1fM"),
        "Tahmini Değer": st.column_config.NumberColumn(format="€%.1fM"),
        "Tahmini Bedel": st.column_config.NumberColumn(format="€%.1fM"),
        "Satış Geliri": st.column_config.NumberColumn(format="€%.1fM"),
        "Fırsat Katsayısı": st.column_config.NumberColumn(format="%.1fx"),
        "Rol Uyumu": st.column_config.NumberColumn(format="%.2f"),
    }
    for col in ["OptiScout", "Rol Skoru", "Benzerlik", "Karar Skoru", "Kalıcı Kalite", "Takıma Etki", "Kazanç", "Hücum", "Yaratıcılık",
                "Savunma", "Kalecilik", "Disiplin"]:
        config[col] = st.column_config.NumberColumn(format="%.1f")
    for col in ["Gol/90", "Asist/90", "Savunma Aks./90", "PS'siz G+A/90", "Kurtarış/90"]:
        config[col] = st.column_config.NumberColumn(format="%.2f")
    config.update(kwargs.pop("column_config", {}) or {})
    kwargs.setdefault("hide_index", True)
    kwargs.setdefault("width", "stretch")
    return st.dataframe(t, column_config=config, **kwargs)


@st.cache_data(max_entries=8, show_spinner="Değer modeli eğitiliyor...")
def cached_value_model(min_minutes: int):
    df, _, _ = load_processed_data(min_minutes)
    return MarketValueModel(df).fit()


def fmt_value(v) -> str:
    """Piyasa değerini okunabilir biçimde yazar: 45.0 -> '€45M'."""
    if v is None or v != v:  # None veya NaN
        return "?"
    if abs(v) < 0.0005:
        return "€0"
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
                        title: str = "⚽ Optimum İlk 11 Saha Dizilişi (Taktik Tahtası)",
                        home_club: str = None, narrow: bool = False) -> go.Figure:
    """home_club verilirse o kulübün oyuncularında kulüp adı yazılmaz (dar sahada etiketler kısalır).
    narrow: saha yan yana iki sütundan birinde çiziliyor; etiket yerleşimi dar genişliğe göre yapılır."""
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
                natural_tr = SUB_POSITION_TR.get(natural, "mevki bilinmiyor") if isinstance(natural, str) else "mevki bilinmiyor"
                labels.append(
                    f"<b>{'★ ' if is_new else ''}{'🔒 ' if row.get('Locked', False) else ''}{row['Player']}</b>"
                    f"{'*' if row['Out_Of_Position'] else ''}"
                    f"{'<br><i>(asıl: ' + natural_tr + ')</i>' if row['Out_Of_Position'] else ''}"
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


st.sidebar.title("⚽ OptiScout DSS")
_extra = extra_leagues()
st.sidebar.caption("2026-2027 Avrupa 5 Büyük Lig" + (f" + {', '.join(_extra)}" if _extra else "")
                   + " Karar Destek Sistemi")

min_mins = st.sidebar.slider(
    "Minimum Süre Filtresi (Dakika)", min_value=90, max_value=720, value=270, step=45
)
league_items = []
for _lg in _extra:
    _f = st.sidebar.slider(
        f"🏟️ {_lg} lig katsayısı", 0.50, 1.00, float(DEFAULT_LEAGUE_STRENGTH.get(_lg, UNKNOWN_LEAGUE_STRENGTH)), 0.05,
        key=f"league_factor_{_lg}",
        help="Bu ligdeki üretim (gol, şut, top kapma, artı/eksi) Big-5 ile kıyaslanmadan önce "
             "bu katsayıyla çarpılır. 1.00: Big-5 ortalaması seviyesinde kabul et. Varsayılan bir varsayımdır: "
             "Opta güç sıralamasında kulüp ortalamaları: Big-5 ~85 ve üzeri, Portekiz ~80, Süper Lig ve Hollanda ~78-79. "
             "Big-5 oyuncularının skorları bu ayardan etkilenmez.",
    )
    league_items.append((_lg, round(_f, 2)))
with st.sidebar.expander("🏟️ Big-5 lig katsayıları"):
    st.caption(
        "Premier League = 1.00. Lig katsayısı ligin ortalama rakip gücünü ölçer, takımın kendi gücünü "
        "değil (PSG ile ligin son takımı aynı indirimi alır); bu yüzden farklar bilinçli olarak küçük "
        "(%2-3) tutulur. Hepsini 1.00 yaparsan Big-5 ligleri eşit sayılır."
    )
    for _lg, _default in BIG5_LEAGUE_STRENGTH.items():
        _f = st.slider(f"{_lg}", 0.85, 1.00, float(_default), 0.01, key=f"league_factor_{_lg}")
        league_items.append((_lg, round(_f, 2)))
data_key = (min_mins, tuple(league_items))
_refresh_caches_if_data_changed()
df, source_file, has_values = load_processed_data(data_key)
st.sidebar.caption(f"Veri kaynağı: `{source_file}`")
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
    st.sidebar.caption(
        "Son güncelleme: Big-5 " + _versions.get("big5_updated", "—")
        + "".join(f" · {name} {_lg_dates[k]}" for k, name in _league_names.items() if k in _lg_dates)
        + " · Transfermarkt " + _versions.get("transfermarkt_snapshot", "—")
        + "".join(f" · TM {TM_LEAGUE_NAMES.get(k, k)} {d}" for k, d in _versions.get("transfermarkt_live", {}).items())
        + (f" · Sofascore {_versions['sofascore_updated']}" if _versions.get("sofascore_updated") else "")
    )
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
    _tm_date = _versions.get("transfermarkt_snapshot")
    _tm_live = [TM_LEAGUE_NAMES.get(k, k) for k in _versions.get("transfermarkt_live", {})]
    if _tm_date and (pd.Timestamp.today().normalize() - pd.Timestamp(_tm_date)).days > 60:
        st.sidebar.warning(
            f"Transfermarkt verisi {_tm_date} tarihli: kaynak proje (transfermarkt-datasets) o tarihten beri "
            "güncellenmiyor. Piyasa değerleri ve sözleşmeler yaz transferlerini ve uzatmaları içermiyor; "
            "bedel ve transfer önerilerini buna göre yorumlayın."
            + (f" Güncel değerler Transfermarkt'tan doğrudan alındı: {', '.join(_tm_live)}." if _tm_live else "")
        )
if has_values:
    _moved = df[df["Moved_Since_Snapshot"] & (df["Contract_Status"] == "moved")
                & df["Market_Value_EUR"].notna()]["Player_ID"].nunique()
    if _moved:
        st.sidebar.info(f"⚠️ Transfermarkt verisinden sonra kulüp değiştiren {_moved} oyuncunun "
                        "sözleşme indirimi kapatıldı.")
    matched_share = df["Market_Value_EUR"].notna().mean() * 100
    st.sidebar.caption(f"Transfermarkt piyasa değeri eşleşmesi: %{matched_share:.0f}")
    use_contracts = st.sidebar.checkbox(
        "📝 Gerçekçi transfer bedeli",
        value=True,
        help="Açıkken maliyet olarak piyasa değeri yerine tahmini bedel kullanılır. "
             "Sözleşme: 2027 yazında bitiyorsa değerin %15'i, son yılındaysa %60'ı. "
             "Takımdaki rol: kilit oyuncu (dakikaların ≥ %65'i) ×1.4, kenarda kalan (< %40) ×0.75. "
             "Veri tarihinden sonra kulüp değiştirdiyse indirim yok, en az ×1.2.",
    )
    form_pct = st.sidebar.slider(
        "⚖️ Güncel form ağırlığı (%)", 0, 100, 70, 5,
        help="Kadro ve transfer kararlarında kullanılan skor: bu sezonun formu (OptiScout) ile "
             "oyuncunun kalıcı kalitesinin (piyasa değerinin rolü içindeki sırası) karışımı. "
             "%100: yalnızca bu sezonun verisi. Daha düşük değerler, sezonun ilk haftalarındaki "
             "gürültüye karşı oyuncunun yıllara yayılan itibarını da hesaba katar.",
    )
else:
    use_contracts = False
    form_pct = 100
coach_pct = st.sidebar.slider(
    "🧑‍🏫 Hoca tercihi ağırlığı (%)", 0, 50, 20, 5,
    help="Oyuncunun kulübünde oynanabilecek dakikaların yüzde kaçını aldığı (dakika payı). "
         "İstatistiklerin göremediğini (antrenman, taktik uyum) teknik direktörün tercihi üzerinden "
         "yansıtır: kenarda kalan bir yıldız yerine düzenli oynayan oyuncu öne çıkar. "
         "Karar skoru = (1 − ağırlık) × kalite + ağırlık × dakika payı. 0: dakika payı dikkate alınmaz.",
)
form_weight = form_pct / 100.0
score_mix = (form_weight, coach_pct / 100.0)
cost_col = "Est_Fee_EUR" if use_contracts else "Market_Value_EUR"
cost_label = "Tahmini Transfer Bedeli" if use_contracts else "Piyasa Değeri"
cost_m_col = "Est_Fee_M" if use_contracts else "Market_Value_M"

all_leagues = sorted(df["League"].unique().tolist())
selected_leagues = st.sidebar.multiselect(
    "Lig Filtresi", options=all_leagues, default=all_leagues
)

if not selected_leagues:
    st.warning("En az bir lig seçin.")
    st.stop()

filtered_df = df[df["League"].isin(selected_leagues)].copy()

if team_style().available:
    team_style_pct = st.sidebar.slider(
        "🎨 Takım stili uyumu (%)", 0, 40, 20, 5,
        help="Transfer planında ve ikame aramasında, kulübe benzer oynayan takımlardan gelen oyuncuları "
             "öne çıkarır (topa sahip olma, xG payı, rakip ceza sahasında topla buluşma, pas, pres...). "
             "Uyum 0-1 arasıdır; aday skoru 1 + ağırlık × (uyum − 0,5) ile çarpılır. %20'de en benzer "
             "takımdan gelen oyuncu ×1,10, zıt stilde oynayan ×0,90 sayılır. 0: kapalı. "
             "Kaynak: FotMob takım istatistikleri.",
    )
else:
    team_style_pct = 0
team_style_weight = team_style_pct / 100.0

st.sidebar.markdown("---")
st.sidebar.metric("Analiz Edilen Oyuncu Havuzu", f"{len(filtered_df)} Oyuncu")

st.title("⚽ OptiScout: Oyuncu İzleme (Scouting) & Kadro Optimizasyon KDS")
st.markdown(
    "FBref **2026-2027** verileri üzerinde **Yüzdelik Dilim (Percentile) Skorlaması**, "
    "**Stil + Seviye Benzerliği** ve **Doğrusal Programlama (MILP)** "
    "ile çalışan karar destek platformu."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 1. Oyuncu Sıralaması & Kadran Analizi",
    "🔍 2. İkame Oyuncu Bulucu (Benzerlik)",
    "🧠 3. Optimum İlk 11 Çözücü (MILP)",
    "🏟️ 4. Kulüp Boşluk Analizi & Transfer Planı",
    "💎 5. Fırsat Oyuncular (Değer Tahmini)",
    "⚔️ 6. Kafa Kafaya",
])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        role_options = ["Tümü"] + [g for g in ROLE_GROUP_LABELS if g in set(df["Score_Group"])]
        pos_filter = st.selectbox(
            "Rol Seçin",
            role_options,
            format_func=lambda g: "Tümü" if g == "Tümü" else ROLE_GROUP_LABELS[g],
            help="Skorlar rol grubu içinde hesaplanır: bekler beklerle, kanatlar kanatlarla kıyaslanır.",
        )
    with col2:
        max_age_tab1 = st.slider("Maksimum Yaş", 16, 40, 25, key="age_t1")
    with col3:
        # Alt skorlar rol içinde hesaplandığı için yalnızca tek bir rol seçiliyken
        # anlamlıdır; "Tümü" görünümünde genel skor ve ham per-90 değerler sunulur.
        raw_metrics = ["Gls_p90", "Ast_p90", "xG_p90", "xA_p90", "Chances_p90", "Box_Touches_p90",
                       "Line_Breaking_p90", "Recoveries_p90", "Poss_Won_Att3rd_p90", "GA_non_pk_p90",
                       "Def_Actions_p90", "Duels_Won_p90", "Aerials_Won_p90", "Final_Third_Passes_p90",
                       "Poss_Lost_p90"]
        if pos_filter == "GK":
            raw_metrics = ["Goals_Prevented_p90", "Saves_p90"]
        sort_options = (
            ["OptiScout_Score"]
            + applicable_sub_scores("ALL" if pos_filter == "Tümü" else pos_filter)
            + raw_metrics
        )
        sort_metric = st.selectbox(
            "Sıralama Ölçütü",
            sort_options,
            format_func=lambda c: COLUMN_LABELS.get(c, c),
            help="Hücum/Yaratıcılık/Savunma gibi alt skorlar rol içinde hesaplanır; "
                 "roller arası karşılaştırılamadığı için yalnızca bir rol seçiliyken listelenir.",
        )

    view_df = filtered_df[filtered_df["Age"] <= max_age_tab1].copy()
    if pos_filter != "Tümü":
        view_df = view_df[view_df["Score_Group"] == pos_filter]

    view_df = view_df.sort_values(by=sort_metric, ascending=False, na_position="last")

    role_title = "Tümü" if pos_filter == "Tümü" else ROLE_GROUP_LABELS[pos_filter]
    st.subheader(f"🏆 En Yüksek Performanslı Oyuncular ({role_title} | Yaş <= {max_age_tab1})")
    display_cols = [
        "Player", "Squad", "League", "Score_Group", "TM_Sub_Position", "Age", "Min",
        "Gls", "Ast", "xG_p90", "xA_p90", "Def_Actions_p90", "OptiScout_Score", "Score_Confidence"
    ] + (["Market_Value_M"] if has_values else [])
    show_table(view_df[[c for c in display_cols if c in view_df.columns]].head(25), hide_index=True)
    st.caption("Güven: az dakika oynayan oyuncunun skoru ortalamaya (50) doğru çekilir; ~10 tam maçtan "
               "(900 dk) sonra %100 olur. Örn. 4 maçta parlayan bir forvet, 15 maçtır aynı seviyede "
               "oynayanın önüne geçmez.")

    st.markdown("---")
    st.subheader("🎯 Dört Kadran Performans Haritası (Outlier Tespiti)")
    c_x, c_y = st.columns(2)
    with c_x:
        x_axis_col = st.selectbox(
            "X Ekseni", ["Sh/90", "xG_p90", "Gls_p90", "Ast_p90", "xA_p90", "Chances_p90", "Line_Breaking_p90",
                         "Crs_p90", "TklW_p90", "Recoveries_p90", "Final_Third_Passes_p90"], index=0,
            format_func=lambda c: AXIS_LABELS.get(c, c),
        )
    with c_y:
        y_axis_col = st.selectbox(
            "Y Ekseni", ["Gls_p90", "xG_p90", "SoT/90", "Box_Touches_p90", "GA_non_pk_p90", "xA_p90",
                         "Int_p90", "Def_Actions_p90", "Poss_Won_Att3rd_p90", "Duels_Won_p90", "Aerials_Won_p90"], index=0,
            format_func=lambda c: AXIS_LABELS.get(c, c),
        )

    # Okunabilirlik: yalnızca en yüksek skorlu oyuncuların adı yazılır, diğerleri fareyle görülür
    plot_df = view_df.head(150).copy()
    plot_df["Rol"] = plot_df["Score_Group"].map(lambda g: ROLE_GROUP_LABELS.get(g, g))
    x_label, y_label = AXIS_LABELS.get(x_axis_col, x_axis_col), AXIS_LABELS.get(y_axis_col, y_axis_col)

    fig_scatter = px.scatter(
        plot_df,
        x=x_axis_col,
        y=y_axis_col,
        color="Rol",
        size="OptiScout_Score",
        hover_name="Player",
        hover_data={"Squad": True, "League": True, "Age": True, "Min": True,
                    "OptiScout_Score": True, "Rol": False},
        labels={x_axis_col: x_label, y_axis_col: y_label, **COLUMN_LABELS},
        template="plotly_dark",
        height=550,
        title=f"{x_label} vs {y_label} · ilk {len(plot_df)} oyuncu (en iyilerin adı gösteriliyor)",
    )
    _add_point_labels(fig_scatter, plot_df.sort_values("OptiScout_Score", ascending=False).dropna(
        subset=[x_axis_col, y_axis_col]), x_axis_col, y_axis_col, "Player")
    fig_scatter.add_vline(x=view_df[x_axis_col].median(), line_dash="dash", line_color="gray")
    fig_scatter.add_hline(y=view_df[y_axis_col].median(), line_dash="dash", line_color="gray")
    st.plotly_chart(fig_scatter)

    _hist = cached_history()
    _movers = h2h.form_movers(_hist, leagues=selected_leagues)
    if not _movers.empty:
        _d0, _d1 = _movers["From"].iloc[0], _movers["To"].iloc[0]
        with st.expander(f"📈 Formu yükselenler ve düşenler ({_d0:%d.%m} → {_d1:%d.%m})"):
            st.caption(
                "Son iki veri güncellemesi arasında OptiScout skoru en çok değişen oyuncular. "
                "Yalnızca bu arada en az 90 dakika oynamış ve toplamda en az 450 dakikası olanlar "
                "listelenir. Skorlar form geçmişinden (`data/history/`) gelir ve sabit ayarlarla "
                "hesaplanır; yukarıdaki filtrelerden etkilenmez."
            )
            _cols = ["Player", "Squad", "League", "Score_Group", "OptiScout_Score_prev", "OptiScout_Score", "Change"]
            _ren = {"OptiScout_Score_prev": "Önceki", "OptiScout_Score": "Şimdi", "Change": "Değişim"}
            _cfg = {c: st.column_config.NumberColumn(format="%.1f") for c in ["Önceki", "Şimdi"]}
            _cfg["Değişim"] = st.column_config.NumberColumn(format="%+.1f")
            mu, md = st.columns(2)
            with mu:
                st.markdown("**🔺 Yükselenler**")
                show_table(_movers.head(10)[_cols].rename(columns=_ren), column_config=_cfg)
            with md:
                st.markdown("**🔻 Düşenler**")
                show_table(_movers.tail(10).iloc[::-1][_cols].rename(columns=_ren), column_config=_cfg)

with tab2:
    st.subheader("🔍 Yıldız Oyuncu İkamesi & Genç Yetenek (Wonderkid) Keşfi")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        # İsim benzersiz değil: aynı isimli farklı oyuncular ve iki kulüpte
        # görünen transfer oyuncuları var. Bu yüzden Row_Key ile seçiyoruz.
        key_to_label = dict(zip(df["Row_Key"], df["Label"]))
        key_list = sorted(key_to_label, key=lambda k: key_to_label[k])
        yamal_keys = [k for k in key_list if k.startswith("Lamine Yamal|")]
        default_idx = key_list.index(yamal_keys[0]) if yamal_keys else 0
        target_key = st.selectbox(
            "Referans Alınacak Yıldız Oyuncu",
            key_list,
            index=default_idx,
            format_func=lambda k: key_to_label[k],
        )
    with c2:
        sim_max_age = st.slider("Alternatif Oyuncu Maksimum Yaş", 17, 38, 23)
    with c3:
        top_n_sim = st.slider("Listelenecek Oyuncu Sayısı", 5, 20, 10)

    similar_df = cached_similar_players(
        data_key, target_key, top_n_sim, sim_max_age, tuple(selected_leagues), team_style_weight
    )

    ref_row = df[df["Row_Key"] == target_key].iloc[0]
    st.info(
        f"**Referans Oyuncu:** {ref_row['Player']} ({ref_row['Squad']} - {ref_row['League']}) | "
        f"**Rol:** {ROLE_GROUP_LABELS.get(ref_row['Score_Group'], ref_row['Score_Group'])} | **Yaş:** {int(ref_row['Age'])} | "
        f"**OptiScout Skoru:** {ref_row['OptiScout_Score']}"
    )

    col_table, col_radar = st.columns([3, 2])
    with col_table:
        sim_cols = [
            "Player", "Squad", "Age", "Similarity_Score", "Style_Score", "Level_Score", "OptiScout_Score",
            "Gls_p90", "Ast_p90",
        ] + (["Team_Style_Fit"] if team_style_weight else []) + (["Market_Value_M"] if has_values else [])
        sim_view = similar_df[sim_cols].copy()
        if "Team_Style_Fit" in sim_view:
            sim_view["Team_Style_Fit"] = (sim_view["Team_Style_Fit"] * 100).round(0)
        show_table(sim_view, hide_index=True)
        st.caption(
            "**Stil:** profilin yönü (kosinüs benzerliği; 100 aynı profil, 0 ilişkisiz, negatif zıt). "
            "**Seviye:** üretim hacminin yakınlığı (aynı yönde ama çok daha üretken bir yıldız düşük alır). "
            "**Benzerlik** = Stil × (0,65 + 0,35 × Seviye)."
            + (f" **Takım stili:** adayın takımının, {ref_row['Squad']}'ın oyun stiline uyumu (0-100); "
               "sıralama benzerlik × takım stili çarpanıyla yapılır." if team_style_weight else "")
        )

    with col_radar:
        if not similar_df.empty:
            compare_key = st.selectbox(
                "Radar Grafiğinde Karşılaştırılacak Aday:",
                similar_df["Row_Key"].tolist(),
                format_func=lambda k: key_to_label[k],
            )
            comp_row = similar_df[similar_df["Row_Key"] == compare_key].iloc[0]

            if ref_row["Score_Group"] == "GK":
                # Kaleci: alt metrikler rol içi metrik puanları (yüzdelik + z-skor karışımı)
                radar_cats = ["SavePct_score", "CSPct_score", "GA90_score", "Saves_score", "Discipline_Score", "OptiScout_Score"]
                radar_labels = ["Kurtarış %", "Gol Yemeden %", "Az Gol Yeme", "Kurtarış Sayısı", "Disiplin", "Genel Skor"]
                gk_pool = df[df["Score_Group"] == "GK"].set_index("Row_Key")
                ref_row, comp_row = ref_row.copy(), comp_row.copy()
                for src, dst, asc in [("SavePct_adj", "SavePct_score", True), ("CSPct_adj", "CSPct_score", True),
                                      ("GA90_adj", "GA90_score", False), ("Saves_adj", "Saves_score", True)]:
                    pct_rank = (gk_pool[src].rank(pct=True, ascending=asc) * 100).round(1)
                    ref_row[dst] = pct_rank.get(ref_row["Row_Key"], 50.0)
                    comp_row[dst] = pct_rank.get(comp_row["Row_Key"], 50.0)
            else:
                radar_cats = ["Attacking_Score", "Creativity_Score", "Defensive_Score", "Discipline_Score", "OptiScout_Score"]
                radar_labels = ["Hücum", "Yaratıcılık", "Savunma", "Disiplin", "Genel Skor"]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=[ref_row[c] for c in radar_cats],
                theta=radar_labels,
                fill="toself",
                name=ref_row["Player"]
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=[comp_row[c] for c in radar_cats],
                theta=radar_labels,
                fill="toself",
                name=f"{comp_row['Player']} (Benzerlik: {comp_row['Similarity_Score']})"
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                template="plotly_dark",
                title="Profil Karşılaştırması (rol içi 0-100)",
                legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5),
                margin=dict(l=60, r=60, t=60, b=40),
            )
            st.plotly_chart(fig_radar)

with tab3:
    st.subheader("🧠 Doğrusal Programlama (MILP) ile Kısıtlı Optimum İlk 11")

    o1, o2, o3 = st.columns(3)
    with o1:
        formation = st.selectbox("Taktik Diziliş", ["4-3-3", "4-2-3-1", "3-5-2", "3-4-3", "4-4-2"])
    with o2:
        max_club = st.slider("Kulüp Başına Maksimum Oyuncu", 1, 5, 2)
    with o3:
        max_avg_age = st.slider("Kadro Maksimum Yaş Ortalaması", 20.0, 32.0, 26.5, 0.5)
    o4, o5 = st.columns(2)
    with o4:
        exclude_giants = st.checkbox("Dev Kulüpleri Dışla (Fırsat 11'i)", value=False)
    with o5:
        allow_oop = st.checkbox(
            "Mevki dışı oyunculara izin ver",
            value=True,
            help="Açıkken bir oyuncu doğal rolüne yakın bir rolde de oynatılabilir "
                 "(ör. sol bek sol kanat bekinde, 10 numara kanatta). Skoru rol uygunluk "
                 "katsayısıyla (0.80–0.95) çarpılır.",
        )
    st.caption(
        "Roller Transfermarkt alt mevkilerinden gelir (stoper, sol bek, ön libero, sağ kanat...). "
        "Alt mevkisi bilinmeyen oyuncular FBref ana mevkisine göre, skoru %10 indirimli olarak değerlendirilir."
    )

    budget_eur = None
    if has_values:
        b1, b2 = st.columns([1, 3])
        with b1:
            use_budget = st.checkbox("💶 Bütçe kısıtı", value=True)
        with b2:
            budget_m = st.slider(
                f"Toplam Transfer Bütçesi (milyon €, {cost_label.lower()})",
                min_value=10, max_value=1500, value=250, step=10,
                disabled=not use_budget,
            )
        if use_budget:
            budget_eur = budget_m * 1e6
    else:
        st.info(
            "Bütçe kısıtı için `data/market_values.csv` gerekli. "
            "Oluşturmak için: `python scripts/build_market_values.py`"
        )

    giant_clubs = [
        "Barcelona", "Real Madrid", "Atlético Madrid", "Manchester City",
        "Arsenal", "Liverpool", "Chelsea", "Paris SG", "Bayern Munich", "Inter", "Juventus"
    ] if exclude_giants else []

    # Kullanıcı tercihleri: kesin oynasın / kullanma
    pick_pool = df[df["League"].isin(selected_leagues)].sort_values("OptiScout_Score", ascending=False)
    pick_pool = pick_pool.drop_duplicates("Player_ID")
    pid_to_label = dict(zip(pick_pool["Player_ID"], pick_pool["Player"] + " (" + pick_pool["Squad"] + ")"))
    l1, l2 = st.columns(2)
    with l1:
        locked_ids = st.multiselect(
            "🔒 Kesin oynasın", options=list(pid_to_label), format_func=lambda p: pid_to_label[p],
            max_selections=11, key="xi_locked",
            help="Seçilen oyuncular ilk 11'de mutlaka yer alır (kulüp ve yaş filtrelerinden bağımsız). "
                 "Model kalan yerleri ve rolleri bu oyunculara göre en iyi şekilde doldurur.",
        )
    with l2:
        banned_ids = st.multiselect(
            "🚫 Kullanma", options=[p for p in pid_to_label if p not in locked_ids],
            format_func=lambda p: pid_to_label[p], key="xi_banned",
            help="Seçilen oyuncular havuzdan çıkarılır (ör. sakat, cezalı ya da transferi gerçekçi değil).",
        )

    result = cached_optimize(
        data_key,
        score_mix,
        tuple(selected_leagues),
        tuple(giant_clubs),
        formation=formation,
        max_players_per_club=max_club,
        max_avg_age=max_avg_age,
        allow_out_of_position=allow_oop,
        budget_eur=budget_eur,
        cost_column=cost_col,
        locked_ids=tuple(locked_ids),
        banned_ids=tuple(banned_ids),
    )

    if result["status"] == "Optimal":
        xi_df = result["squad"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Çözüm Durumu (HiGHS MILP Solver)", "OPTİMAL (MILP)")
        m2.metric(
            "İlk 11 Rol Uyumlu Ortalama Skor",
            f"{result['avg_effective_score']} / 100",
            help="OptiScout skoru × rol uygunluk katsayısı. Modelin maksimize ettiği değer. "
                 f"Ham ortalama: {result['avg_score']}",
        )
        m3.metric("İlk 11 Yaş Ortalaması", f"{result['avg_age']} Yaş")
        spent_eur = result.get("total_cost_eur") if budget_eur else result.get("total_value_eur")
        if spent_eur is not None:
            spent_m = spent_eur / 1e6
            m4.metric(
                f"İlk 11 Toplam {cost_label if budget_eur else 'Piyasa Değeri'}",
                fmt_value(spent_m),
                delta=f"{fmt_value(budget_eur / 1e6 - spent_m)} bütçe kaldı" if budget_eur else None,
                delta_color="off",
            )
        if budget_eur and result.get("excluded_no_value"):
            st.caption(
                f"Piyasa değeri bulunamayan {result['excluded_no_value']} oyuncu, "
                "maliyeti bilinmediği için bütçeli çözümde havuz dışı bırakıldı."
            )

        col_pitch, col_xi_table = st.columns([11, 9])
        with col_pitch:
            st.plotly_chart(draw_tactical_pitch(xi_df, has_values))
            if xi_df["Out_Of_Position"].any():
                st.caption("* Doğal rolü dışında oynatılan oyuncu (skoru uygunluk katsayısıyla indirimli). "
                           "Mevkisi yanlış görünen oyuncuyu `data/position_overrides.csv` ile düzeltebilirsin.")
        with col_xi_table:
            show_table(
                xi_df[["Assigned_Role", "Player", "Squad", "OptiScout_Score"]
                      + ([cost_m_col] + (["Contract_Label", "Contract_Source"] if use_contracts else [])
                         if has_values else [])],
                hide_index=True,
                height=(len(xi_df) + 1) * 35 + 3,
            )
    elif result.get("lock_issue") and not result.get("diagnosis", {}).get("reason") == "budget":
        st.error(f"Uygun bir 11 bulunamadı: {result['lock_issue']}. Kilitleri azaltın ya da kısıtları esnetin.")
    else:
        st.error("Seçilen kısıtlarla uygun bir 11 bulunamadı. "
                 + result.get("diagnosis", {}).get("message", "Bütçe, yaş veya kulüp sınırını esnetin."))
        if budget_eur and result.get("excluded_no_value"):
            st.caption(f"Piyasa değeri bulunamayan {result['excluded_no_value']} oyuncu bütçeli çözüme dahil edilemedi.")

    if has_values:
        st.markdown("---")
        st.subheader("📈 Bütçe - Performans Eğrisi")
        st.caption(
            "Aynı kısıtlarla model farklı bütçeler için yeniden çözülür. Eğrinin düzleştiği "
            "nokta, ek harcamanın kadroyu artık anlamlı iyileştirmediği bütçedir."
        )
        if st.button("Eğriyi hesapla"):
            budgets = [b * 1e6 for b in (10, 25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1000, 1500)]
            common = dict(formation=formation, max_players_per_club=max_club,
                          max_avg_age=max_avg_age, allow_out_of_position=allow_oop,
                          locked_ids=tuple(locked_ids), banned_ids=tuple(banned_ids))
            curves = [("Piyasa değeri ile", "Market_Value_EUR")]
            if use_contracts:
                curves.append(("Sözleşme durumu dahil", "Est_Fee_EUR"))
            parts = []
            for name, col in curves:
                fr = cached_frontier(data_key, score_mix, tuple(selected_leagues), tuple(giant_clubs), tuple(budgets),
                                     cost_column=col, **common)
                parts.append(fr.assign(Maliyet=name))
            frontier = pd.concat(parts, ignore_index=True)
            ok = frontier[frontier["Status"] == "Optimal"]
            if ok.empty:
                st.warning("Bu kısıtlarla hiçbir bütçe seviyesinde çözüm bulunamadı.")
            else:
                fig_frontier = px.line(
                    ok, x="Budget_M", y="Avg_Score", color="Maliyet", markers=True,
                    hover_data={"Spent_M": ":.0f", "Maliyet": False},
                    labels={"Budget_M": "Bütçe (milyon €)", "Avg_Score": "Rol Uyumlu Ortalama Skor",
                            "Spent_M": "Harcanan (milyon €)", "Maliyet": "Maliyet hesabı"},
                    color_discrete_map={"Piyasa değeri ile": "#64748b", "Sözleşme durumu dahil": "#facc15"},
                    template="plotly_dark", height=420, log_x=True,
                )
                fig_frontier.update_layout(legend=dict(orientation="h", y=1.08, x=0))
                st.plotly_chart(fig_frontier)
                if use_contracts:
                    st.caption(
                        "Sözleşmesi biten oyuncuları hesaba katmak en çok küçük bütçelerde fark yaratır: "
                        "aynı parayla belirgin şekilde daha iyi bir kadro kurulabilir."
                    )

with tab4:
    st.subheader("🏟️ Kulüp Boşluk Analizi & Transfer Planı")
    st.markdown(
        "Seçilen kulübün **mevcut oyuncularıyla kurabileceği en iyi 11** bulunur, en zayıf "
        "mevkiler (boşluklar) belirlenir ve bütçe içinde **hangi transferlerin takımı en çok "
        "iyileştireceği** MILP ile hesaplanır. Kulübün kendi oyuncuları maliyetsiz, dış oyuncular "
        "tahmini transfer bedelleriyle modele girer; kimin alınacağına ve kimin yedeğe düşeceğine model "
        "karar verir. Kararlar kenar çubuğundaki form ağırlığına göre güncel form ile oyuncunun kalıcı "
        "kalitesini birlikte dikkate alır."
    )

    if not has_values:
        st.info(
            "Transfer planı için piyasa değerleri gerekli (`data/market_values.csv`). "
            "Oluşturmak için: `python scripts/build_market_values.py`"
        )
    else:
        clubs = sorted(df["Squad"].unique().tolist())
        p1, p2, p3 = st.columns([2, 1, 1])
        with p1:
            club = st.selectbox(
                "Kulüp", clubs,
                index=clubs.index("Tottenham") if "Tottenham" in clubs else 0,
            )
        with p2:
            plan_formation = st.selectbox(
                "Diziliş", list(SquadOptimizer.FORMATIONS), key="plan_formation"
            )
        with p3:
            max_signings = st.slider("Maksimum Transfer Sayısı", 1, 5, 2)
        q1, q2 = st.columns([3, 1])
        with q1:
            plan_budget_m = st.slider("Transfer Bütçesi (milyon €)", 0, 300, 50, 5)
        with q2:
            max_signing_age = st.slider("Transferlerde Maks. Yaş", 18, 36, 28)
        _roles = list(SquadOptimizer.FORMATIONS[plan_formation])
        priority_roles = st.multiselect(
            "🎯 Mutlaka takviye edilecek mevkiler",
            options=_roles,
            format_func=lambda r: f"{h2h.ROLE_TR.get(r, r)} ({r})",
            help="Seçtiğin her mevkiye model mutlaka dışarıdan bir oyuncu alır (ör. taraftarın 'sol kanat, "
                 "sağ bek, forvet ve 8 numara şart' dediği durum). Transfer sayısı en az seçilen mevki "
                 "sayısı kadar olur; bütçe yetmezse plan bulunamaz, bütçeyi artır ya da mevki azalt. "
                 "8 numara için Merkez orta saha (CM) seç.",
        )
        if len(priority_roles) > max_signings:
            st.caption(f"Transfer sayısı {len(priority_roles)}'e çıkarıldı (seçilen mevki sayısı).")
        _own = cached_own_squad(data_key, score_mix, club)
        _own_names = dict(zip(_own["Player_ID"], _own["Player"] + " (" + _own["Min"].astype(int).astype(str) + " dk)"))
        unavailable_ids = st.multiselect(
            "🚑 Kadroda sayılmayacak oyuncular (sakat / ayrıldı)",
            options=list(_own_names),
            format_func=lambda pid: _own_names[pid],
            help="Veri, sakatlıkları ve sezon ortasında ayrılan oyuncuları her zaman bilemez. Burada seçtiğin "
                 "oyuncular mevcut 11'e ve transfer sonrası 11'e alınmaz; o mevki transfer ihtiyacı olarak görünür. "
                 "Süre filtresinin altında kalıp yine de kadroda sayılan oyuncular, kulübün en çok oynayanının "
                 f"dakikasının en az %{int(SquadOptimizer.OWN_SQUAD_MIN_SHARE * 100)}'i kadar oynamış olanlardır.",
        )
        r1, r2, r3 = st.columns([1, 2, 2])
        with r1:
            realistic = st.checkbox(
                "🧭 Gerçekçi hedefler",
                value=True,
                help="Kulüp katsayısı = kadronun toplam piyasa değeri. Bir oyuncu, kulübünün değerinin "
                     "belirlenen oranından daha düşük değerli bir kulübe aday gösterilmez (31 yaş ve üstü "
                     f"için eşik en fazla %{int(SquadOptimizer.VETERAN_STEP_DOWN * 100)}). Oyuncunun değeri ve "
                     "bonservisi kulübün kadro değerinin sağdaki oranını geçemez. Kadro değeri alıcının "
                     f"{SquadOptimizer.STAR_GAP:g} katı olan bir kulübün kilit oyuncusu (31 yaş altı) da aday olmaz.",
            )
        with r2:
            step_down_pct = st.slider(
                "Kulüp seviyesi toleransı (%)", 10, 100, int(SquadOptimizer.STEP_DOWN * 100), 5,
                disabled=not realistic,
                help="%50: bir oyuncu, en az mevcut kulübünün yarısı kadar değerli bir kulübe gider. "
                     "Düşürdükçe daha büyük kulüplerden oyuncu almak mümkün olur.",
            )
        with r3:
            max_share_pct = st.slider(
                "En pahalı transfer (kadro değerinin %)", 5, 30, int(SquadOptimizer.MAX_VALUE_SHARE * 100), 1,
                disabled=not realistic,
                help="Bir oyuncunun piyasa değeri ve tahmini bonservisi kulübün toplam kadro değerinin bu "
                     "oranını geçemez. Kulüplerin rekor transferleri genelde kadro değerinin %8-12'si "
                     "civarındadır (~€260M kadro için en fazla ~€30M).",
            )
        s1, s2 = st.columns([1, 3])
        with s1:
            allow_sales = st.checkbox(
                "💸 Oyuncu satışına izin ver",
                value=False,
                help="Model kulübün oyuncularını satıp gelirini bütçeye ekleyebilir. Bir oyuncu "
                     "yalnızca satışı daha iyi bir transferi finanse ediyorsa satılır.",
            )
        with s2:
            max_sales = st.slider("Maksimum Satış", 1, 4, 2, disabled=not allow_sales)

        protected_ids = None
        if allow_sales:
            own = df[df["Squad"] == club].sort_values("Min%", ascending=False)
            id_to_name = dict(zip(own["Player_ID"], own["Player"] + " (%" + own["Min%"].round(0).astype(int).astype(str) + " dk)"))
            protected_ids = st.multiselect(
                "🔒 Satışa kapalı oyuncular",
                options=list(id_to_name),
                default=own.loc[own["Key_Player"], "Player_ID"].tolist(),
                format_func=lambda pid: id_to_name[pid],
                help="Varsayılan olarak kulübün kilit oyuncuları (takım dakikalarının ≥ %65'ini oynayanlar) "
                     "korunur. Satmak istemediğiniz başka oyuncuları ekleyin ya da satılabilir olanları çıkarın: "
                     "model öneri yapar, karar sizindir.",
            )

        plan = cached_transfer_plan(
            data_key,
            score_mix,
            tuple(selected_leagues),
            club,
            protected_ids=tuple(protected_ids) if protected_ids is not None else None,
            formation=plan_formation,
            budget_eur=plan_budget_m * 1e6,
            cost_column=cost_col,
            max_signings=max_signings,
            max_signing_age=max_signing_age,
            allow_sales=allow_sales,
            max_sales=max_sales,
            realistic=realistic,
            step_down=step_down_pct / 100.0,
            max_value_share=max_share_pct / 100.0,
            style_weight=team_style_weight,
            priority_roles=tuple(priority_roles),
            unavailable_ids=tuple(unavailable_ids),
        )
        _low = plan.get("own_low_minutes", 0)
        st.caption(
            f"{club} kadrosu **{plan['own_players']} oyuncudan** oluşur"
            + (f"; bunların {_low}'i süre filtresinin (≥ {min_mins} dk) altında ama kadroda sayılır "
               "(kulübün en çok oynayanının dakikasının en az "
               f"%{int(SquadOptimizer.OWN_SQUAD_MIN_SHARE * 100)}'i kadar oynamış olmak şartıyla; az veriyle "
               "skorları ortalamaya yakındır)"
               if _low else "")
            + ". Transfer hedefleri seçili liglerden ve süre filtresini geçen oyunculardan aranır; "
            "aynı kulüpten en fazla 1 oyuncu alınır."
        )
        if plan.get("excluded_no_value"):
            st.caption(f"ℹ️ Seçili liglerde piyasa değeri bilinmeyen {plan['excluded_no_value']} oyuncu, "
                       "maliyeti hesaplanamadığı için transfer adayı yapılamadı.")
        if realistic and plan.get("excluded_unrealistic", 0) > 0 and np.isfinite(plan.get("club_value_eur", np.nan)):
            st.caption(
                f"🧭 {club} kadro değeri: **{fmt_value(plan['club_value_eur'] / 1e6)}**. "
                f"Kulübün seviyesine göre gelmesi beklenmeyen **{plan['excluded_unrealistic']} oyuncu** "
                "aday listesinden çıkarıldı."
            )

        base, after = plan["baseline"], plan["plan"]
        if base["status"] != "Optimal":
            st.error(
                f"{club} için bu dizilişte 11 kurulamadı (ör. süre filtresini geçen kaleci yok). "
                "Süre filtresini düşürmeyi deneyin."
            )
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Mevcut 11 (rol uyumlu skor)", f"{base['avg_effective_score']}")
            if after["status"] == "Optimal":
                k2.metric(
                    "Transfer Sonrası 11",
                    f"{after['avg_effective_score']}",
                    delta=f"{after['avg_effective_score'] - base['avg_effective_score']:+.1f}",
                )
                revenue_m = plan["sale_revenue_eur"] / 1e6
                net_m = plan["spent_eur"] / 1e6 - revenue_m
                k3.metric(
                    "Harcanan" + (" (net)" if revenue_m > 0 else ""),
                    fmt_value(net_m if revenue_m > 0 else plan["spent_eur"] / 1e6),
                    delta=(f"alım {fmt_value(plan['spent_eur'] / 1e6)} − satış {fmt_value(revenue_m)}"
                           if revenue_m > 0 else f"{fmt_value(plan_budget_m - plan['spent_eur'] / 1e6)} kaldı"),
                    delta_color="off",
                )
                k4.metric("Transfer", f"{len(plan['signings'])} / {max(max_signings, len(priority_roles))}")
            else:
                k2.metric("Transfer Sonrası 11", "—")
                st.warning("Transfer planı bulunamadı. "
                           + after.get("diagnosis", {}).get("message", "Bütçeyi ya da kısıtları gevşetin."))

            pc1, pc2 = st.columns(2)
            with pc1:
                st.plotly_chart(draw_tactical_pitch(base["squad"], True, f"Mevcut 11 · {club}", home_club=club, narrow=True))
            with pc2:
                if after["status"] == "Optimal":
                    st.plotly_chart(draw_tactical_pitch(after["squad"], True, "Transfer Sonrası 11 (★ = yeni)", home_club=club,
                                                        narrow=True))

            deltas = plan.get("deltas", pd.DataFrame())
            if after["status"] == "Optimal" and not deltas.empty and deltas["Changed"].any():
                st.markdown("**📊 İyileşme nereden geliyor?**")
                changed = deltas[deltas["Changed"]]
                step_labels = [
                    f"{r.Role}: {'★ ' if r.New_Signing else ''}{r.After_Player}" for r in changed.itertuples()
                ]
                start = base["avg_effective_score"]
                end = after["avg_effective_score"]
                steps = (changed["Delta"] / 11.0).tolist()
                fig_delta = go.Figure(go.Waterfall(
                    x=["Mevcut 11"] + step_labels + ["Transfer Sonrası 11"],
                    measure=["absolute"] + ["relative"] * len(steps) + ["total"],
                    y=[start] + steps + [0],
                    text=[f"{start:.1f}"] + [f"{v:+.1f}" for v in steps] + [f"{end:.1f}"],
                    textposition="outside",
                    customdata=[""] + [
                        f"{r.Before_Player} ({r.Before_Score:.1f}) → {r.After_Player} ({r.After_Score:.1f})"
                        f"<br>Mevkide {r.Delta:+.1f} puan → ortalamaya {r.Delta / 11:+.1f}"
                        for r in changed.itertuples()
                    ] + [""],
                    hovertemplate="%{x}<br>%{customdata}<extra></extra>",
                    increasing={"marker": {"color": "#22c55e"}},
                    decreasing={"marker": {"color": "#ef4444"}},
                    totals={"marker": {"color": "#3b82f6"}},
                    connector={"line": {"color": "#64748b"}},
                ))
                lo = min(start, end, start + min(0.0, float(np.cumsum(steps).min())))
                hi = max(start, end, start + float(np.cumsum(steps).max()))
                fig_delta.update_layout(
                    template="plotly_dark", height=380, showlegend=False,
                    yaxis=dict(title="İlk 11 rol uyumlu ortalama skor", range=[lo - 4, hi + 4]),
                    margin=dict(l=40, r=20, t=20, b=40),
                )
                st.plotly_chart(fig_delta)
                st.caption(
                    "Her çubuk bir mevkideki değişimin ilk 11 ortalamasına katkısıdır (mevkideki fark ÷ 11). "
                    "★ yeni transfer; yıldızsız çubuklar kadro içi yer değişikliğidir (ör. bir oyuncunun "
                    "başka bir role kayması). Kırmızı çubuk, o mevkide oyuncunun başka bir role "
                    "kaydırılması nedeniyle yaşanan küçük kayıptır; toplamda plan yine daha iyidir."
                )

            if base["squad"]["Role_Fit"].le(0.5).any():
                st.caption(
                    "Mevcut 11'de skoru yarıya indirilmiş oyuncular, kadroda o rol için doğal "
                    "oyuncu olmadığı için zorunlu olarak yerleştirilmiştir (rol uygunluğu 0.5)."
                )

            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**🔻 En zayıf mevkiler (boşluklar)**")
                show_table(
                    plan["gaps"][["Assigned_Role", "Player", "TM_Sub_Position", "Role_Fit",
                                  "Effective_Score"]],
                    hide_index=True,
                )
            with g2:
                st.markdown("**✍️ Önerilen transferler**")
                if plan["signings"].empty:
                    st.write("Bu bütçeyle mevcut 11'i iyileştiren bir transfer bulunamadı.")
                else:
                    sg = plan["signings"].assign(Team_Style_Fit=(plan["signings"].get("Team_Style_Fit") * 100).round(0))
                    show_table(
                        sg[["Assigned_Role", "Player", "Squad"]
                           + (["Importance_Label", "Contract_Label", "Contract_Source", "Est_Fee_M"] if use_contracts else ["Market_Value_M"])
                           + ["Effective_Score"] + (["Team_Style_Fit"] if team_style_weight else [])],
                        hide_index=True,
                    )
                if not plan["sold"].empty:
                    st.markdown("**💸 Satılanlar** (gelir bütçeye eklendi)")
                    sold = plan["sold"].assign(Sale_Value_M=(plan["sold"]["Sale_Value_EUR"] / 1e6).round(1))
                    show_table(sold[["Player", "TM_Sub_Position", "Importance_Label", "Age", "Sale_Value_M"]], hide_index=True)
                if not plan["dropped"].empty:
                    st.markdown("**↘️ İlk 11'den çıkanlar**")
                    show_table(
                        plan["dropped"][["Assigned_Role", "Player", "Effective_Score"]],
                        hide_index=True,
                    )

            if team_style().available and team_style().profile(club).size:
                with st.expander(f"🎨 {club} oyun stili ve stile en yakın takımlar"):
                    ts = team_style()
                    prof = ts.profile(club)
                    labels = {f: lab for f, (lab, _) in TEAM_STYLE_FEATURES.items()}
                    zrow = pd.DataFrame({
                        "Özellik": [labels[f] for f in labels],
                        "Değer": [prof[f] for f in labels],
                        "Lig içi z": [prof[f"z_{f}"] for f in labels],
                    })
                    s1, s2 = st.columns([2, 3])
                    with s1:
                        st.dataframe(zrow, hide_index=True, width="stretch", column_config={
                            "Değer": st.column_config.NumberColumn(format="%.2f"),
                            "Lig içi z": st.column_config.NumberColumn(format="%+.1f")})
                    with s2:
                        tw = ts.twins(club, 12)
                        tw = tw.assign(Uyum=(tw["Style_Fit"] * 100).round(0),
                                       Lig=tw["League_Folder"].map(lambda f: LEAGUE_FOLDER_NAMES.get(f, f)))
                        st.dataframe(tw[["Squad", "Lig", "Poss", "xG_Share", "Uyum"]].rename(
                            columns={"Squad": "Takım", "Poss": "Topa sahip olma %", "xG_Share": "xG payı"}),
                            hide_index=True, width="stretch", column_config={
                                "xG payı": st.column_config.NumberColumn(format="%.2f")})
                    st.caption(
                        "Profil, takımın kendi ligine göre konumudur (z: lig ortalamasından kaç standart sapma). "
                        "Böylece ligindeki rakipleri kapanıp savunma yapan, topa sahip olan takımlar ligin "
                        "seviyesinden bağımsız olarak eşleşir. Uyum 0-100; kaynak FotMob takım istatistikleri."
                        + (" Kenar çubuğundaki takım stili ağırlığı açıkken bu takımlardan gelen adaylar "
                           "transfer planında hafifçe öne çıkar." if team_style_weight else "")
                    )

            st.markdown("**🔎 Boşluk başına alternatif adaylar** (bütçeye sığan, mevcut oyuncudan daha iyi)")
            for key, cand in plan["candidates"].items():
                role, row_key = key.split("|", 1)
                current = plan["gaps"][plan["gaps"]["Row_Key"] == row_key].iloc[0]
                with st.expander(
                    f"{role} · şu an: {current['Player']} ({current['Effective_Score']})"
                ):
                    if cand.empty:
                        st.write("Bütçeye sığan daha iyi bir aday yok.")
                    else:
                        cv = cand.assign(Team_Style_Fit=(cand.get("Team_Style_Fit") * 100).round(0))
                        show_table(
                            cv[["Player", "Squad", "League", "Age", "TM_Sub_Position", "Market_Value_M"]
                               + (["Contract_Label", "Contract_Source", "Est_Fee_M"] if use_contracts else [])
                               + ["Effective_Score", "Improvement"] + (["Team_Style_Fit"] if team_style_weight else [])],
                            hide_index=True,
                        )

            st.caption(
                "Varsayımlar: Maaşlar modele dahil değildir. "
                + ("Satış kararlarında model yalnızca ilk 11'in gücüne bakar; kadro derinliği ve oyuncunun "
                   "varlık değeri hesaba katılmaz, bu yüzden satış sayısını sınırlı tutun. " if allow_sales else "")
                + "Maliyet olarak "
                + ("sözleşme durumuna göre tahmini bedel (2027 yazında bedelsiz: değerin %15'i, son yılı: %60'ı, "
                   "veri tarihinden sonra kulüp değiştiren: en az ×1.2) "
                   if use_contracts else "Transfermarkt piyasa değeri ")
                + "kullanılır; gerçek bonservis bedeli farklı olabilir."
            )

with tab5:
    st.subheader("💎 Fırsat Oyuncular: Performansına Göre Ucuz Kalanlar")
    st.markdown(
        "Bir regresyon modeli, oyuncunun **performansından, yaşından, ligi ve rolünden** "
        "piyasa değerinin ne olması gerektiğini tahmin eder. Rolünde üst dilimde oynayan ama "
        "gerçek piyasa değeri tahminin çok altında kalan oyuncular **fırsat** olarak listelenir. "
        "Her oyuncunun tahmini, o oyuncuyu eğitimde hiç görmemiş bir modelden gelir "
        "(oyuncuya göre gruplu 5 katlı çapraz doğrulama: sezon içinde kulüp değiştiren oyuncunun iki "
        "kaydı da aynı gruptadır); böylece model ezberlediği değeri geri vermez."
    )

    if not has_values:
        st.info("Değer modeli için piyasa değerleri gerekli (`data/market_values.csv`).")
    else:
        vm = cached_value_model(data_key)
        mt = vm.metrics
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Açıklanan Varyans (R², çapraz doğrulama)", f"{mt['r2']:.2f}",
                  help="R² piyasa değerinin logaritması üzerinden hesaplanır (değerler €0.5M-€200M arası çok "
                       "çarpık olduğundan). Euro cinsinden doğruluğu değil, sıralamayı ne kadar yakaladığını gösterir.")
        v2.metric("Medyan Tahmin Hatası", f"%{mt['median_pct_error'] * 100:.0f}",
                  help="Tahminlerin yarısı gerçek değerden en fazla bu kadar sapar, diğer yarısı daha fazla. "
                       "Bir güven aralığı değildir: tek bir oyuncunun tahmini bundan çok daha fazla şaşabilir. "
                       "Bu yüzden fırsat katsayısı tek başına transfer kararı için yeterli değildir.")
        v3.metric("Eğitim Örneği", f"{mt['n_train']} oyuncu")
        v4.metric("Kulüp Gücü Eklenince R²", f"{mt['r2_with_club']:.2f}",
                  help="Takım arkadaşlarının ortalama değeri eklendiğinde (oyuncunun kendisi hariç).")

        st.info(
            f"**Bulgu:** Yalnızca yaş, lig ve rol bilgisi değerin R² = {mt['r2_context_only']:.2f} kadarını "
            f"açıklıyor; bu sezonun performansı bunu sadece {mt['r2']:.2f}'ye çıkarıyor. Kulüp gücü eklenince "
            f"{mt['r2_with_club']:.2f}'ye fırlıyor. Yani piyasa, sahadaki güncel performanstan çok kulübü ve "
            "itibarı fiyatlıyor; fırsatlar tam bu boşlukta. Kulüp gücü fırsat modeline bilerek konmadı: "
            "konsaydı model \"küçük kulüpteki iyi oyuncu ucuzdur\" diye öğrenip aranan oyuncuları ıskalardı."
        )

        f1, f2, f3, f4, f5 = st.columns([3, 2, 2, 2, 2])
        with f1:
            role_codes = [g for g in ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]
                          if g in set(vm.predictions["Score_Group"])]
            opp_roles = st.multiselect("Rol", role_codes, format_func=lambda g: ROLE_GROUP_LABELS[g],
                                       placeholder="Tüm roller")
        with f2:
            opp_max_age = st.slider("Maksimum Yaş", 17, 36, 27, key="opp_age")
        with f3:
            opp_min_value = st.slider("Min. Piyasa Değeri (milyon €)", 0.5, 20.0, 1.0, 0.5,
                                      help="Çok düşük değerler (€0.2M gibi) çoğu zaman eski veya güvenilmez kayıttır.")
        with f4:
            perf_label = st.selectbox("Performans Eşiği", ["Rolünde en iyi %10", "Rolünde en iyi %25",
                                                           "Rolünde en iyi %50"], index=1)
        with f5:
            only_expiring = st.checkbox(
                "Sözleşmesi 2028'e kadar bitenler",
                help="Yalnızca önümüzdeki yaz bedelsiz olacak ya da son yılına girecek oyuncular: "
                     "bunlar tahminen çok daha ucuza alınabilir.",
            )
        quantile = {"Rolünde en iyi %10": 0.9, "Rolünde en iyi %25": 0.75, "Rolünde en iyi %50": 0.5}[perf_label]

        opp = vm.opportunities(
            min_value_eur=opp_min_value * 1e6,
            min_minutes=450,
            performance_quantile=quantile,
            max_age=opp_max_age,
            roles=opp_roles or None,
            leagues=list(selected_leagues),
            contract_statuses=["free", "last_year"] if only_expiring else None,
            top_n=25,
        )

        st.markdown(f"**{len(opp)} fırsat oyuncu** (en az 450 dakika; fırsat katsayısı = tahmini değer / gerçek değer)")
        if opp.empty:
            st.write("Bu filtrelerle fırsat oyuncu bulunamadı.")
        else:
            show_table(opp[["Player", "Squad", "Score_Group", "Age", "OptiScout_Score",
                            "Market_Value_M", "Pred_Value_M", "Value_Ratio", "Contract_Label",
                            "Contract_Source", "Est_Fee_M"]])

        ch1, ch2 = st.columns([3, 2])
        with ch1:
            pr = vm.predictions.copy()
            pr["Durum"] = np.where(pr["Row_Key"].isin(opp["Row_Key"]), "Fırsat", "Diğer")
            pr["Rol"] = pr["Score_Group"].map(lambda g: ROLE_GROUP_LABELS.get(g, g))
            fig_val = px.scatter(
                pr.sort_values("Durum", ascending=False),
                x="Market_Value_M", y="Pred_Value_M", color="Durum",
                color_discrete_map={"Fırsat": "#facc15", "Diğer": "#475569"},
                hover_name="Player",
                hover_data={"Squad": True, "Rol": True, "Age": True, "OptiScout_Score": True,
                            "Market_Value_M": ":.1f", "Pred_Value_M": ":.1f", "Durum": False},
                log_x=True, log_y=True, template="plotly_dark", height=460,
                labels={**COLUMN_LABELS,
                        "Market_Value_M": "Gerçek piyasa değeri (milyon €, log)",
                        "Pred_Value_M": "Tahmini değer (milyon €, log)"},
                title="Gerçek vs Tahmini Değer (çizginin üstü: performansına göre ucuz)",
            )
            lo = float(min(pr["Market_Value_M"].min(), pr["Pred_Value_M"].min()))
            hi = float(max(pr["Market_Value_M"].max(), pr["Pred_Value_M"].max()))
            fig_val.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Tahmin = Gerçek",
                                         line=dict(color="gray", dash="dash")))
            st.plotly_chart(fig_val)
        with ch2:
            eff = vm.effects.copy().sort_values("Etki_%")
            eff["Yön"] = np.where(eff["Etki_%"] >= 0, "Artırır", "Azaltır")
            eff["Etiket"] = eff["Etki_%"].map(lambda v: f"{v:+.0f}%")
            fig_eff = px.bar(
                eff, x="Etki_%", y="Etken", orientation="h", color="Yön", text="Etiket",
                color_discrete_map={"Artırır": "#10b981", "Azaltır": "#ef4444"},
                template="plotly_dark", height=460, title="Değeri Ne Belirliyor? (diğer her şey sabitken)",
                labels={"Etki_%": "Piyasa değerine etkisi (%)", "Etken": ""},
            )
            fig_eff.update_traces(textposition="outside", cliponaxis=False)
            fig_eff.update_layout(showlegend=False, margin=dict(r=40))
            # Dış etiketler için iki yanda boşluk: negatif etiketler eksen yazılarıyla çakışmasın
            fig_eff.update_xaxes(range=[min(eff["Etki_%"].min(), 0) - 30, max(eff["Etki_%"].max(), 0) + 30])
            st.plotly_chart(fig_eff)

        max_mp = int(pd.to_numeric(df.get("MP"), errors="coerce").max()) if "MP" in df.columns else None
        st.caption(
            "Sınırlamalar: Değer modeli bu sezonun şu ana kadarki performansını görür"
            + (f" (en çok {max_mp} maç)" if max_mp else "")
            + ". Sözleşme bitiş tarihi ve güncel piyasa değeri tablolarda gösterilir ama model bunları "
            "girdi olarak kullanmaz; sakatlık geçmişi, potansiyel ve itibar ise hiç yoktur. Bu yüzden liste "
            "bir karar değil, scout'ların daha yakından izlemesi gereken oyuncular için bir ön elemedir."
        )

with tab6:
    st.subheader("⚔️ Kafa Kafaya: Mevkidaş Eşleşmeler ve Oyuncu Karşılaştırması")
    st.markdown(
        "İki takımın kendi kadrolarıyla kurabilecekleri en iyi 11'leri mevki mevki eşleştirin ya da iki "
        "oyuncuyu skor, alt skor ve rolüne uygun istatistiklerle karşılaştırın. Sonucu sosyal medyada "
        "paylaşılabilir bir PNG kartı olarak indirebilirsiniz."
    )
    _v = load_data_versions()
    _sl = _v.get("leagues", {}).get("super_lig")
    card_footer = ("Veri: FBref · Big-5 " + _v.get("big5_updated", "—")
                   + (f", Süper Lig {_sl}" if _sl else "") + " · OptiScout form skoru: rol içi 0–100")

    h2h_mode = st.radio("Karşılaştırma", ["Takım vs takım", "Oyuncu vs oyuncu"], horizontal=True, key="h2h_mode")

    if h2h_mode == "Takım vs takım":
        clubs = sorted(filtered_df["Squad"].unique())
        def _idx(name, fallback):
            return clubs.index(name) if name in clubs else min(fallback, len(clubs) - 1)
        t1, t2, t3 = st.columns([2, 2, 1])
        club_a = t1.selectbox("Takım A", clubs, index=_idx("Galatasaray", 0), key="h2h_club_a")
        club_b = t2.selectbox("Takım B", clubs, index=_idx("Fenerbahçe", 1), key="h2h_club_b")
        h2h_formation = t3.selectbox("Diziliş", list(SquadOptimizer.FORMATIONS), key="h2h_formation")
        if club_a == club_b:
            st.info("İki farklı takım seçin.")
        else:
            xa = cached_club_xi(data_key, score_mix, club_a, h2h_formation)
            xb = cached_club_xi(data_key, score_mix, club_b, h2h_formation)
            if xa["status"] != "Optimal" or xb["status"] != "Optimal":
                st.warning("Takımlardan biri için 11 kurulamadı. Kenar çubuğundaki minimum süre filtresini düşürün.")
            else:
                m = h2h.team_matchups(xa["squad"], xb["squad"])
                sm = h2h.matchup_summary(m)
                k1, k2, k3 = st.columns(3)
                k1.metric(f"{club_a} kazandığı eşleşme", sm["a_wins"])
                k2.metric(f"{club_b} kazandığı eşleşme", sm["b_wins"])
                k3.metric("Ortalama skor farkı", f"{sm['b_avg'] - sm['a_avg']:+.1f}",
                          help=f"{club_b} ortalaması − {club_a} ortalaması (rol uyumlu skor).")
                big = sm["biggest"]
                if big is not None:
                    winner = big["B_Player"] if big["Diff"] > 0 else big["A_Player"]
                    st.caption(f"En büyük fark {big['Role_TR'].lower()} mevkisinde: **{winner}** "
                               f"({abs(big['Diff']):.1f} puan).")
                view = m.rename(columns={"Role_TR": "Mevki", "A_Player": f"{club_a}", "A_Score": "Skor A",
                                         "B_Score": "Skor B", "B_Player": f"{club_b}"})
                view["Üstün"] = np.where(m["Winner"] == "A", club_a, np.where(m["Winner"] == "B", club_b, "Berabere"))
                show_table(view[["Mevki", f"{club_a}", "Skor A", "Skor B", f"{club_b}", "Üstün"]],
                           column_config={"Skor A": st.column_config.NumberColumn(format="%.1f"),
                                          "Skor B": st.column_config.NumberColumn(format="%.1f")})
                st.caption(
                    "Her takımın 11'i, kendi kadrosundan karar skoruyla (kenar çubuğundaki form ve hoca tercihi "
                    "ağırlıkları) MILP ile kurulur; aynı mevkideki oyuncular en iyiden en iyiye eşlenir. "
                    "Skor, rol uyumlu OptiScout/karar skorudur; maçtaki gerçek dizilişler farklı olabilir."
                )
                png = h2h.render_team_card(club_a, club_b, m, card_footer)
                p1, p2 = st.columns([1, 2])
                with p1:
                    st.image(png, caption="Kart önizleme")
                with p2:
                    st.download_button("📥 Paylaşılabilir kartı indir (PNG, 1080×1350)", png,
                                       file_name=f"optiscout_{club_a}_{club_b}.png".replace(" ", "_"),
                                       mime="image/png")
    else:
        dec_df = cached_decision_df(data_key, score_mix)
        pool = dec_df[dec_df["League"].isin(selected_leagues)].sort_values("OptiScout_Score", ascending=False)
        pool = pool.drop_duplicates("Player_ID")
        labels = dict(zip(pool["Player_ID"], pool["Player"] + " (" + pool["Squad"] + ")"))
        ids = list(labels)
        def _pidx(name, fallback):
            hit = pool.index[pool["Player"] == name]
            return ids.index(pool.loc[hit[0], "Player_ID"]) if len(hit) else min(fallback, len(ids) - 1)
        q1, q2 = st.columns(2)
        pa = q1.selectbox("Oyuncu A", ids, index=_pidx("Victor Osimhen", 0), format_func=lambda p: labels[p],
                          key="h2h_player_a")
        pb = q2.selectbox("Oyuncu B", ids, index=_pidx("Kerem Aktürkoğlu", 1), format_func=lambda p: labels[p],
                          key="h2h_player_b")
        if pa == pb:
            st.info("İki farklı oyuncu seçin.")
        else:
            comp = h2h.player_comparison(dec_df, pa, pb)
            ra = pool[pool["Player_ID"] == pa].iloc[0]
            rb = pool[pool["Player_ID"] == pb].iloc[0]
            if ra["Score_Group"] != rb["Score_Group"]:
                st.caption(
                    f"Farklı roller ({ROLE_GROUP_LABELS.get(ra['Score_Group'], ra['Score_Group'])} ve "
                    f"{ROLE_GROUP_LABELS.get(rb['Score_Group'], rb['Score_Group'])}): skorlar her oyuncunun kendi "
                    "rolündeki sırasıdır, bu yüzden 'rolünde ne kadar iyi' sorusunu kıyaslar."
                )
            name_a, name_b = ra["Player"], rb["Player"]
            view = comp.rename(columns={"Group": "Tür", "Label": "Ölçüt", "A_Text": name_a, "B_Text": name_b})
            view["Üstün"] = np.where(comp["Winner"] == "A", name_a, np.where(comp["Winner"] == "B", name_b, "—"))
            st.dataframe(view[["Tür", "Ölçüt", name_a, name_b, "Üstün"]], hide_index=True, width="stretch")

            fs = h2h.form_series(cached_history(), [pa, pb])
            if not fs.empty and fs["Date"].nunique() >= 2:
                fig_form = px.line(fs, x="Date", y="OptiScout_Score", color="Player", markers=True,
                                   template="plotly_dark", height=340,
                                   labels={"Date": "Veri tarihi", "OptiScout_Score": "OptiScout", "Player": "Oyuncu"},
                                   title="Form geçmişi (her veri güncellemesinde OptiScout skoru)")
                st.plotly_chart(fig_form)

            sub_a = f"{ra['Squad']} · {ROLE_GROUP_LABELS.get(ra['Score_Group'], ra['Score_Group'])}"
            sub_b = f"{rb['Squad']} · {ROLE_GROUP_LABELS.get(rb['Score_Group'], rb['Score_Group'])}"
            png = h2h.render_player_card(name_a, sub_a, name_b, sub_b, comp, card_footer)
            p1, p2 = st.columns([1, 2])
            with p1:
                st.image(png, caption="Kart önizleme")
            with p2:
                st.download_button("📥 Paylaşılabilir kartı indir (PNG, 1080×1350)", png,
                                   file_name=f"optiscout_{name_a}_{name_b}.png".replace(" ", "_"),
                                   mime="image/png")
