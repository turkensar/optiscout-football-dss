"""
Kafa kafaya karşılaştırma: iki takımın mevkidaş eşleşmeleri, iki oyuncunun karşılaştırması,
form geçmişi ve sosyal medyada paylaşılabilir PNG kartları.

Hesaplama fonksiyonları Streamlit'ten bağımsızdır (test edilebilir); app.py yalnızca çağırır.
"""

import glob
import io
import os

import numpy as np
import pandas as pd

from data_processor import applicable_sub_scores
from i18n import T, TMap, decimal, upper

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_DIR = os.path.join(BASE_DIR, "data", "history")
FONT_DIR = os.path.join(BASE_DIR, "assets", "fonts")

ROLE_TR = TMap({"GK": "Kaleci", "LB": "Sol bek", "RB": "Sağ bek", "CB": "Stoper", "LWB": "Sol kanat bek",
           "RWB": "Sağ kanat bek", "DM": "Ön libero", "CM": "Merkez orta saha", "AM": "10 numara",
           "LW": "Sol kanat", "RW": "Sağ kanat", "LM": "Sol orta saha", "RM": "Sağ orta saha",
           "ST": "Santrfor"})

SUB_LABELS = TMap({"Attacking_Score": "Hücum", "Creativity_Score": "Yaratıcılık", "Defensive_Score": "Savunma",
              "Impact_Score": "Takıma etki", "Goalkeeping_Score": "Kalecilik", "Discipline_Score": "Disiplin"})

# (sütun, etiket, biçim, yüksek mi iyi)
_DEF = ("Def_Actions_p90", "Top kapma + pas arası /90", "{:.2f}", True)
_GLS = ("Gls_p90", "Gol /90", "{:.2f}", True)
_AST = ("Ast_p90", "Asist /90", "{:.2f}", True)
_SH = ("Sh/90", "Şut /90", "{:.2f}", True)
_CRS = ("Crs_p90", "Orta /90", "{:.2f}", True)
# FotMob gelişmiş metrikleri (bazı oyuncularda boş olabilir; boşsa "—")
_XG = ("xG_p90", "xG /90", "{:.2f}", True)
_XA = ("xA_p90", "xA /90", "{:.2f}", True)
_CHC = ("Chances_p90", "Yaratılan şans /90", "{:.2f}", True)
_BOX = ("Box_Touches_p90", "Rakip ceza sahasında topla buluşma /90", "{:.1f}", True)
_LBP = ("Line_Breaking_p90", "Çizgi kıran pas /90", "{:.1f}", True)
_REC = ("Recoveries_p90", "Top kazanma /90", "{:.1f}", True)
_PAS = ("Pass_Pct", "Pas isabeti", "%{:.0f}", True)
_AER = ("Aerial_Pct", "Hava topu kazanma", "%{:.0f}", True)
_DUE = ("Duel_Pct", "İkili mücadele kazanma", "%{:.0f}", True)
_LOS = ("Poss_Lost_p90", "Top kaybı /90", "{:.1f}", False)
ROLE_STATS = {
    "GK": [("Save%", "Kurtarış yüzdesi", "%{:.1f}", True),
           ("Goals_Prevented_p90", "Önlenen gol /90", "{:.2f}", True),
           ("GA90", "Maç başı yenilen gol", "{:.2f}", False), ("CS%", "Gol yemeden biten maç", "%{:.0f}", True)],
    "CB": [_DEF, _AER, _DUE, _REC, _LBP, _PAS],
    "FB": [_DEF, _DUE, _XA, _CHC, _CRS, _LBP],
    "DM": [_DEF, _DUE, _REC, _LBP, _PAS, _LOS],
    "CM": [_XA, _LBP, _CHC, _REC, _DUE, _LOS],
    "AM": [_XG, _XA, _CHC, _BOX, ("GA_non_pk_p90", "Penaltısız gol + asist /90", "{:.2f}", True)],
    "W": [_GLS, _XG, _XA, _BOX, _CHC],
    "ST": [_GLS, _XG, _BOX, _SH, _AER, ("G/Sh", "Şut başına gol", "{:.2f}", True)],
}
ROLE_STATS["DF"], ROLE_STATS["MF"], ROLE_STATS["FW"] = ROLE_STATS["CB"], ROLE_STATS["CM"], ROLE_STATS["ST"]


def tr_num(text: str) -> str:
    """Türkçe ondalık: 1.25 -> 1,25 (İngilizcede nokta kalır)."""
    return decimal(text)


def tr_upper(text: str) -> str:
    """Türkçe büyük harf: 'Beşiktaş' -> 'BEŞİKTAŞ' (str.upper 'i'yi 'I' yapar)."""
    return upper(text)


def score_texts(a: float, b: float):
    """İki skor; yuvarlanınca eşit görünüyorlarsa bir ondalıkla (kimin önde olduğu kaybolmasın)."""
    if round(a) == round(b) and a != b:
        return tr_num(f"{a:.1f}"), tr_num(f"{b:.1f}")
    return f"{a:.0f}", f"{b:.0f}"


# ---------------------------------------------------------------------------
# Takım vs takım
# ---------------------------------------------------------------------------
def team_matchups(xi_a: pd.DataFrame, xi_b: pd.DataFrame) -> pd.DataFrame:
    """İki ilk 11'i mevki mevki eşleştirir (aynı rolde en iyi ile en iyi).

    Dönen sütunlar: Role, Role_TR, A_Player, A_Score, B_Player, B_Score, Diff (B - A), Winner ('A'/'B'/'=').
    """
    from squad_optimizer import SquadOptimizer

    d = SquadOptimizer.position_deltas(xi_a, xi_b)
    out = pd.DataFrame({
        "Role": d["Role"],
        "Role_TR": d["Role"].map(lambda r: ROLE_TR.get(r, r)),
        "A_Player": d["Before_Player"], "A_Score": d["Before_Score"].round(1),
        "B_Player": d["After_Player"], "B_Score": d["After_Score"].round(1),
    })
    out["Diff"] = (out["B_Score"] - out["A_Score"]).round(1)
    out["Winner"] = np.where(out["Diff"] > 0, "B", np.where(out["Diff"] < 0, "A", "="))
    return out.reset_index(drop=True)


def matchup_summary(m: pd.DataFrame) -> dict:
    return {
        "a_wins": int((m["Winner"] == "A").sum()), "b_wins": int((m["Winner"] == "B").sum()),
        "draws": int((m["Winner"] == "=").sum()),
        "a_avg": float(m["A_Score"].mean()), "b_avg": float(m["B_Score"].mean()),
        "biggest": m.loc[m["Diff"].abs().idxmax()] if len(m) else None,
    }


# ---------------------------------------------------------------------------
# Oyuncu vs oyuncu
# ---------------------------------------------------------------------------
def _role_of(row) -> str:
    g = row.get("Score_Group")
    return g if g in ROLE_STATS else row.get("Primary_Pos", "MF")


def player_comparison(df: pd.DataFrame, pid_a: str, pid_b: str) -> pd.DataFrame:
    """İki oyuncuyu karşılaştıran satırlar: skorlar, alt skorlar ve rollerine uygun istatistikler.

    Sütunlar: Group (Skor/Alt skor/İstatistik/Bilgi; hep Türkçe), Label (geçerli dilde), A, B, A_Text, B_Text, Higher_Better, Winner.
    Oyuncu birden fazla kulüp satırında görünüyorsa (sezon içi transfer) en çok oynadığı satır alınır.
    """
    def pick(pid):
        rows = df[df["Player_ID"] == pid]
        if rows.empty:
            raise ValueError(f"Oyuncu bulunamadi: {pid}")
        return rows.sort_values("Min", ascending=False).iloc[0]

    a, b = pick(pid_a), pick(pid_b)
    rows = []

    def add(group, label, va, vb, fmt="{:.1f}", hib=True):
        if pd.isna(va) and pd.isna(vb):
            return
        fmt = T(fmt)  # yüzde işaretinin yeri dile göre değişir: %65 / 65%
        rows.append({"Group": group, "Label": T(label), "A": va, "B": vb,
                     "A_Text": "—" if pd.isna(va) else tr_num(fmt.format(va)),
                     "B_Text": "—" if pd.isna(vb) else tr_num(fmt.format(vb)), "Higher_Better": hib})

    add("Skor", "OptiScout form skoru", a.get("OptiScout_Score"), b.get("OptiScout_Score"))
    if "Decision_Score" in df.columns:
        add("Skor", "Karar skoru", a.get("Decision_Score"), b.get("Decision_Score"))
    subs = list(dict.fromkeys(applicable_sub_scores(_role_of(a)) + applicable_sub_scores(_role_of(b))))
    if "Impact_Score" in df.columns:
        subs.append("Impact_Score")
    for c in subs:
        if c in df.columns:
            add("Alt skor", SUB_LABELS.get(c, c), a.get(c), b.get(c), "{:.0f}")
    stats = list(dict.fromkeys(ROLE_STATS[_role_of(a)] + ROLE_STATS[_role_of(b)]))[:6]
    for col, label, fmt, hib in stats:
        if col in df.columns:
            add("İstatistik", label, a.get(col), b.get(col), fmt, hib)
    add("Bilgi", "Dakika", a.get("Min"), b.get("Min"), "{:.0f}")
    add("Bilgi", "Yaş", a.get("Age"), b.get("Age"), "{:.0f}")

    out = pd.DataFrame(rows)
    def winner(r):
        if pd.isna(r["A"]) or pd.isna(r["B"]) or r["Group"] == "Bilgi" or r["A"] == r["B"]:
            return "="
        return "A" if (r["A"] > r["B"]) == r["Higher_Better"] else "B"
    out["Winner"] = out.apply(winner, axis=1)
    return out


# ---------------------------------------------------------------------------
# Form geçmişi
# ---------------------------------------------------------------------------
def load_history(history_dir: str = HISTORY_DIR) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(os.path.join(history_dir, "*.csv.gz"))):
        h = pd.read_csv(f)
        h["Date"] = pd.Timestamp(os.path.basename(f).split(".")[0])
        frames.append(h)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def form_series(hist: pd.DataFrame, pids: list) -> pd.DataFrame:
    """Oyuncuların tarihe göre OptiScout skoru (kulüp değiştirdiyse en çok oynadığı satır)."""
    if hist.empty:
        return hist
    h = hist[hist["Player_ID"].isin(pids)].sort_values("Min", ascending=False)
    h = h.drop_duplicates(["Player_ID", "Date"]).sort_values("Date")
    return h[["Date", "Player_ID", "Player", "Squad", "OptiScout_Score", "Min"]].reset_index(drop=True)


def form_movers(hist: pd.DataFrame, min_minutes: int = 450, min_new_minutes: int = 90,
                leagues: list = None) -> pd.DataFrame:
    """Son iki anlık görüntü arasında skoru en çok değişen oyuncular.

    Yalnızca iki tarih arasında gerçekten oynamış (en az `min_new_minutes` yeni dakika) ve toplamda
    en az `min_minutes` dakikası olan oyuncular alınır; oynamadan skoru değişenler (rol havuzu
    değiştiği için) gürültü sayılır.
    """
    if hist.empty or hist["Date"].nunique() < 2:
        return pd.DataFrame()
    d0, d1 = sorted(hist["Date"].unique())[-2:]
    a, b = hist[hist["Date"] == d0], hist[hist["Date"] == d1]
    m = b.merge(a[["Player_ID", "Squad", "Min", "OptiScout_Score"]], on=["Player_ID", "Squad"],
                suffixes=("", "_prev"))
    m = m[(m["Min"] >= min_minutes) & (m["Min"] - m["Min_prev"] >= min_new_minutes)]
    if leagues is not None:
        m = m[m["League"].isin(leagues)]
    m["Change"] = (m["OptiScout_Score"] - m["OptiScout_Score_prev"]).round(1)
    m["From"], m["To"] = pd.Timestamp(d0), pd.Timestamp(d1)
    return m.sort_values("Change", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Paylaşılabilir PNG kartı (1080x1350, Instagram/X dikey)
# ---------------------------------------------------------------------------
W, H = 1080, 1350
BG, CARD, LINE = (11, 15, 23), (22, 27, 37), (40, 46, 58)
TXT, MUTED, DIM = (232, 236, 243), (139, 149, 167), (92, 101, 119)
COL_A, COL_B = (253, 185, 18), (255, 255, 255)


def _font(name: str, size: int):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(os.path.join(FONT_DIR, name), size)
    except OSError:  # yazi tipi yoksa da kart uretilebilsin
        return ImageFont.load_default(size=size)


def _fit(draw, text, font_name, size, max_w, min_size=18):
    while size > min_size:
        f = _font(font_name, size)
        if draw.textlength(text, font=f) <= max_w:
            return f
        size -= 2
    return _font(font_name, min_size)


def _base(title: str, subtitle: str, footer: str):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((64, 56), T("OPTISCOUT · KAFA KAFAYA"), font=_font("Inter-Bold.otf", 22), fill=MUTED)
    d.text((64, 96), title, font=_fit(d, title, "InterDisplay-ExtraBold.otf", 64, W - 128), fill=TXT)
    if subtitle:
        d.text((64, 178), subtitle, font=_fit(d, subtitle, "Inter-Regular.otf", 26, W - 128), fill=MUTED)
    d.line((64, H - 92, W - 64, H - 92), fill=LINE, width=2)
    d.text((64, H - 74), footer, font=_fit(d, footer, "Inter-Regular.otf", 18, W - 128, 12), fill=DIM)
    return img, d


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_team_card(name_a: str, name_b: str, m: pd.DataFrame, footer: str) -> bytes:
    s = matchup_summary(m)
    img, d = _base(f"{name_a} – {name_b}", T("Mevkidaş eşleşmeler · OptiScout form skoru (rol içi 0–100)"), footer)
    y = 236
    big = _font("InterDisplay-ExtraBold.otf", 92)
    d.text((64, y), str(s["a_wins"]), font=big, fill=COL_A)
    d.text((W - 64, y), str(s["b_wins"]), font=big, fill=COL_B, anchor="ra")
    lbl = _font("Inter-Bold.otf", 22)
    d.text((64, y + 108), tr_upper(name_a), font=_fit(d, tr_upper(name_a), "Inter-Bold.otf", 22, 420), fill=COL_A)
    d.text((W - 64, y + 108), tr_upper(name_b), font=_fit(d, tr_upper(name_b), "Inter-Bold.otf", 22, 420),
           fill=COL_B, anchor="ra")
    if s["draws"]:
        d.text((W // 2, y + 40), T("{n} berabere", n=s["draws"]), font=lbl, fill=MUTED, anchor="ma")
    y += 170
    n = len(m)
    row_h = min(78, (H - 120 - y) // max(n, 1))
    name_f, score_f = _font("Inter-Bold.otf", 26), _font("InterDisplay-ExtraBold.otf", 32)
    role_f = _font("Inter-Bold.otf", 16)
    for i, r in m.iterrows():
        top = y + i * row_h
        d.rounded_rectangle((64, top, W - 64, top + row_h - 10), radius=14, fill=CARD)
        mid = top + (row_h - 10) // 2
        wa, wb = r["Winner"] == "A", r["Winner"] == "B"
        ta, tb = score_texts(r["A_Score"], r["B_Score"])
        d.text((W // 2, mid), tr_upper(r["Role_TR"]), font=role_f, fill=MUTED, anchor="mm")
        d.text((W // 2 - 110, mid), ta, font=score_f, fill=COL_A if wa else DIM, anchor="rm")
        d.text((W // 2 + 110, mid), tb, font=score_f, fill=COL_B if wb else DIM, anchor="lm")
        d.text((88, mid), str(r["A_Player"]), font=_fit(d, str(r["A_Player"]), "Inter-Bold.otf", 26, 300),
               fill=TXT if wa else MUTED, anchor="lm")
        d.text((W - 88, mid), str(r["B_Player"]), font=_fit(d, str(r["B_Player"]), "Inter-Bold.otf", 26, 300),
               fill=TXT if wb else MUTED, anchor="rm")
    return _png(img)


def render_player_card(name_a: str, sub_a: str, name_b: str, sub_b: str, comp: pd.DataFrame,
                       footer: str) -> bytes:
    img, d = _base(f"{name_a} – {name_b}", f"{sub_a}   vs   {sub_b}", footer)
    rows = comp[comp["Group"] != "Bilgi"].reset_index(drop=True)
    y, row_h = 250, min(84, (H - 140 - 250) // max(len(rows), 1))
    lbl_f, val_f = _font("Inter-Bold.otf", 20), _font("InterDisplay-ExtraBold.otf", 34)
    bar_w = 300
    for i, r in rows.iterrows():
        top = y + i * row_h
        d.rounded_rectangle((64, top, W - 64, top + row_h - 10), radius=14, fill=CARD)
        mid = top + (row_h - 10) // 2
        wa, wb = r["Winner"] == "A", r["Winner"] == "B"
        d.text((W // 2, top + 14), tr_upper(r["Label"]), font=lbl_f, fill=MUTED, anchor="ma")
        va, vb = r["A"], r["B"]
        mx = max(abs(va) if pd.notna(va) else 0, abs(vb) if pd.notna(vb) else 0, 1e-9)
        by = mid + 14
        for side, v, win, col in (("A", va, wa, COL_A), ("B", vb, wb, COL_B)):
            frac = 0 if pd.isna(v) else abs(v) / mx
            if side == "A":
                d.rounded_rectangle((W // 2 - 40 - bar_w, by - 7, W // 2 - 40, by + 7), radius=7, fill=LINE)
                if frac:
                    d.rounded_rectangle((W // 2 - 40 - int(bar_w * frac), by - 7, W // 2 - 40, by + 7),
                                        radius=7, fill=col if win or r["Winner"] == "=" else DIM)
            else:
                d.rounded_rectangle((W // 2 + 40, by - 7, W // 2 + 40 + bar_w, by + 7), radius=7, fill=LINE)
                if frac:
                    d.rounded_rectangle((W // 2 + 40, by - 7, W // 2 + 40 + int(bar_w * frac), by + 7),
                                        radius=7, fill=col if win or r["Winner"] == "=" else DIM)
        d.text((88, mid), r["A_Text"], font=val_f, fill=COL_A if wa else (TXT if r["Winner"] == "=" else DIM),
               anchor="lm")
        d.text((W - 88, mid), r["B_Text"], font=val_f, fill=COL_B if wb else (TXT if r["Winner"] == "=" else DIM),
               anchor="rm")
    return _png(img)
