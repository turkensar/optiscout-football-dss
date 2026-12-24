"""
Oyuncu profili: rolündeki yüzdelik sıralamalar, radar ekseni, güçlü ve zayıf yönler.

Yüzdelik, oyuncunun kendi rol grubundaki (Score_Group: stoper, bek, ön libero, kanat...) ve
verilen havuzdaki (ör. süre filtresini geçen oyuncular) oyuncularla kıyaslanarak hesaplanır.
Alt skorlar (Hücum, Yaratıcılık...) zaten rol içi 0-100 yüzdeliktir; istatistikler (xG/90,
ikili mücadele %...) burada yüzdeliğe çevrilir. "Az olan iyi" metriklerde (top kaybı, yenilen
gol) sıralama ters çevrilir.
"""
import numpy as np
import pandas as pd

from data_processor import FOTMOB_DETAIL, ROLE_GROUP_LABELS, applicable_sub_scores
from headtohead import ROLE_STATS, SUB_LABELS, tr_num

# Radara ve güçlü/zayıf yönlere girebilmesi için rol grubunda en az bu kadar değer olmalı
MIN_PEERS = 15
STRONG_PCT = 70.0
WEAK_PCT = 35.0
_EXTRA_STATS = {
    # Rol istatistiklerine ek olarak profile konan metrikler (ROLE_STATS'ta yoksa)
    "CB": [("Aerials_Won_p90", "Kazanılan hava topu /90", "{:.1f}", True)],
    "FB": [("Recoveries_p90", "Top kazanma /90", "{:.1f}", True)],
    "DM": [("Int_p90", "Pas arası /90", "{:.2f}", True)],
    "CM": [("Final_Third_Passes_p90", "Son 1/3'te isabetli pas /90", "{:.1f}", True)],
    "AM": [("Line_Breaking_p90", "Çizgi kıran pas /90", "{:.1f}", True)],
    "W": [("Dribble_Pct", "Çalım başarısı", "%{:.0f}", True)],
    "ST": [("xG_p90", "xG /90", "{:.2f}", True)],
}

# Ayrıntı tablosu (yalnızca profil sayfası): (toplam sütunu, etiket, yön). Yön: "+" çok olan iyi,
# "-" az olan iyi, "~" oynadığı takıma ve role bağlı (iyi/kötü diye okunmaz). Radara, güçlü/zayıf
# yönlere ve scout raporuna girmez.
_D_DEF = [("FM_Tackles", "Müdahale", "+"), ("FM_Interceptions", "Pas arası", "+"),
          ("FM_Clearances", "Uzaklaştırma", "~"), ("FM_Blocks", "Blok (şut engelleme)", "~")]
_D_ERR = [("FM_Errors_Shot", "Şuta yol açan hata", "-"), ("FM_Pens_Conceded", "Yaptırdığı penaltı", "-")]
_D_ATT = [("FM_BigChances_Missed", "Kaçırdığı büyük şans", "~"), ("FM_Pens_Won", "Kazandırdığı penaltı", "+")]
_D_LONG = [("FM_Acc_Long_Balls", "İsabetli uzun top", "+")]
DETAIL_GK = [("FM_High_Claims", "Yüksek top alma", "+"), ("FM_Sweeper", "Kaleden çıkıp müdahale", "~")] + _D_ERR
DETAIL_DEFENSIVE = _D_DEF + _D_ERR + _D_LONG + _D_ATT
DETAIL_ATTACKING = _D_ATT + _D_LONG + _D_DEF + _D_ERR
_ATTACKING_ROLES = {"AM", "W", "ST", "FW"}
DIRECTION_TR = {"+": "çok olan iyi", "-": "az olan iyi", "~": "takıma bağlı"}


def pick_row(df: pd.DataFrame, row_key: str) -> pd.Series:
    rows = df[df["Row_Key"] == row_key]
    if rows.empty:
        raise ValueError(f"Oyuncu bulunamadı: {row_key}")
    return rows.iloc[0]


def role_of(row) -> str:
    g = row.get("Score_Group")
    return g if g in ROLE_STATS else row.get("Primary_Pos", "MF")


def _percentile(values: pd.Series, x: float, higher_better: bool) -> float:
    v = values.dropna().to_numpy(dtype=float)
    if len(v) == 0 or pd.isna(x):
        return np.nan
    below = (v < x).sum() + 0.5 * (v == x).sum()
    pct = 100.0 * below / len(v)
    return pct if higher_better else 100.0 - pct


def profile_table(pool: pd.DataFrame, row_key: str) -> pd.DataFrame:
    """Oyuncunun profil metrikleri.

    Sütunlar: Group ("Alt skor" / "İstatistik"), Metric, Label, Value, Value_Text, Percentile,
    Higher_Better, Peers (karşılaştırılan oyuncu sayısı).
    """
    p = pick_row(pool, row_key)
    role = role_of(p)
    peers = pool[pool["Score_Group"] == p.get("Score_Group")] if "Score_Group" in pool.columns else pool
    rows = []
    subs = applicable_sub_scores(role) + (["Impact_Score"] if "Impact_Score" in pool.columns else [])
    for c in subs:
        if c in pool.columns and pd.notna(p.get(c)):
            rows.append({"Group": "Alt skor", "Metric": c, "Label": SUB_LABELS.get(c, c), "Value": float(p[c]),
                         "Value_Text": f"{p[c]:.0f}", "Percentile": _percentile(peers[c], p[c], True),
                         "Higher_Better": True, "Peers": int(peers[c].notna().sum())})
    stats = list(dict.fromkeys(ROLE_STATS.get(role, []) + _EXTRA_STATS.get(role, [])))
    for col, label, fmt, hib in stats:
        if col not in pool.columns:
            continue
        x = p.get(col)
        n = int(peers[col].notna().sum())
        if pd.isna(x) or n < MIN_PEERS:
            continue
        rows.append({"Group": "İstatistik", "Metric": col, "Label": label, "Value": float(x),
                     "Value_Text": tr_num(fmt.format(x)), "Percentile": _percentile(peers[col], x, hib),
                     "Higher_Better": hib, "Peers": n})
    out = pd.DataFrame(rows, columns=["Group", "Metric", "Label", "Value", "Value_Text", "Percentile",
                                      "Higher_Better", "Peers"])
    out["Percentile"] = out["Percentile"].round(0)
    return out


def detail_table(pool: pd.DataFrame, row_key: str) -> pd.DataFrame:
    """FotMob ayrıntıları: Label, Total (sezon toplamı), Per90, Percentile, Direction, Peers.

    Yüzdelik 90 dakika başına değerle, rol içinde hesaplanır; "az olan iyi" metriklerde ters
    çevrilir. Verisi olmayan metrik satırı yazılmaz (0 ile "bilinmiyor" karışmasın).
    """
    p = pick_row(pool, row_key)
    role = role_of(p)
    peers = pool[pool["Score_Group"] == p.get("Score_Group")] if "Score_Group" in pool.columns else pool
    stats = DETAIL_GK if role == "GK" else (DETAIL_ATTACKING if role in _ATTACKING_ROLES else DETAIL_DEFENSIVE)
    rows = []
    for col, label, direction in stats:
        p90 = FOTMOB_DETAIL[col]
        if col not in pool.columns or p90 not in pool.columns or pd.isna(p.get(col)) or pd.isna(p.get(p90)):
            continue
        n = int(peers[p90].notna().sum())
        pct = _percentile(peers[p90], p[p90], direction != "-") if n >= MIN_PEERS else np.nan
        rows.append({"Metric": col, "Label": label, "Total": int(round(p[col])), "Per90": float(p[p90]),
                     "Percentile": pct, "Direction": DIRECTION_TR[direction], "Peers": n})
    out = pd.DataFrame(rows, columns=["Metric", "Label", "Total", "Per90", "Percentile", "Direction", "Peers"])
    out["Percentile"] = out["Percentile"].astype(float).round(0)
    return out


def strengths_weaknesses(table: pd.DataFrame, n: int = 4) -> tuple:
    """(güçlü yönler, zayıf yönler): rol içi yüzdeliği en yüksek / en düşük metrikler.
    Güçlü yön en az %70'lik, zayıf yön en fazla %35'lik dilimde olmalı."""
    t = table.dropna(subset=["Percentile"]).drop_duplicates("Label")
    strong = t[t["Percentile"] >= STRONG_PCT].sort_values("Percentile", ascending=False).head(n)
    weak = t[t["Percentile"] <= WEAK_PCT].sort_values("Percentile").head(n)
    return strong, weak


def describe(pct: float) -> str:
    """Yüzdeliği okunur ifadeye çevirir: 95 -> 'rolünde ilk %5', 20 -> 'rolünde son %20'."""
    if pd.isna(pct):
        return "—"
    if pct >= 50:
        return f"rolünde ilk %{max(1, round(100 - pct))}"
    return f"rolünde son %{max(1, round(pct))}"


def header(row: pd.Series) -> dict:
    """Profil başlığı için temel bilgiler."""
    g = row.get("Score_Group")
    return {
        "name": row.get("Player"),
        "club": row.get("Squad"),
        "league": row.get("League"),
        "age": None if pd.isna(row.get("Age")) else int(row.get("Age")),
        "role": ROLE_GROUP_LABELS.get(g, g),
        "sub_position": row.get("TM_Sub_Position"),
        "foot": row.get("TM_Foot"),
        "height": row.get("TM_Height_cm"),
        "minutes": None if pd.isna(row.get("Min")) else int(row.get("Min")),
        "score": row.get("OptiScout_Score"),
        "confidence": row.get("Score_Confidence"),
        "value_eur": row.get("Market_Value_EUR"),
        "contract": row.get("Contract_Label"),
        "contract_expiry": row.get("Contract_Expiry"),
    }


# ---- Değer tahmini ve form geçmişi (profil kutuları)
UNDERPRICED_RATIO = 1.5   # model tahmini piyasa değerinin bu katı ve üstü: değerinin altında
OVERPRICED_RATIO = 0.67   # bu kat ve altı: performansına göre pahalı


def value_verdict(ratio) -> tuple:
    """Fırsat katsayısı (model tahmini / piyasa değeri) -> (kısa yorum, renk)."""
    if ratio is None or pd.isna(ratio):
        return "Tahmin yok", "gray"
    if ratio >= UNDERPRICED_RATIO:
        return "Performansına göre ucuz (fırsat olabilir)", "green"
    if ratio <= OVERPRICED_RATIO:
        return "Performansına göre pahalı", "red"
    return "Değerine yakın fiyatlanmış", "blue"


def form_summary(series: pd.DataFrame) -> dict:
    """Form geçmişi (tarih sıralı OptiScout_Score, Min) -> ilk/son skor, değişim, eklenen dakika.

    Oynamadan değişen skor (rol havuzu değiştiği için) gürültüdür; bu yüzden eklenen dakika da verilir.
    """
    if series is None or len(series) < 2:
        return {"points": 0 if series is None else len(series)}
    first, last = series.iloc[0], series.iloc[-1]
    return {
        "points": len(series),
        "first_date": first["Date"], "last_date": last["Date"],
        "first_score": float(first["OptiScout_Score"]), "last_score": float(last["OptiScout_Score"]),
        "change": round(float(last["OptiScout_Score"] - first["OptiScout_Score"]), 1),
        "added_minutes": int(last["Min"] - first["Min"]),
        "best": float(series["OptiScout_Score"].max()), "worst": float(series["OptiScout_Score"].min()),
    }
