"""
Oyun tarzı (taktik rol): aynı mevkideki oyuncular sahada NASIL oynuyor?

OptiScout skoru "ne kadar iyi", oyun tarzı "nasıl bir oyuncu" sorusunu yanıtlar; skora, benzerliğe ve değer
modeline girmez. Her rol için elle tanımlanmış 3-5 tarz vardır. Bir tarzın puanı, onu anlatan metriklerin
(aynı ligde aynı roldeki oyunculara göre z-skoru) ağırlıklı ortalamasıdır. Oyuncunun bütün tarzlardaki
ortalaması çıkarılır: her şeyi çok yapan iyi oyuncu değil, NEYİ ÖTEKİLERDEN ÇOK yaptığı görünür.

Pas ve pas kalitesi metrikleri ayrıca takım ortalamasından arındırılır (bkz. TEAM_METRICS).

Sınama (22 lig, 2025-26 -> 2026-27, 900+ ve 600+ dk, iki sezonda da bulunan metriklerle): aynı oyuncu ertesi
sezon %48-64 aynı etiketi alır (rastgele olsa %20-33), "belirgin" olanlarda %54-72. Kulüp değiştirenlerde %44-58.
"""

import os

import numpy as np
import pandas as pd

from data_processor import FOTMOB_PATH

MIN_MINUTES = 600        # altında etiket verilmez
SHRINK_MINUTES = 450.0   # az oynayanın z-skoru sıfıra (rol ortalamasına) çekilir
MIN_WEIGHT = 0.60        # tarzı anlatan metriklerin en az bu ağırlığı dolu olmalı
MIN_GROUP = 8            # ligde aynı rolde bundan az oyuncu varsa bütün ligler birlikte kıyaslanır
CLEAR_GAP = 0.50         # ilk iki tarzın puan farkı bundan küçükse ikincisi de yazılır
MIN_TOP = 0.50           # en yüksek puan bunun altındaysa oyuncunun ayırt edici bir tarzı yoktur
ALL_ROUND = "Çok yönlü"
TEAM_METRICS = ("Acc_Pass_p90", "Line_Breaking_p90", "Final_Third_Passes_p90", "Acc_Long_Balls_p90")
TEAM_SHARE = 0.5         # takım ortalamasının çıkarılan kısmı

BUILD = {"Acc_Pass_p90": .30, "Line_Breaking_p90": .30, "Final_Third_Passes_p90": .25, "Acc_Long_Balls_p90": .15}
WIN = {"Tackles_p90": .35, "Interceptions_p90": .25, "Recoveries_p90": .20, "Duels_Won_p90": .20}
SCORE = {"npxG_p90": .40, "Sh/90": .30, "Box_Touches_p90": .30}
DRIBBLE = {"Dribbles_p90": .65, "Fld_p90": .35}
CREATE = {"xA_p90": .40, "Chances_p90": .40, "Final_Third_Passes_p90": .20}
PRESS = {"Tackles_p90": .45, "Recoveries_p90": .35, "Poss_Won_Att3rd_p90": .20}

STYLES = {
    "CB": {"Oyun kuran stoper": BUILD,
           "Ceza sahası stoperi": {"Aerials_Won_p90": .35, "Clearances_p90": .40, "Blocks_p90": .25},
           "Öne çıkan stoper": {"Tackles_p90": .35, "Interceptions_p90": .35, "Recoveries_p90": .30}},
    "FB": {"Hücumcu bek": {"Crs_p90": .30, "xA_p90": .25, "Box_Touches_p90": .25, "Dribbles_p90": .20},
           "Oyun kuran bek": BUILD,
           "Savunmacı bek": {"Clearances_p90": .35, "Tackles_p90": .25, "Aerials_Won_p90": .20, "Interceptions_p90": .20}},
    "DM": {"Oyun kuran ön libero": BUILD,
           "Top kazanan ön libero": WIN,
           "Savunma önü çapa": {"Clearances_p90": .40, "Aerials_Won_p90": .35, "Blocks_p90": .25},
           "Hücuma çıkan ön libero": {"npxG_p90": .30, "Box_Touches_p90": .25, "Chances_p90": .25, "Dribbles_p90": .20}},
    "CM": {"Oyun kurucu": BUILD,
           "Top kazanan": WIN,
           "Ceza sahasına koşan": SCORE,
           "Yaratıcı orta saha": {"xA_p90": .35, "Chances_p90": .35, "Dribbles_p90": .30}},
    "AM": {"Oyun kurucu 10 numara": {"Chances_p90": .30, "Line_Breaking_p90": .25, "Final_Third_Passes_p90": .25, "Acc_Pass_p90": .20},
           "Gölge forvet": SCORE,
           "Dripling yapan 10 numara": DRIBBLE,
           "Presçi 10 numara": PRESS},
    "W": {"Çizgi kanadı": {"Crs_p90": .60, "xA_p90": .40},
          "Golcü kanat": SCORE,
          "Oyun kurucu kanat": {"Line_Breaking_p90": .30, "Final_Third_Passes_p90": .30, "Acc_Pass_p90": .25, "Chances_p90": .15},
          "Bire bir kanat": DRIBBLE,
          "Çalışkan kanat": PRESS},
    "ST": {"Pivot": {"Aerials_Won_p90": .50, "Duels_Won_p90": .25, "Clearances_p90": .25},
           "Bitirici": SCORE,
           "Geriye gelen forvet": {"Acc_Pass_p90": .30, "Chances_p90": .30, "Line_Breaking_p90": .20, "xA_p90": .20},
           "Hareketli forvet": {"Dribbles_p90": .55, "Crs_p90": .25, "Fld_p90": .20},
           "Presçi forvet": PRESS},
}


def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return ((s - s.mean()) / sd).clip(-3, 3) if sd and sd > 0 else s * 0.0


def style_scores(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Bir rolün tarz puanları: satır = oyuncu (df'nin indeksi), sütun = tarz. Yetersiz veride NaN."""
    styles = STYLES[group]
    d = df[(df["Score_Group"] == group) & (df["Min"] >= MIN_MINUTES)]
    metrics = sorted({m for w in styles.values() for m in w})
    big = d["League"].map(d["League"].value_counts()) >= MIN_GROUP
    z = pd.DataFrame(index=d.index)
    for m in metrics:
        if m not in d.columns:
            z[m] = np.nan
            continue
        x = pd.to_numeric(d[m], errors="coerce").astype(float)
        if m in TEAM_METRICS:
            team = pd.to_numeric(df[m], errors="coerce").groupby(df["Squad"]).mean()
            x = x - TEAM_SHARE * d["Squad"].map(team)
        x = x - x.groupby(d["League"]).transform("mean").where(big, x.mean())
        z[m] = _z(x)
    z = z.mul(d["Min"] / (d["Min"] + SHRINK_MINUTES), axis=0)
    out = pd.DataFrame(index=d.index)
    for name, w in styles.items():
        weights = pd.Series(w)
        part = z[list(w)]
        filled = part.notna().mul(weights, axis=1).sum(axis=1)
        out[name] = (part.mul(weights, axis=1).sum(axis=1) / filled.where(filled >= MIN_WEIGHT * weights.sum()))
    out = out.where(out.notna().all(axis=1))
    out = out / out.std(ddof=0)
    return out.sub(out.mean(axis=1), axis=0)


def _with_dribbles(df: pd.DataFrame) -> pd.DataFrame:
    """Başarılı dripling skorda kullanılmadığı için işlenmiş tabloda yoktur; FotMob dosyasından eklenir."""
    if "Dribbles_p90" in df.columns:
        return df
    df = df.copy()
    df["Dribbles_p90"] = np.nan
    if os.path.exists(FOTMOB_PATH):
        fm = pd.read_csv(FOTMOB_PATH, usecols=lambda c: c in ("Row_Key", "FM_Dribbles", "FM_Min"))
        if "FM_Dribbles" in fm.columns:
            fm = fm.drop_duplicates("Row_Key").set_index("Row_Key")
            df["Dribbles_p90"] = df["Row_Key"].map(fm["FM_Dribbles"] / fm["FM_Min"].where(fm["FM_Min"] > 0) * 90.0)
    return df


def attach(df: pd.DataFrame) -> pd.DataFrame:
    """`Play_Style` (ana tarz, "Çok yönlü" ya da boş), `Play_Style_2` (ana tarza yakın ikinci tarz) ve
    `Play_Style_Scores` ({tarz: puan}) sütunlarını ekler. Skorlara dokunmaz."""
    src = _with_dribbles(df)
    first, second, detail = {}, {}, {}
    for group in STYLES:
        scores = style_scores(src, group).dropna()
        for idx, row in scores.iterrows():
            top = row.sort_values(ascending=False)
            detail[idx] = {k: round(float(v), 2) for k, v in top.items()}
            if top.iloc[0] < MIN_TOP:
                first[idx] = ALL_ROUND
                continue
            first[idx] = top.index[0]
            if top.iloc[0] - top.iloc[1] < CLEAR_GAP:
                second[idx] = top.index[1]
    out = df.copy()
    for col, values in (("Play_Style", first), ("Play_Style_2", second), ("Play_Style_Scores", detail)):
        out[col] = pd.Series(values, dtype=object).reindex(out.index)
    return out


def style_label(row) -> str:
    """Tabloda gösterilecek metin: "Pivot" ya da "Pivot / Bitirici"; bilinmiyorsa "—"."""
    a, b = row.get("Play_Style"), row.get("Play_Style_2")
    if not isinstance(a, str):
        return "—"
    return f"{a} / {b}" if isinstance(b, str) else a
