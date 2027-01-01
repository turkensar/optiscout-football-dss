"""
Değeri artacaklar: bir yıl içinde piyasa değerinin en az %25 artma (ve düşme) olasılığı.

Fırsat modeli (value_model.py) "bugün performansına göre ucuz mu?" sorusunu yanıtlar. Geriye dönük testte
ucuzluk, bir yıl sonraki artışı zayıf öngördü. Bu model artışı DOĞRUDAN öğrenir: 2014'ten bu yana her ocak
ayında bilinenler (yaş, değer, mevki, oynama payı, gol+asist, takımın averajı, kadronun değeri) ve bir yıl
sonraki Transfermarkt değeri (`data/growth_train.csv.gz`, scripts/build_growth_data.py; oyuncu adı yoktur).

Girdiler bilerek az: lig adı, geçmiş sezonlar ve değer geçmişi denendi; hiç görülmemiş liglerde doğruluğu
artırmadıkları için çıkarıldı. Böylece model eğitim verisinde olmayan liglerde de kullanılabilir.
Sınav sonuçları: `data/growth_report.json`.
"""

import json
import os

import numpy as np
import pandas as pd

from data_processor import TM_LIVE_PATH

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAIN_PATH = os.path.join(DATA_DIR, "growth_train.csv.gz")
REPORT_PATH = os.path.join(DATA_DIR, "growth_report.json")
FEATURES = ["Age", "LogV0", "Pos", "GA90", "Share", "TeamGD", "ClubV"]
MOVE = 0.25              # "belirgin" artış / düşüş
MIN_MINUTES = 450
MIN_VALUE_EUR = 5e5
AGE_RANGE = (16, 35)
MIN_RATE_MINUTES = 270   # gol+asist/90 için
SKIP_YEARS = (2020,)     # Ocak 2020 -> Ocak 2021: salgın indirimi, oyuncuyla ilgisi yok


def make_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=150,
                                          l2_regularization=1.0, categorical_features=[FEATURES.index("Pos")],
                                          random_state=0)


def encode(x: pd.DataFrame, positions: list) -> pd.DataFrame:
    x = x[FEATURES].copy()
    x["Pos"] = x["Pos"].map({p: float(i) for i, p in enumerate(positions)})  # bilinmeyen mevki: boş
    return x.astype(float)


def live_features(df: pd.DataFrame, season_mid: float = 2027.0) -> pd.DataFrame:
    """Uygulamanın oyuncu tablosundan eğitimdekiyle aynı tanımlı girdiler (satır indeksi korunur)."""
    num = {c: pd.to_numeric(df[c], errors="coerce") for c in ("Min", "Gls", "Ast", "+/-", "Min%", "Born", "Market_Value_EUR")}
    x = pd.DataFrame(index=df.index)
    x["Age"] = season_mid - (num["Born"] + 0.5)
    x["LogV0"] = np.log(num["Market_Value_EUR"].where(num["Market_Value_EUR"] > 0))
    x["Pos"] = df["TM_Sub_Position"]
    x["GA90"] = ((num["Gls"] + num["Ast"]) / num["Min"] * 90.0).where(num["Min"] >= MIN_RATE_MINUTES)
    x["Share"] = num["Min%"] / 100.0
    squad = df["Squad"]
    # Oyuncuların +/-'si dakika ağırlıklı toplandığında takımın maç başına averajını verir
    x["TeamGD"] = (num["+/-"].groupby(squad).transform("sum") / num["Min"].groupby(squad).transform("sum") * 90.0)
    v = num["Market_Value_EUR"]
    others = (v.groupby(squad).transform("sum") - v.fillna(0)) / (v.groupby(squad).transform("count") - v.notna())
    x["ClubV"] = np.log(others.where(others > 0))
    return x


def fresh_value(df: pd.DataFrame, live_path: str = TM_LIVE_PATH) -> pd.Series:
    """Değeri güncel (tarayıcıdan çekilen) listeden mi? Eski değerle "artar mı" sorusu sorulamaz."""
    if not os.path.exists(live_path):
        return pd.Series(False, index=df.index)
    ids = pd.read_csv(live_path, usecols=["player_id"])["player_id"].dropna()
    return pd.to_numeric(df["TM_Player_ID"], errors="coerce").isin(ids)


class GrowthModel:
    def __init__(self, train_path: str = TRAIN_PATH):
        train = pd.read_csv(train_path)
        train = train[~train["Year"].isin(SKIP_YEARS)]
        self.positions = sorted(train["Pos"].dropna().unique())
        x = encode(train, self.positions)
        from threadpoolctl import threadpool_limits  # bkz. MarketValueModel.fit
        with threadpool_limits(limits=1):
            self.up, self.down = make_model().fit(x, train["Up"]), make_model().fit(x, train["Down"])

    def predict(self, df: pd.DataFrame, live_path: str = TM_LIVE_PATH) -> pd.DataFrame:
        """Uygun oyuncular + `P_Up`, `P_Down` (0-1)."""
        x = live_features(df)
        ok = (pd.to_numeric(df["Min"], errors="coerce") >= MIN_MINUTES) & (df["Market_Value_EUR"] >= MIN_VALUE_EUR) \
            & x["Age"].between(*AGE_RANGE) & fresh_value(df, live_path)
        if "Is_Current_Club" in df.columns:
            ok &= df["Is_Current_Club"].astype(bool)
        out = df[ok].copy()
        if out.empty:
            return out.assign(P_Up=pd.Series(dtype=float), P_Down=pd.Series(dtype=float))
        z = encode(x[ok], self.positions)
        out["P_Up"] = self.up.predict_proba(z)[:, 1]
        out["P_Down"] = self.down.predict_proba(z)[:, 1]
        return out


def load_report(path: str = REPORT_PATH) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}
