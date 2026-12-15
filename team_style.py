"""
Takım oyun stili ve iki takım arasındaki stil benzerliği.

Veri: data/team_style.csv (scripts/update_team_style.py, kaynak FotMob).

Stil profili, her takımın KENDİ LİGİNE GÖRE z-skorlarından oluşur: Süper Lig'de topu
rakibine bırakmayan bir takım, Hollanda'da aynı rolü oynayan takımla eşleşir. Böylece
"ligindeki rakipleri kapanıp savunma yapan, topa sahip olan takım" gibi bir rol, ligin
seviyesinden bağımsız biçimde karşılaştırılır.

Özellikler (ağırlık):
- Topa sahip olma (2.0)
- xG payı = xG / (xG + yenen xG) (1.5). xG verilmeyen liglerde isabetli şut payı yerine
  gol payı kullanılır.
- Rakip ceza sahasında maç başı topla buluşma (1.5)
- Maç başı isabetli pas (1.0)
- Uzun top oranı = uzun top / isabetli pas (0.7): direkt oyun mu, kısa pas mı
- Son üçte birde top kazanma (1.0): önde pres
- Top kapma + araya girme (0.7): savunmada geçirilen zaman
- İsabetli orta (0.5)

Uyum (0-1): iki profil arasındaki ağırlıklı ortalama kare farkın RBF çekirdeği,
exp(-0.5·d²). Aynı profil 1; ortalama bir fark (d≈1) ~0.6; zıt stiller ~0.1.
"""

import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEAM_STYLE_PATH = os.path.join(BASE_DIR, "data", "team_style.csv")

FEATURES = {
    "Poss": ("Topa sahip olma", 2.0),
    "xG_Share": ("xG payı", 1.5),
    "Box_Touches_pm": ("Rakip ceza sahasında topla buluşma", 1.5),
    "Acc_Pass_pm": ("İsabetli pas", 1.0),
    "Long_Ratio": ("Uzun top oranı", 0.7),
    "Poss_Won_Att3rd_pm": ("Önde top kazanma", 1.0),
    "Def_Actions_pm": ("Top kapma + araya girme", 0.7),
    "Crosses_pm": ("İsabetli orta", 0.5),
}


def build_profiles(raw: pd.DataFrame) -> pd.DataFrame:
    """Ham FotMob takım sayılarından maç başı özellikleri ve lig içi z-skorlarını üretir."""
    d = raw[raw["Squad"].notna()].copy()
    m = d["Matches"].replace(0, np.nan)
    xg_share = d["xG"] / (d["xG"] + d["xGA"])
    goal_share = d["Goals_pm"] / (d["Goals_pm"] + d["GA_pm"])
    d["xG_Share"] = xg_share.fillna(goal_share)
    d["Box_Touches_pm"] = d["Box_Touches"] / m
    d["Long_Ratio"] = d["Long_Balls_pm"] / d["Acc_Pass_pm"]
    d["Def_Actions_pm"] = d["Tkl_pm"] + d["Int_pm"]
    feats = list(FEATURES)

    def z(s):
        sd = s.std()
        return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * np.nan
    zs = d.groupby("League_Folder")[feats].transform(z)
    zs.columns = [f"z_{c}" for c in feats]
    out = pd.concat([d[["League_Folder", "Squad", "FotMob_Team", "Matches"] + feats], zs], axis=1)
    # Aynı FBref adı iki ligde olabilir (ör. "Arsenal"): anahtar lig + kulüp
    return out.drop_duplicates(["League_Folder", "Squad"]).reset_index(drop=True)


class TeamStyle:
    def __init__(self, path: str = TEAM_STYLE_PATH, raw: pd.DataFrame = None):
        if raw is None:
            raw = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        self.profiles = build_profiles(raw) if not raw.empty else pd.DataFrame()
        feats = list(FEATURES)
        self.weights = np.array([FEATURES[f][1] for f in feats])
        if self.profiles.empty:
            self._z = np.zeros((0, len(feats)))
            self._index = {}
        else:
            self._z = self.profiles[[f"z_{f}" for f in feats]].to_numpy(dtype=float)
            # Kulüp adı -> satır; aynı ad birden fazla ligdeyse ilki (nadir)
            self._index = {}
            for i, sq in enumerate(self.profiles["Squad"]):
                self._index.setdefault(sq, i)

    @property
    def available(self) -> bool:
        return not self.profiles.empty

    def _dist(self, v: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Ağırlıklı ortalama kare fark; eksik özellikler (NaN) dışarıda bırakılır."""
        diff = (M - v) ** 2
        ok = ~np.isnan(diff)
        w = np.where(ok, self.weights, 0.0)
        num = np.nansum(np.where(ok, diff, 0.0) * w, axis=1)
        den = w.sum(axis=1)
        return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)

    def fit(self, target_squad: str, squads) -> pd.Series:
        """Her kulübün `target_squad`'a stil uyumu (0-1). Verisi olmayan kulüp NaN."""
        squads = pd.Index(squads)
        if target_squad not in self._index:
            return pd.Series(np.nan, index=squads)
        v = self._z[self._index[target_squad]]
        idx = np.array([self._index.get(s, -1) for s in squads])
        out = np.full(len(squads), np.nan)
        have = idx >= 0
        if have.any():
            d2 = self._dist(v, self._z[idx[have]])
            out[have] = np.exp(-0.5 * d2)
        return pd.Series(out, index=squads)

    def fit_map(self, target_squad: str) -> dict:
        """Tüm kulüpler için uyum sözlüğü (önbelleğe alınabilir, MILP'e hızlı girdi)."""
        if not self.available:
            return {}
        s = self.fit(target_squad, self.profiles["Squad"].unique())
        return s.dropna().to_dict()

    def twins(self, squad: str, k: int = 10, other_leagues_only: bool = False) -> pd.DataFrame:
        """`squad`'a stilce en yakın k takım."""
        if squad not in self._index:
            return pd.DataFrame()
        p = self.profiles.copy()
        p["Style_Fit"] = self.fit(squad, p["Squad"]).to_numpy()
        own_league = p.loc[self._index[squad], "League_Folder"]
        p = p[p["Squad"] != squad]
        if other_leagues_only:
            p = p[p["League_Folder"] != own_league]
        return p.sort_values("Style_Fit", ascending=False).head(k)

    def profile(self, squad: str) -> pd.Series:
        if squad not in self._index:
            return pd.Series(dtype=float)
        return self.profiles.loc[self._index[squad]]


def style_multiplier(fit: pd.Series, weight: float) -> pd.Series:
    """Uyum (0-1) -> skor çarpanı. 0.5 nötr; weight=0.2 iken tam uyum ×1.10, zıt stil ×0.90.
    Verisi olmayan kulüp nötr (×1)."""
    return 1.0 + weight * (fit.fillna(0.5) - 0.5)
