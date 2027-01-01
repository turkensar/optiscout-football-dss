import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


class PlayerSimilarityEngine:
    """
    Seçilen hedef oyuncunun oyun stiline (Ağırlıklı Kosinüs Benzerliği) ve
    kalite/üretim seviyesine (Ağırlıklı Standart Öklid / RBF Yakınlığı) en çok
    benzeyen alternatif / fırsat oyuncuları Hibrit Benzerlik ile bulur.
    Adaylar hedefin rol grubundan (ör. kanat, bek) seçilir; FBref'in "MF"
    dediği bir kanat da kanatlarla kıyaslanır.

    Oyuncular isimle değil `Row_Key` (isim | doğum yılı | kulüp) ile seçilir;
    çünkü veri setinde aynı isimli farklı oyuncular ve sezon içinde transfer
    olup iki satırda görünen oyuncular bulunur.
    """

    # FBref temel metrikleri + FotMob gelişmiş metrikleri (xG, xA, ceza sahası teması, çizgi
    # kıran pas, top kazanma...) ve Sofascore metrikleri (ikili mücadele, hava topu, son üçte
    # birde pas). FotMob verisi olmayan oyuncuda bu metrikler aday havuzunun
    # medyanıyla doldurulur (nötr), 0 sayılmaz.
    POSITION_FEATURES = {
        "FW": [
            "NPG_adj", "Ast_adj", "GA_non_pk_adj", "Sh_adj", "SoT_adj",
            "G_Sh_adj", "Crs_adj", "Fld_adj", "Def_Actions_adj",
            "npxG_adj", "xA_adj", "Box_Touches_adj", "Chances_adj", "Poss_Won_Att3rd_adj",
            "Aerials_Won_adj",
        ],
        "MF": [
            "NPG_adj", "Ast_adj", "GA_non_pk_adj", "Sh_adj", "Crs_adj",
            "Fld_adj", "TklW_adj", "Int_adj", "Def_Actions_adj",
            "npxG_adj", "xA_adj", "Chances_adj", "Line_Breaking_adj", "Box_Touches_adj",
            "Recoveries_adj", "Poss_Won_Att3rd_adj", "Duels_Won_adj", "Final_Third_Passes_adj",
        ],
        "DF": [
            "TklW_adj", "Int_adj", "Def_Actions_adj", "Crs_adj",
            "Ast_adj", "NPG_adj", "Fld_adj", "Fls_adj",
            "xA_adj", "Line_Breaking_adj", "Recoveries_adj", "Duels_Won_adj", "Aerials_Won_adj",
        ],
        "GK": [
            "SavePct_adj", "CSPct_adj", "GA90_adj", "Saves_adj", "Goals_Prevented_adj",
        ],
    }

    # Çoklu doğrusal bağlantıyı (multicollinearity) dengelemek için metrik ağırlıkları.
    # Birbirini tekrar eden metrikler yarım ağırlık alır, böylece aynı bilgi profili
    # birden çok kez çekmez:
    # - Bitiricilik/şut: NPG (penaltısız gol), GA_non_pk (gol+asist), Sh, SoT birbirine çok bağlı.
    # - Savunma: Def_Actions = TklW + Int; üçü tam ağırlıkta savunmayı 3 kez sayardı.
    # - FotMob: xA ile asist, yaratılan şans ile xA, top kazanma ile savunma aksiyonu örtüşür.
    POSITION_WEIGHTS = {
        "FW": {"NPG_adj": 0.50, "GA_non_pk_adj": 0.50, "Sh_adj": 0.50, "SoT_adj": 0.50,
               "Ast_adj": 0.50, "xA_adj": 0.75, "Chances_adj": 0.50},
        "MF": {"NPG_adj": 0.50, "GA_non_pk_adj": 0.50, "Sh_adj": 0.50, "TklW_adj": 0.50, "Int_adj": 0.50,
               "Ast_adj": 0.50, "xA_adj": 0.75, "Chances_adj": 0.50, "npxG_adj": 0.75, "Recoveries_adj": 0.75},
        "DF": {"TklW_adj": 0.50, "Int_adj": 0.50, "xA_adj": 0.50, "Recoveries_adj": 0.75},
        "GK": {},
    }

    # Rol grubu -> kullanilacak ozellik seti ve "rolu bilinmeyen" oyuncularin
    # aday havuzuna katilacagi FBref genis mevkileri
    ROLE_FEATURES = {
        "GK": "GK", "CB": "DF", "FB": "DF", "DM": "MF", "CM": "MF",
        "AM": "MF", "W": "FW", "ST": "FW",
    }
    ROLE_BROAD_POOL = {
        "GK": ["GK"], "CB": ["DF"], "FB": ["DF", "MF"], "DM": ["MF"], "CM": ["MF"],
        "AM": ["MF", "FW"], "W": ["MF", "FW"], "ST": ["FW"],
    }

    # Koridor: hangi kanatta oynadığı. Stoper, merkez orta saha, forvet ve kalecide yoktur.
    SIDES = {"Left Winger": "left", "Left Midfield": "left", "Left-Back": "left",
             "Right Winger": "right", "Right Midfield": "right", "Right-Back": "right"}
    PREFERENCES = ("any", "prefer", "only")
    MISMATCH = 0.85   # "prefer": tersi olan adayın sıralama çarpanı
    UNKNOWN = 0.93    # "prefer": bilgisi olmayan adayın çarpanı (ikisinin ortası)

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    @staticmethod
    def default_foot_mode(score_group) -> str:
        """Ayak kanat, bek ve stoperde belirleyicidir; diğer rollerde istenmedikçe hesaba katılmaz."""
        return "prefer" if score_group in ("W", "FB", "CB") else "any"

    @classmethod
    def _preference_factor(cls, target, values: pd.Series, mode: str) -> pd.Series:
        """Sıralama çarpanı: eşleşen 1, ters MISMATCH, bilinmeyen UNKNOWN; "only"de eşleşmeyen 0.
        Hedefin bilgisi yoksa ya da "both" ise tercih uygulanmaz; çift ayaklı aday her ayağa uyar."""
        if mode not in cls.PREFERENCES:
            raise ValueError(f"tercih {cls.PREFERENCES} olmali: {mode}")
        one = pd.Series(1.0, index=values.index)
        if mode == "any" or target not in ("left", "right"):
            return one
        ok = values.isin([target, "both"])
        if mode == "only":
            return one.where(ok, 0.0)
        return one.where(ok, cls.MISMATCH).where(values.notna(), cls.UNKNOWN)

    def _get_feature_weights(self, pos_key: str, features: list) -> np.ndarray:
        """Seçili pozisyon grubu için metrik ağırlık vektörünü döndürür."""
        weight_map = self.POSITION_WEIGHTS.get(pos_key, {})
        return np.array([weight_map.get(f, 1.0) for f in features], dtype=float)

    def find_similar_players(
        self,
        target_key: str,
        top_n: int = 10,
        max_age: float = 40.0,
        leagues: list = None,
        exclude_same_squad: bool = True,
        style_weight: float = 0.65,
        level_weight: float = 0.35,
        gamma: float = 0.25,
        style_fit: dict = None,
        team_style_weight: float = 0.0,
        side: str = "any",
        foot: str = "any",
        current_only: bool = True,
        same_play_style: bool = False,
    ) -> pd.DataFrame:
        """
        Hibrit `Similarity_Score` (-100 ile 100 arası):
        - `Style_Score`: ağırlıklı kosinüs benzerliği x 100 (oyun stili / profilin yönü).
        - `Level_Score`: ağırlıklı ortalama kare z-mesafesi üzerinden RBF çekirdeği
          x 100 (kalite / üretim hacminin yakınlığı).
        - Benzerlik = kosinüs x (style_weight + level_weight x seviye). Seviye, stili
          toplamaya değil ÇARPAN olarak girer: profili ilgisiz (kosinüs ~0) bir oyuncu
          sırf seviyesi yakın diye yüksek puan alamaz ve skor 0 civarında sıçramaz.
          Her alanda +1σ olan bir oyuncu ile +3σ olan bir yıldız aynı yönde olsalar bile
          %100 yerine ~%78 benzer çıkar. Zıt profillerde (kosinüs < 0) skor kosinüstür.

        `style_fit` (kulüp -> 0-1, hedef oyuncunun kulübüne takım stili uyumu) ve
        `team_style_weight` verilirse sıralama, benzerlik x (1 + ağırlık·(uyum − 0.5)) ile
        yapılır; benzer oynayan takımlardaki adaylar hafifçe öne çıkar. Benzerlik skoru
        değişmez; "Team_Style_Fit" sütunu eklenir.

        `side` (kanat yönü) ve `foot` (baskın ayak) tercihi: "any" fark etmez, "prefer" aynısı öne
        çıkar, "only" yalnızca aynısı. Yön kanat ve bekte, ayak bütün rollerde anlamlıdır. Benzerlik
        skoru yine değişmez, yalnızca sıralama ve süzme etkilenir. `current_only`: oyuncunun ayrıldığı
        kulüpteki satırı önerilmez. `same_play_style`: yalnızca hedefle aynı ana oyun tarzındakiler
        (bkz. tactical_role.py); hedefin belirgin bir tarzı yoksa uygulanmaz.
        """
        if style_weight < 0 or level_weight < 0 or style_weight + level_weight <= 0:
            raise ValueError("style_weight ve level_weight negatif olamaz, toplamlari pozitif olmali")
        total_w = style_weight + level_weight
        style_weight, level_weight = style_weight / total_w, level_weight / total_w
        if target_key not in self.df["Row_Key"].values:
            raise ValueError(f"Oyuncu bulunamadı: {target_key}")

        target_row = self.df[self.df["Row_Key"] == target_key].iloc[0]
        group = target_row.get("Score_Group", target_row["Primary_Pos"])

        if group in self.ROLE_FEATURES:
            pos_key = self.ROLE_FEATURES[group]
            # Rolü bilinen hedef: aynı rol grubundakiler + rolü bilinmeyen uygun oyuncular
            features = self.POSITION_FEATURES[pos_key]
            unknown_role = ~self.df["Score_Group"].isin(self.ROLE_FEATURES.keys())
            pool_mask = (self.df["Score_Group"] == group) | (
                unknown_role & self.df["Primary_Pos"].isin(self.ROLE_BROAD_POOL[group])
            )
        else:
            pos_key = target_row["Primary_Pos"]
            # Rolü bilinmeyen hedef: FBref ana mevkisindeki tüm oyuncular
            features = self.POSITION_FEATURES[pos_key]
            pool_mask = self.df["Primary_Pos"] == pos_key

        features = [f for f in features if f in self.df.columns]
        pos_df = self.df[pool_mask].copy().reset_index(drop=True)

        # 1. Z-Score (StandardScaler) ile tüm metrikleri aynı ölçeğe getir
        scaler = StandardScaler()
        feat = pos_df[features]
        z_matrix = scaler.fit_transform(feat.fillna(feat.median()).fillna(0.0))

        # 2. Çoklu doğrusal bağlantı (multicollinearity) ağırlıklarını uygula
        weights = self._get_feature_weights(pos_key, features)
        sqrt_w = np.sqrt(weights)
        weighted_z_matrix = z_matrix * sqrt_w

        target_idx = pos_df.index[pos_df["Row_Key"] == target_key][0]
        target_vec_weighted = weighted_z_matrix[target_idx].reshape(1, -1)
        target_vec_z = z_matrix[target_idx].reshape(1, -1)

        # 3. Stil Benzerliği: Ağırlıklı Kosinüs Benzerliği
        cos_sim = cosine_similarity(target_vec_weighted, weighted_z_matrix).flatten()

        # 4. Seviye (Kalite) Benzerliği: Ağırlıklı Ortalama Karekök Z-Mesafesi (WRMSD) + RBF
        diff_sq = (z_matrix - target_vec_z) ** 2
        wrmsd_sq = np.sum(diff_sq * weights, axis=1) / np.sum(weights)
        level_sim = np.exp(-gamma * wrmsd_sq)

        # 5. Hibrit Benzerlik Skoru: seviye, pozitif kosinüsü ölçekleyen bir çarpandır.
        # Kosinüs 0'a yaklaştıkça skor da sürekli biçimde 0'a iner (eşik sıçraması yok).
        hybrid_sim = np.where(
            cos_sim > 0.0,
            cos_sim * (style_weight + level_weight * level_sim),
            cos_sim,
        )

        pos_df["Style_Score"] = (cos_sim * 100.0).round(1)
        pos_df["Level_Score"] = (level_sim * 100.0).round(1)
        pos_df["Similarity_Score"] = (hybrid_sim * 100.0).round(1)

        # Hedef oyuncunun kendisini (diğer kulüpteki satırı dahil) çıkar, filtreleri uygula
        results = pos_df[pos_df["Player_ID"] != target_row["Player_ID"]].copy()
        results = results[results["Age"] <= max_age]

        # None -> lig filtresi yok; boş liste -> hiç lig seçilmemiş, sonuç da boş
        if leagues is not None:
            results = results[results["League"].isin(leagues)]

        if exclude_same_squad:
            results = results[results["Squad"] != target_row["Squad"]]

        if current_only and "Is_Current_Club" in results.columns:
            results = results[results["Is_Current_Club"].astype(bool)]

        style = target_row.get("Play_Style")
        if same_play_style and isinstance(style, str) and style != "Çok yönlü":
            results = results[results["Play_Style"] == style]

        pref = pd.Series(1.0, index=results.index)
        if "TM_Sub_Position" in results.columns:
            pref *= self._preference_factor(self.SIDES.get(target_row.get("TM_Sub_Position")),
                                            results["TM_Sub_Position"].map(self.SIDES), side)
        if "TM_Foot" in results.columns:
            pref *= self._preference_factor(target_row.get("TM_Foot"), results["TM_Foot"], foot)
        results, pref = results[pref > 0].copy(), pref[pref > 0]

        results["Team_Style_Fit"] = pd.to_numeric(results["Squad"].map(style_fit or {}), errors="coerce")
        mult = pref * (1.0 + team_style_weight * (results["Team_Style_Fit"].fillna(0.5) - 0.5))
        results["_rank"] = np.where(results["Similarity_Score"] > 0,
                                    results["Similarity_Score"] * mult, results["Similarity_Score"])
        # Sezon içinde kulüp değiştiren oyuncu iki kez önerilmesin: kişi başına en iyi satır
        results = results.sort_values(by=["_rank", "OptiScout_Score"], ascending=[False, False])
        if "Player_ID" in results.columns:
            results = results.drop_duplicates("Player_ID")
        return results.head(top_n).drop(columns="_rank")
