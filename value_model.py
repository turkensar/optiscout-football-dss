"""
Piyasa değeri tahmini ve "değerinin altındaki oyuncu" (fırsat) tespiti.

Fikir: Oyuncunun performansından, yaşından, ligi ve rolünden "piyasa değeri ne
olmalı?" tahmin edilir. Gerçek Transfermarkt değeri tahmininin çok altında kalan,
yani performansına göre ucuz görünen oyuncular fırsat olarak listelenir.

Önemli tasarım kararları
------------------------
1. Çapraz doğrulama (out-of-fold) tahmini: Her oyuncunun tahmini, o oyuncuyu eğitimde
   hiç görmemiş bir modelden gelir. Aksi halde model, ezberlediği değeri geri verir ve
   "fırsat" sinyali kaybolur.
2. Kulüp gücü "performans değerine" bilerek KONMAZ: takım arkadaşlarının değerini eklemek hatayı
   düşürür, ama model "küçük kulüpteki iyi oyuncu ucuzdur" diye öğrenir ve tam da aranan gizli
   cevherleri ıskalar. Kulüp gücüyle ayrı bir "piyasa benzeri" tahmin de üretilir (Pred_Club_EUR);
   ikisi arasındaki fark kulübün/itibarın primidir. Fırsat tespiti performans değeriyle yapılır.
3. Tahmin modeli gradient boosting (HistGradientBoosting): yaş x performans, lig x performans
   gibi etkileşimleri yakalar. Sözleşme süresi ve FotMob/Sofascore metrikleri de girdidir
   ve dakika payı, gol/şut/dribling, boy gibi ek istatistikler de girdidir (eksik değerleri kendisi
   işler). Geçmiş iki sezonun lig dakikası ve gol+asist üretimi, kariyer dakikası ve milli takım
   turnuvası dakikası da girdidir (scripts/build_prev_seasons.py; ~14 Avrupa ligi kapsanır, diğerlerinde
   boş kalır). Aynı çapraz doğrulamada ortanca hata %54'ten %43'e indi (Aralık 2026). Takımın gücüne
   bağlı metrikler (ham +/-, takıma etki, Avrupa kupası dakikası) hatayı daha da düşürüyordu ama küçük
   kulüp oyuncusunu cezalandıracağı için performans değerine bilerek eklenmedi (Avrupa kupası dakikası
   yalnızca kulüp dahil tahminde kullanılır). Yorumlanabilir etkiler ("+10 skor puanı değeri yüzde kaç artırır?") için
   doğrusal Ridge modeli ayrıca eğitilir; doğrusal modelin hatası da karşılaştırma için raporlanır.
4. Hedef log(değer): Piyasa değerleri çok çarpık (€0.5M - €200M); hata yüzdesel ölçülür.
   €500K altındaki değerler Transfermarkt'ta kaba yuvarlandığından hata ayrıca onlarsız da verilir.
"""

import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_FEATURES = [
    "OptiScout_Score", "Attacking_Score", "Creativity_Score", "Defensive_Score",
    "Goalkeeping_Score", "Age", "Age2", "Min", "Start_Share",
]
CAT_FEATURES = ["League", "Score_Group"]
# Tahmin modelinin ek girdileri (varsa): sözleşme süresi ve FotMob/Sofascore metrikleri
CONTRACT_FEATURES = ["Contract_Years_Left", "Contract_Missing"]
EXTRA_PERF_FEATURES = [
    "FotMob_Rating", "Sofascore_Rating", "xG_p90", "xA_p90", "Chances_p90", "Box_Touches_p90",
    "Line_Breaking_p90", "Recoveries_p90", "Duels_Won_p90", "Aerials_Won_p90", "GA_non_pk_p90", "Pass_Pct",
    # Dakika payı (hocanın güveni), temel üretim, top sürme / ikili, kaleci ve fiziksel bilgi.
    # Takımın gücüne bağlı metrikler (maç başı puan, ham +/-, takıma etki) bilerek yok: küçük kulüp
    # oyuncusunu cezalandırırlar. On-Off da yok: yalnızca gürültü (bkz. data_processor.IMPACT_WEIGHTS).
    "Min%", "Mn/MP", "Gls_p90", "Ast_p90", "Sh/90", "Dribble_Pct", "Ground_Duel_Pct", "Poss_Lost_p90",
    "Final_Third_Passes_p90", "Goals_Prevented_p90", "Save%", "Discipline_Score", "TM_Height_cm",
]
# Geçmiş sezonlar (scripts/build_prev_seasons.py, transfermarkt-datasets): ~14 Avrupa ligi + milli takım.
# Kapsam dışındaki liglerden gelenlerde boş kalır; gradient boosting eksik değeri kendisi işler.
PREV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "prev_seasons.csv")
PREV_FEATURES = ["P1_Min", "P1_GA90", "P1_Apps", "P2_Min", "P2_GA90", "Career_Min", "NT_Min"]
# Avrupa kupası dakikası kulübün gücüne bağlıdır: yalnızca kulüp dahil tahminde kullanılır
CLUB_ONLY_FEATURES = ["Europe_Min"]
UNDERPRICED_RATIO = 1.5  # fırsat eşiği: tahmin, piyasa değerinin en az bu katı (geriye dönük testteki tanım)
LOW_VALUE_EUR = 5e5  # bu değerin altı Transfermarkt'ta kaba yuvarlanır; hata ayrıca onlarsız raporlanır
SUB_SCORES = ["Attacking_Score", "Creativity_Score", "Defensive_Score", "Goalkeeping_Score"]
N_FOLDS = 5
RANDOM_STATE = 42


def load_prev_seasons(path: str = PREV_PATH):
    """Geçmiş sezon özellikleri (TM oyuncu kimliğine göre) ya da dosya yoksa None."""
    try:
        p = pd.read_csv(path)
    except (OSError, ValueError):
        return None
    p["TM_Player_ID"] = pd.to_numeric(p["TM_Player_ID"], errors="coerce")
    return p.dropna(subset=["TM_Player_ID"]).drop_duplicates("TM_Player_ID")


def _prepare(df: pd.DataFrame, prev: pd.DataFrame = None) -> pd.DataFrame:
    d = df.copy()
    if prev is not None and "TM_Player_ID" in d.columns:
        d = d.drop(columns=[c for c in prev.columns if c != "TM_Player_ID" and c in d.columns])
        ids = pd.to_numeric(d["TM_Player_ID"], errors="coerce")
        d = d.assign(_tm=ids).merge(prev.rename(columns={"TM_Player_ID": "_tm"}), on="_tm", how="left")
        d = d.drop(columns="_tm").set_axis(df.index)
    d["Age2"] = d["Age"] ** 2
    d["Start_Share"] = (d["Starts"] / d["MP"].clip(lower=1)).clip(0, 1)
    # Role uygulanamayan alt skorlar (ör. kalecide hücum) nötr değerle doldurulur
    d[SUB_SCORES] = d[SUB_SCORES].fillna(50.0)
    if "Contract_Years_Left" not in d.columns:
        d["Contract_Years_Left"] = np.nan
    d["Contract_Missing"] = d["Contract_Years_Left"].isna().astype(float)
    return d


def _make_gb_model(num: list, cat: list):
    """Tahmin modeli: eksik değerleri kendisi işleyen gradient boosting (sayısallar olduğu gibi).

    Daha ağır ayar (600 tur, 31 yaprak) hatayı yalnızca 0,1 puan düşürüp eğitimi 2 kat yavaşlatıyordu.
    """
    pre = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                       min_samples_leaf=30, l2_regularization=1.0, random_state=RANDOM_STATE)
    return make_pipeline(pre, gb)


def _make_model(num: list, cat: list):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 3, 30)))


class MarketValueModel:
    def __init__(self, df: pd.DataFrame, prev_path: str = PREV_PATH):
        """`prev_path`: geçmiş sezon dosyası; None ya da dosya yoksa geçmiş sezon özellikleri kullanılmaz."""
        self.prev = load_prev_seasons(prev_path) if prev_path else None
        d = _prepare(df, self.prev)
        self.train = d[d["Market_Value_EUR"].notna() & (d["Market_Value_EUR"] > 0)].copy()
        self.y = np.log(self.train["Market_Value_EUR"])
        self.metrics = {}
        self.predictions = pd.DataFrame()
        self.effects = pd.DataFrame()
        self.pred_features = list(NUM_FEATURES)
        self.club_features = list(NUM_FEATURES)

    def fit(self) -> "MarketValueModel":
        """Tek çekirdekle eğitir: veri küçük olduğu için çok çekirdek kazandırmaz (11 sn yerine 13 sn), ama makine
        meşgulken (Streamlit Cloud gibi paylaşımlı sunucular) iş parçacıkları birbirini bekler ve 67 sn'ye çıkar.
        Tahminler birebir aynıdır."""
        from threadpoolctl import threadpool_limits  # scikit-learn ile gelir
        with threadpool_limits(limits=1):
            return self._fit()

    def _fit(self) -> "MarketValueModel":
        if len(self.train) < 50:
            raise ValueError("Model için yeterli piyasa değeri eşleşmesi yok")
        # Gruplu çapraz doğrulama: sezon içinde kulüp değiştiren oyuncunun iki kaydı aynı gruba
        # düşer; böylece model bir oyuncunun bir kaydını eğitimde görüp diğerini "hiç görmeden"
        # tahmin etmiş sayılmaz (veri sızıntısı)
        groups = self._groups()
        kf = list(GroupKFold(N_FOLDS).split(self.train, self.y, groups))
        self.pred_features = NUM_FEATURES + CONTRACT_FEATURES + [
            c for c in EXTRA_PERF_FEATURES + PREV_FEATURES
            if c in self.train.columns and self.train[c].notna().any()]
        self.club_features = self.pred_features + [
            c for c in CLUB_ONLY_FEATURES if c in self.train.columns and self.train[c].notna().any()]
        X = self.train[self.pred_features + CAT_FEATURES]

        # 1) Out-of-fold tahminler (fırsat tespiti bunlarla yapılır): gradient boosting
        oof = cross_val_predict(_make_gb_model(self.pred_features, CAT_FEATURES), X, self.y, cv=kf)
        # Karşılaştırma: doğrusal model (eski tahmin modeli) ve yalnızca lig+rol+yaş (performans yok)
        X_lin = self.train[NUM_FEATURES + CAT_FEATURES]
        oof_lin = cross_val_predict(_make_model(NUM_FEATURES, CAT_FEATURES), X_lin, self.y, cv=kf)
        ctx_num = ["Age", "Age2"]
        oof_ctx = cross_val_predict(_make_model(ctx_num, CAT_FEATURES),
                                    self.train[ctx_num + CAT_FEATURES], self.y, cv=kf)
        # 2) Kulüp gücüyle "piyasa benzeri" tahmin (kulüp gücü her katmanda yalnızca eğitim verisinden)
        oof_club = self._club_strength_oof(kf)

        def err(pred):
            return np.abs(np.exp(pred - self.y) - 1)

        big = (self.train["Market_Value_EUR"] >= LOW_VALUE_EUR).to_numpy()
        e, e_club = err(oof), err(oof_club)
        self.metrics = {
            "n_train": int(len(self.train)),
            "r2": float(r2_score(self.y, oof)),
            "median_pct_error": float(np.median(e)),
            "median_pct_error_500k": float(np.median(e[big])) if big.any() else float("nan"),
            "within_50pct": float(np.mean(e <= 0.5)),
            "r2_linear": float(r2_score(self.y, oof_lin)),
            "median_pct_error_linear": float(np.median(err(oof_lin))),
            "r2_context_only": float(r2_score(self.y, oof_ctx)),
            "r2_with_club": float(r2_score(self.y, oof_club)),
            "median_pct_error_with_club": float(np.median(e_club)),
            "prev_coverage": float(self.train["P1_Min"].notna().mean()) if "P1_Min" in self.train.columns else 0.0,
        }

        pred, pred_club = np.exp(oof), np.exp(oof_club)
        self.predictions = self.train.assign(
            Pred_Value_EUR=pred,
            Pred_Value_M=(pred / 1e6).round(1),
            Value_Ratio=(pred / self.train["Market_Value_EUR"]).round(2),
            Pred_Club_EUR=pred_club,
            Pred_Club_M=(pred_club / 1e6).round(1),
        )

        # 3) Yorumlanabilir etkiler: tüm veriyle eğitilmiş doğrusal model
        full = _make_model(NUM_FEATURES, CAT_FEATURES).fit(X_lin, self.y)
        self.effects = self._effects(full)
        return self

    def _groups(self) -> np.ndarray:
        """Çapraz doğrulama grupları: aynı kişi (Player_ID) hep aynı grupta."""
        key = "Player_ID" if "Player_ID" in self.train.columns else "Row_Key"
        if key not in self.train.columns:
            return np.arange(len(self.train))
        return pd.factorize(self.train[key])[0]

    def _club_strength_oof(self, folds) -> np.ndarray:
        """Kulüp gücü (takım arkadaşlarının ortalama log değeri) her katmanda YALNIZCA eğitim
        verisinden hesaplanır; test oyuncusunun kendi değeri hiçbir aşamada kullanılmaz."""
        squads = self.train["Squad"].to_numpy()
        y = self.y.to_numpy()
        out = np.full(len(y), np.nan)
        for tr, te in folds:
            ytr = pd.Series(y[tr])
            g = ytr.groupby(squads[tr])
            s, n = g.transform("sum").to_numpy(), g.transform("count").to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                loo = np.where(n > 1, (s - y[tr]) / (n - 1), np.nan)
            club_tr = np.where(np.isnan(loo), ytr.mean(), loo)
            means = ytr.groupby(squads[tr]).mean()
            club_te = pd.Series(squads[te]).map(means).fillna(ytr.mean()).to_numpy()
            feats = self.club_features + CAT_FEATURES
            Xtr = self.train.iloc[tr][feats].assign(Club_Strength=club_tr)
            Xte = self.train.iloc[te][feats].assign(Club_Strength=club_te)
            m = _make_gb_model(self.club_features + ["Club_Strength"], CAT_FEATURES).fit(Xtr, y[tr])
            out[te] = m.predict(Xte)
        return out

    def _effects(self, model) -> pd.DataFrame:
        """Katsayıları yüzdesel etkiye çevirir: değer kaç kat/yüzde değişir."""
        pre, ridge = model.steps[0][1], model.steps[1][1]
        scaler = pre.named_transformers_["num"]
        coefs = ridge.coef_
        num_coef = dict(zip(NUM_FEATURES, coefs[: len(NUM_FEATURES)] / scaler.scale_))
        # Not: Alt skorlar, dakika ve ilk 11 oranı birbiriyle güçlü ilişkili olduğundan
        # tek tek katsayıları yanıltıcı işaret alabilir (çoklu doğrusallık); bu yüzden
        # yalnızca bağımsız yorumlanabilen etkenler raporlanır.
        rows = [
            {"Etken": "+10 OptiScout puanı", "Etki_%": (np.exp(10 * num_coef["OptiScout_Score"]) - 1) * 100},
        ]
        # Yaş: karesel terim nedeniyle 22 ve 30 yaş, 26 yaşa göre
        for age in (22, 30):
            delta = num_coef["Age"] * (age - 26) + num_coef["Age2"] * (age ** 2 - 26 ** 2)
            rows.append({"Etken": f"{age} yaş (26 yaşa göre)", "Etki_%": (np.exp(delta) - 1) * 100})
        # Lig: ortalama lige göre prim
        cat_names = pre.named_transformers_["cat"].get_feature_names_out(CAT_FEATURES)
        cat_coef = pd.Series(coefs[len(NUM_FEATURES):], index=cat_names)
        leagues = cat_coef[cat_coef.index.str.startswith("League_")]
        for name, c in (leagues - leagues.mean()).items():
            rows.append({"Etken": f"Lig: {name.replace('League_', '')}", "Etki_%": (np.exp(c) - 1) * 100})
        return pd.DataFrame(rows).assign(**{"Etki_%": lambda x: x["Etki_%"].round(1)})

    def opportunities(
        self,
        min_value_eur: float = 1e6,
        min_minutes: int = 450,
        performance_quantile: float = 0.75,
        max_age: float = 40,
        roles: list = None,
        top_n: int = 25,
        leagues: list = None,
        contract_statuses: list = None,
        min_ratio: float = UNDERPRICED_RATIO,
    ) -> pd.DataFrame:
        """
        Fırsat oyuncuları: rolünde üst dilimde performans gösteren (varsayılan: rol içi
        en iyi %25) ama piyasa değeri tahminin çok altında kalan oyuncular.
        `min_value_eur` çok düşük ve güvenilmez değerleri (ör. €200K) dışlar.
        `min_ratio`: tahmin / gerçek değer en az bu kadar olmalı (yuvarlanmamış oranla). 0 verilirse
        ucuz olmayanlar da döner. Kulübünden ayrılmış oyuncunun eski kulüp satırı listeye girmez.
        """
        p = self.predictions
        threshold = p.groupby("Score_Group")["OptiScout_Score"].transform(
            lambda s: s.quantile(performance_quantile)
        )
        mask = (
            (p["Market_Value_EUR"] >= min_value_eur)
            & (p["Min"] >= min_minutes)
            & (p["Age"] <= max_age)
            & (p["OptiScout_Score"] >= threshold)
        )
        if min_ratio > 0:
            mask &= p["Pred_Value_EUR"] / p["Market_Value_EUR"] >= min_ratio
        if "Is_Current_Club" in p.columns:
            mask &= p["Is_Current_Club"].astype(bool)
        if roles:
            mask &= p["Score_Group"].isin(roles)
        # Bütün filtreler sıralamadan ÖNCE uygulanır: aksi halde dünya genelindeki ilk N'e
        # giremeyen ama kendi liginde çok iyi fırsat olan oyuncular kaybolur
        if leagues is not None:
            mask &= p["League"].isin(leagues)
        if contract_statuses is not None and "Contract_Status" in p.columns:
            mask &= p["Contract_Status"].isin(contract_statuses)
        return p[mask].sort_values("Value_Ratio", ascending=False).head(top_n)
