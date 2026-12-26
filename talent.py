"""
Genç yetenek keşfi: yaş grubundaki sıralama, form eğilimi ve forma payından bir gösterge.

Tek sezonluk veriyle gelecekteki gelişim tahmin edilemez; bu yüzden "Genç Yetenek Göstergesi"
bir potansiyel tahmini değil, bugünkü durumun özetidir:

    Gösterge = 0,6 × yaş grubu yüzdeliği + 0,2 × form eğilimi yüzdeliği + 0,2 × forma payı yüzdeliği

* Yaş grubu yüzdeliği: aynı roldeki (Score_Group) ve aynı yaş sınırının altındaki oyuncular
  arasında OptiScout sırası. 19 yaşındaki bir stoper 30 yaşındaki stoperlerle değil, kendi
  yaşıtlarıyla kıyaslanır.
* Form eğilimi: veri geçmişindeki (data/history) ilk ve son anlık görüntü arasındaki OptiScout
  değişimi (yalnızca o tarihlerde en az 180 dk ve arada en az 90 yeni dk oynamışsa). Oynamadan değişen
  skor, rol havuzu değiştiği içindir; form sayılmaz. Eğilimi bilinmeyen oyuncu nötr (50) sayılır.
* Forma payı: kulübünde oynanabilecek dakikaların yüzde kaçını aldığı (FBref Min%); genç oyuncuya
  hocanın verdiği güven.
"""
import numpy as np
import pandas as pd

W_AGE, W_TREND, W_SHARE = 0.6, 0.2, 0.2
TREND_MIN_MINUTES = 180
TREND_NEW_MINUTES = 90  # iki tarih arasında en az bu kadar oynamış olmalı (Oyuncu Keşfi ile aynı eşik)


def _rank_pct(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average") * 100.0


def form_trend(history: pd.DataFrame) -> pd.DataFrame:
    """Player_ID başına ilk ve son anlık görüntü arasındaki OptiScout değişimi."""
    if history is None or history.empty or history["Date"].nunique() < 2:
        return pd.DataFrame(columns=["Player_ID", "Form_Trend", "Trend_From", "Trend_To"])
    h = history[history["Min"] >= TREND_MIN_MINUTES].sort_values("Min", ascending=False)
    h = h.drop_duplicates(["Player_ID", "Date"]).sort_values("Date")
    first = h.groupby("Player_ID").first()
    last = h.groupby("Player_ID").last()
    out = pd.DataFrame({
        "Form_Trend": (last["OptiScout_Score"] - first["OptiScout_Score"]).round(1),
        "Trend_From": first["Date"], "Trend_To": last["Date"],
    })
    played = (last["Min"] - first["Min"]) >= TREND_NEW_MINUTES
    out = out[(out["Trend_From"] < out["Trend_To"]) & played]
    return out.reset_index()


def young_talents(df: pd.DataFrame, history: pd.DataFrame = None, max_age: float = 21,
                  min_minutes: float = 600, max_value_eur: float = None, roles: list = None,
                  leagues: list = None, predictions: pd.DataFrame = None) -> pd.DataFrame:
    """Genç oyuncular ve göstergeleri, göstergeye göre sıralı.

    predictions: değer modelinin tahminleri (value_model.MarketValueModel.predictions); verilirse
    Pred_Value_M ve Value_Ratio sütunları eklenir (piyasa değeri performansına göre ucuz mu?).
    """
    d = df
    if "Is_Current_Club" in d.columns:
        d = d[d["Is_Current_Club"]]
    if leagues is not None:
        d = d[d["League"].isin(leagues)]
    cohort = d[(d["Age"] <= max_age) & (d["Min"] >= min_minutes)].copy()
    if cohort.empty:
        return cohort
    cohort["Age_Group_Pct"] = cohort.groupby("Score_Group")["OptiScout_Score"].transform(_rank_pct).round(0)
    trend = form_trend(history)
    cohort = cohort.merge(trend[["Player_ID", "Form_Trend"]], on="Player_ID", how="left") if not trend.empty \
        else cohort.assign(Form_Trend=np.nan)
    trend_pct = _rank_pct(cohort["Form_Trend"]).fillna(50.0)
    share = pd.to_numeric(cohort["Min%"], errors="coerce") if "Min%" in cohort.columns else pd.Series(np.nan, index=cohort.index)
    share_pct = _rank_pct(share).fillna(50.0)
    cohort["Talent_Index"] = (W_AGE * cohort["Age_Group_Pct"] + W_TREND * trend_pct + W_SHARE * share_pct).round(1)
    if predictions is not None and not predictions.empty:
        cohort = cohort.merge(predictions[["Row_Key", "Pred_Value_M", "Value_Ratio"]], on="Row_Key", how="left")
    if roles:
        cohort = cohort[cohort["Score_Group"].isin(roles)]
    if max_value_eur is not None and "Market_Value_EUR" in cohort.columns:
        cohort = cohort[cohort["Market_Value_EUR"].isna() | (cohort["Market_Value_EUR"] <= max_value_eur)]
    return cohort.sort_values(["Talent_Index", "OptiScout_Score"], ascending=False).reset_index(drop=True)
