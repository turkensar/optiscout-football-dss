"""
Değer modelinin geriye dönük testi: modelin "ucuz" dediği oyuncuların değeri sonra gerçekten arttı mı?

İki ayrı sınav yapılır; sonuç `data/backtest_report.json` ve `.md` dosyalarına yazılır (yalnızca özet
tablolar; oyuncu bazında ham veri repoya girmez).

A) Bir yıl sonrası (3 sezon, 12 Avrupa ligi): 1 Temmuz'da, o güne kadar bilinen bilgiyle değer tahmini
   yapılır ve oyuncunun BİR YIL SONRAKİ Transfermarkt değerine bakılır. "Basit" model yalnızca yaş,
   dakika, gol+asist gibi temel bilgileri; "gelişmiş" model bunlara ek olarak FotMob metriklerini
   (reyting, xG, xA, pas, dribling...) kullanır. Yaz güncellemesi sezonu zaten fiyatlamıştır; bu yüzden
   zor olan sınav budur.
B) Bir sonraki güncelleme (canlı modelin özellikleri): yaz değerleri + sonbahar performansıyla tahmin
   yapılır ve Transfermarkt'ın kış güncellemesine bakılır. "Model, piyasa güncellenmeden önce doğru yönü
   görebiliyor mu?" sorusudur.

Kullanım (birkaç dakika sürer, ağ gerekir):
    python scripts/backtest.py
    python scripts/backtest.py --only year            # yalnızca A
    python scripts/backtest.py --tm-dir indirilen/    # Transfermarkt tabloları yerelden okunur

B sınavı yalnızca performans verisi değer çekiminden ÖNCEKİ tarihliyse geçerlidir. Bu yüzden FBref, FotMob
ve Sofascore dosyaları güncel halleriyle değil, ilk değer çekiminin yapıldığı gün depoda duran sürümleriyle
okunur (git geçmişi gerekir); lig tarihleri ayrıca denetlenir. Rapor kullanılan commit'i yazar.
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from i18n import T, decimal, get_language, set_language  # noqa: E402

DATA_DIR = os.path.join(BASE_DIR, "data")
R2 = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
SEASONS_PATH = os.path.join(DATA_DIR, "fotmob_history_seasons.json")
JSON_PATH = os.path.join(DATA_DIR, "backtest_report.json")
MD_PATH = os.path.join(DATA_DIR, "backtest_report.md")
LIGHT_PATH = "data/players_data_light-2026_2027.csv"

MIN_VALUE_EUR = 5e5      # altındaki değerler kaba yuvarlanır
MIN_MINUTES = 900
MOVE = 0.25              # "belirgin" değer artışı / düşüşü
VALUE_WINDOW_DAYS = 200  # bir tarihteki değer: en fazla bu kadar eski son kayıt
Q_LABELS = ["1 (en pahalı)", "2", "3", "4", "5 (en ucuz)"]
BASIC = ["Age", "Age2", "P1_Min", "P1_GA90", "P1_Apps", "P1_MnMP", "P2_Min", "P2_GA90", "P2_MnMP",
         "Career_Min", "NT_Min", "Height"]
CAT = ["League", "Pos"]


# ---------------------------------------------------------------- istatistik yardımcıları
def ols_effect(d: pd.DataFrame, y: str, x: str, controls: list, cats: list) -> dict:
    """y ~ x + kontroller; x'in etkisi ve değişen varyansa dayanıklı (HC1) t değeri."""
    d = d.dropna(subset=[y, x] + controls)
    dummies = [pd.get_dummies(d[c].astype(str), drop_first=True, dtype=float) for c in cats]
    X = np.column_stack([np.ones(len(d)), d[x].to_numpy(float), d[controls].to_numpy(float)]
                        + [m.to_numpy() for m in dummies])
    yv = d[y].to_numpy(float)
    inv = np.linalg.pinv(X.T @ X)
    beta = inv @ X.T @ yv
    e = yv - X @ beta
    cov = inv @ ((X * e[:, None] ** 2).T @ X) @ inv * len(d) / (len(d) - X.shape[1])
    return {"effect": round(float(beta[1]), 4), "t": round(float(beta[1] / np.sqrt(cov[1, 1])), 1), "n": int(len(d))}


def summarize(chg: pd.Series) -> dict:
    return {"n": int(len(chg)), "median": round(float(chg.median()), 3),
            "up": round(float((chg >= MOVE).mean()), 3), "down": round(float((chg <= -MOVE).mean()), 3)}


def quintiles(d: pd.DataFrame, group: str = None) -> list:
    """Fırsat katsayısına göre beş eşit grup (varsa her kohort kendi içinde) ve değer değişimleri."""
    def cut(s):
        return pd.qcut(s.rank(method="first"), 5, labels=False)
    q = d.groupby(group)["Ratio"].transform(cut) if group else cut(d["Ratio"])
    return [{"group": Q_LABELS[i], "ratio": round(float(d.loc[q == i, "Ratio"].median()), 2),
             **summarize(d.loc[q == i, "Chg"])} for i in range(5)]


def values_at(val: pd.DataFrame, when: pd.Timestamp) -> pd.Series:
    """Oyuncu -> `when` tarihindeki son değeri (sonraki kayıtlar görülmez)."""
    d = val[(val["date"] <= when) & (val["date"] >= when - pd.Timedelta(days=VALUE_WINDOW_DAYS))]
    return d.sort_values("date").drop_duplicates("player_id", keep="last").set_index("player_id")["market_value_in_eur"]


def _add_change(d: pd.DataFrame) -> pd.DataFrame:
    d["Chg"] = d["V1"] / d["V0"] - 1
    d["LogChg"] = np.log(d["V1"] / d["V0"])
    d["LogV0"] = np.log(d["V0"])
    d["AgeBand"] = pd.cut(d["Age"], [0, 21, 25, 29, 60], labels=["<=21", "22-25", "26-29", "30+"]).astype(str)
    return d


# ---------------------------------------------------------------- A) bir yıl sonrası
def load_tm(tm_dir: str = None) -> dict:
    root = tm_dir or R2
    def path(n):
        return os.path.join(root, n) if tm_dir else f"{root}/{n}"
    app = pd.read_csv(path("appearances.csv.gz"), usecols=["game_id", "player_id", "player_name", "date",
                                                           "competition_id", "goals", "assists", "minutes_played"])
    games = pd.read_csv(path("games.csv.gz"), usecols=["game_id", "season", "competition_type"])
    app = app.merge(games, on="game_id")
    app["date"] = pd.to_datetime(app["date"])
    app["ga"] = app["goals"] + app["assists"]
    val = pd.read_csv(path("player_valuations.csv.gz"), parse_dates=["date"])
    players = pd.read_csv(path("players.csv.gz"), parse_dates=["date_of_birth"]).set_index("player_id")
    return {"app": app, "val": val, "players": players}


def fetch_fotmob_history(season: int) -> pd.DataFrame:
    from scripts.update_fotmob_players import fetch_league_players
    with open(SEASONS_PATH, encoding="utf-8") as f:
        leagues = json.load(f)["leagues"]
    frames = []
    for cfg in leagues.values():
        d = fetch_league_players(cfg["fotmob"], cfg["seasons"][str(season)])
        if d.empty:
            print(f"UYARI: FotMob {cfg['tm']} {season} boş")
            continue
        frames.append(d.assign(comp=cfg["tm"]))
    fm = pd.concat(frames, ignore_index=True)
    rate = [c for c in fm.columns if c.endswith("_Pct") or c in ("FM_Rating", "FM_Acc_Pass_p90")]
    for c in fotmob_cols(fm):
        if c not in rate:
            fm[c] = fm[c] / fm["FM_Min"].clip(lower=1) * 90
    return fm


def fotmob_cols(fm: pd.DataFrame) -> list:
    """Gelişmiş modelin FotMob girdileri. Yalnızca profilde gösterilen ayrıntılar (FOTMOB_DETAIL) skorda ve
    canlı modelde olmadığı için burada da yoktur."""
    from data_processor import FOTMOB_DETAIL
    return [c for c in fm.columns if c.startswith("FM_") and c not in ("FM_Min", "FM_MP", "FM_Pen_Goals", *FOTMOB_DETAIL)]


def match_fotmob(fm: pd.DataFrame, app: pd.DataFrame, season: int) -> pd.Series:
    """FotMob satırı -> Transfermarkt oyuncu no: aynı ligde isim benzerliği + dakika yakınlığı."""
    from scipy.optimize import linear_sum_assignment
    from scripts.build_market_values import name_score, normalize
    lg = app[(app["season"] == season) & (app["competition_type"] == "domestic_league")]
    tm = lg.groupby(["competition_id", "player_id"]).agg(m=("minutes_played", "sum"),
                                                         name=("player_name", "first")).reset_index()
    out = pd.Series(np.nan, index=fm.index)
    for comp, f in fm.groupby("comp"):
        t = tm[tm["competition_id"] == comp].reset_index(drop=True)
        tn, mins = [normalize(str(x)) for x in t["name"]], t["m"].to_numpy(float)
        score = np.zeros((len(f), len(t)))
        for i, (name, m) in enumerate(zip((normalize(str(x)) for x in f["FotMob_Name"]), f["FM_Min"].fillna(0))):
            gap = np.abs(mins - m)
            for k in np.where(gap <= max(1200, 0.5 * m))[0]:
                if name == tn[k]:
                    s = 1.0
                else:  # isim tam tutmuyorsa dakika da neredeyse aynı olmalı
                    s = name_score(name, tn[k])[1] if gap[k] <= max(150, 0.10 * m) else 0
                if s >= 0.8:
                    score[i, k] = s - gap[k] / 5000
        for i, k in zip(*linear_sum_assignment(-score)):
            if score[i, k] >= 0.7:
                out[f.index[i]] = t["player_id"][k]
    return out


def cohort(tm: dict, season: int, fm: pd.DataFrame) -> pd.DataFrame:
    """`season` bittikten sonraki 1 Temmuz'da bilinenler + bir yıl sonraki değer (V1)."""
    app, players = tm["app"], tm["players"]
    t0, t1 = pd.Timestamp(f"{season + 1}-07-01"), pd.Timestamp(f"{season + 2}-06-30")
    league = app["competition_type"] == "domestic_league"

    def block(s, pre):
        g = app[league & (app["season"] == s)].groupby("player_id")
        m = g["minutes_played"].sum()
        return pd.DataFrame({f"{pre}_Min": m, f"{pre}_Apps": g.size(), f"{pre}_MnMP": m / g.size(),
                             f"{pre}_GA90": np.where(m >= 450, g["ga"].sum() / m.clip(lower=1) * 90, np.nan)})

    d = block(season, "P1").join(block(season - 1, "P2"), how="left")
    d["Career_Min"] = app[league & (app["season"] <= season)].groupby("player_id")["minutes_played"].sum()
    nt = (app["competition_type"] == "national_team_competition") & (app["date"] < t0) \
        & (app["date"] >= t0 - pd.Timedelta(days=920))
    d["NT_Min"] = app[nt].groupby("player_id")["minutes_played"].sum()
    d["NT_Min"] = d["NT_Min"].fillna(0)
    by = app[league & (app["season"] == season)].groupby(["player_id", "competition_id"])["minutes_played"].sum()
    d["League"] = by.reset_index().sort_values("minutes_played").drop_duplicates("player_id", keep="last") \
        .set_index("player_id")["competition_id"]
    d["Age"] = ((t0 - players["date_of_birth"]).dt.days / 365.25).reindex(d.index)
    d["Age2"] = d["Age"] ** 2
    d["Pos"] = players["sub_position"].reindex(d.index).fillna("?")
    d["Height"] = players["height_in_cm"].reindex(d.index)
    d["V0"], d["V1"] = values_at(tm["val"], t0), values_at(tm["val"], t1)
    x = fm[fm["player_id"].notna()].sort_values("FM_Min").drop_duplicates("player_id", keep="last")
    d = d.join(x.set_index("player_id")[fotmob_cols(fm)])
    keep = (d["P1_Min"] >= MIN_MINUTES) & (d["V0"] >= MIN_VALUE_EUR) & d["Age"].between(16, 34) \
        & d["League"].isin(set(fm["comp"])) & d["FM_Rating"].notna()
    return d[keep].assign(Season=season).rename_axis("player_id").reset_index()


def _oof(d: pd.DataFrame, num: list) -> np.ndarray:
    from sklearn.model_selection import KFold, cross_val_predict
    from value_model import _make_gb_model
    return cross_val_predict(_make_gb_model(num, CAT), d[num + CAT], np.log(d["V0"]),
                             cv=KFold(5, shuffle=True, random_state=42))


def run_year(tm: dict, seasons: list, fotmob_loader=fetch_fotmob_history) -> dict:
    from value_model import _make_gb_model
    parts, fm_cols = [], None
    for s in seasons:
        fm = fotmob_loader(s)
        fm["player_id"] = match_fotmob(fm, tm["app"], s)
        played = fm["FM_Min"] >= MIN_MINUTES
        print(f"{s}-{(s + 1) % 100:02d}: FotMob eşleşmesi %{fm.loc[played, 'player_id'].notna().mean() * 100:.0f}")
        parts.append(cohort(tm, s, fm))
        fm_cols = [c for c in fotmob_cols(fm) if fm_cols is None or c in fm_cols]
    d = pd.concat(parts, ignore_index=True)
    # Her sezonda bulunan metrikler (bir sezonda hiç yoksa kohortlar kıyaslanamaz)
    fm_cols = [c for c in fm_cols if d.groupby("Season")[c].nunique().min() > 20]
    rich = BASIC + fm_cols
    for name, num in (("LogPred_Basic", BASIC), ("LogPred", rich)):
        d[name] = np.nan
        for _, g in d.groupby("Season"):
            d.loc[g.index, name] = _oof(g, num)
    err = {k: float(np.median(np.abs(np.exp(d[c] - np.log(d["V0"])) - 1)))
           for k, c in (("basic", "LogPred_Basic"), ("rich", "LogPred"))}
    n_all = len(d)
    d = _add_change(d[d["V1"].notna()].copy())
    d["Ratio"] = np.exp(d["LogPred"] - d["LogV0"])
    ctl, cats = ["LogV0", "Age"], ["AgeBand", "League", "Pos"]
    effects = []
    for label, g in [(f"{s}-{(s + 1) % 100:02d}", g) for s, g in d.groupby("Season")] + [("hepsi", d)]:
        c = cats + (["Season"] if label == "hepsi" else [])
        effects.append({"season": label, "n": int(len(g)),
                        "basic": ols_effect(g, "LogChg", "LogPred_Basic", ctl, c),
                        "rich": ols_effect(g, "LogChg", "LogPred", ctl, c),
                        "rating": ols_effect(g, "LogChg", "FM_Rating", ctl, c)})

    # Değer artışını doğrudan öğrenen model: önceki sezonlarla eğit, son sezonda sına
    last = max(seasons)
    tr, te = d[d["Season"] < last], d[d["Season"] == last].copy()
    growth = []
    if len(tr) and len(te):
        for label, num in (("Yaş, değer, lig, mevki", ["Age", "LogV0"]), ("+ temel istatistikler", ["LogV0"] + BASIC),
                           ("+ FotMob metrikleri", ["LogV0"] + rich)):
            m = _make_gb_model(num, CAT)
            m.set_params(histgradientboostingregressor__max_iter=150,
                         histgradientboostingregressor__min_samples_leaf=60)
            h = pd.Series(m.fit(tr[num + CAT], tr["LogChg"]).predict(te[num + CAT]), index=te.index)
            growth.append({"model": label, "rank_corr": round(float(h.corr(te["LogChg"], method="spearman")), 3),
                           "top10": summarize(te.loc[h >= h.quantile(0.9), "Chg"]),
                           "bottom10": summarize(te.loc[h <= h.quantile(0.1), "Chg"])})
    return {"seasons": [f"{s}-{(s + 1) % 100:02d}" for s in sorted(seasons)], "n": int(len(d)), "n_without_v1": n_all - len(d),
            "median_error": {k: round(v, 3) for k, v in err.items()}, "all": summarize(d["Chg"]),
            "quintiles": quintiles(d, "Season"), "effects": effects,
            "growth": {"test_season": f"{last}-{(last + 1) % 100:02d}", "all": summarize(te["Chg"]), "models": growth}}


# ---------------------------------------------------------------- B) bir sonraki güncelleme
def fresh_leagues(versions: dict) -> set:
    """Performans verisi, değer çekiminden sonraki tarihli OLMAYAN ligler (test geleceği görmesin)."""
    from data_processor import TM_CODE_TO_LEAGUE
    dates = versions.get("leagues") or {}
    ok = set()
    for code, scraped in (versions.get("transfermarkt_live") or {}).items():
        league = TM_CODE_TO_LEAGUE.get(code)
        if not league:
            continue
        slug = league.lower().replace(" ", "_").replace("ü", "u").replace("ã", "a")
        # Big-5 ligleri "leagues" altında değil, big5_updated tarihindedir
        perf = max(str(dates.get(slug, versions.get("big5_updated", ""))), str(versions.get("sofascore_updated", "")))
        if perf <= str(scraped):
            ok.add(league)
    return ok


def _git(*args) -> bytes:
    return subprocess.run(["git", "-C", BASE_DIR, *args], check=True, capture_output=True).stdout


def data_commit_before(date: str) -> str:
    """İstatistik dosyasının `date` gününün sonunda depoda duran sürümü."""
    out = _git("log", "-1", "--format=%h", f"--before={date} 23:59:59 +0000", "--", LIGHT_PATH).decode().strip()
    if not out:
        raise ValueError(f"{date} tarihinden önce veri commit'i yok (sığ klon olabilir)")
    return out


def unknown_not_zero(fm: pd.DataFrame) -> pd.DataFrame:
    """25 Aralık 2026 öncesi FotMob dosyalarında bilinmeyen değerler 0 yazılmıştı; boşa çevrilir.
    Maç eşiğini geçmeyenin isabetli pası boştur; xG vermeyen ligde herkesin xG'si 0'dır."""
    fm = fm.copy()
    below = fm["FM_Acc_Pass_p90"].isna()
    cols = ["FM_Box_Touches", "FM_Line_Breaking", "FM_Recoveries", "FM_Def_Actions", "FM_Poss_Won_Att3rd",
            "FM_Dribbles", "FM_Goals_Prevented"]
    fm.loc[below, [c for c in cols if c in fm.columns]] = np.nan
    for c in ("FM_xG", "FM_xA", "FM_xGOT", "FM_Goals_Prevented"):
        if c in fm.columns:
            fm.loc[fm.groupby("League_Folder")[c].transform(lambda s: s.fillna(0).abs().max()) == 0, c] = np.nan
    return fm


@contextlib.contextmanager
def data_as_of(commit: str):
    """Oyuncu istatistikleri, FotMob, Sofascore ve veri tarihleri `commit` anındaki haliyle: (işleyici, tarihler)."""
    import data_processor as dp
    saved = dp.FOTMOB_PATH, dp.SOFASCORE_PATH
    with tempfile.TemporaryDirectory() as tmp:
        def put(path, name=None):
            out = os.path.join(tmp, name or os.path.basename(path))
            with open(out, "wb") as fh:
                fh.write(_git("show", f"{commit}:{path}"))
            return out
        os.makedirs(os.path.join(tmp, "leagues"))
        for path in _git("ls-tree", "--name-only", commit, "data/leagues/").decode().split("\n"):
            if path.endswith(".csv"):
                put(path, os.path.join("leagues", os.path.basename(path)))
        light, fotmob = put(LIGHT_PATH), put("data/fotmob_players.csv")
        # Sofascore dosyası depoya birkaç gün sonra eklendi; toplandığı tarih data_versions.json'dadır
        # (`sofascore_updated`) ve fresh_leagues onu değer çekimiyle karşılaştırır
        first = _git("log", "--format=%h", "--reverse", "--", "data/sofascore_players.csv").decode().split()[0]
        in_commit = _git("ls-tree", "--name-only", commit, "data/sofascore_players.csv").strip()
        sofa = os.path.join(tmp, "sofascore_players.csv")
        with open(sofa, "wb") as fh:
            fh.write(_git("show", f"{commit if in_commit else first}:data/sofascore_players.csv"))
        unknown_not_zero(pd.read_csv(fotmob)).to_csv(fotmob, index=False)
        with open(put("data/data_versions.json"), encoding="utf-8") as fh:
            versions = json.load(fh)
        dp.FOTMOB_PATH, dp.SOFASCORE_PATH = fotmob, sofa
        try:
            yield dp.FootballDataProcessor(light_path=light, full_path=os.path.join(tmp, "yok.csv"),
                                           leagues_dir=os.path.join(tmp, "leagues")), versions
        finally:
            dp.FOTMOB_PATH, dp.SOFASCORE_PATH = saved


def run_next_update(tm: dict, start: str) -> dict:
    from sklearn.model_selection import GroupKFold, cross_val_predict
    import value_model as vmod
    from data_processor import TM_LIVE_PATH, load_data_versions
    scraped = load_data_versions()["transfermarkt_live"]
    # Bütün performans verisi (FBref, FotMob, Sofascore) ilk değer çekiminden önceki depo sürümünden
    commit = data_commit_before(min(scraped.values()))
    live = pd.read_csv(TM_LIVE_PATH).drop_duplicates("player_id", keep="last").set_index("player_id")
    with data_as_of(commit) as (proc, versions):
        df = proc.clean_and_engineer(min_minutes=270)
    versions["transfermarkt_live"] = scraped
    versions.setdefault("sofascore_updated", load_data_versions().get("sofascore_updated", ""))
    if "Is_Current_Club" in df.columns:
        df = df[df["Is_Current_Club"]]
    df = df.assign(V0=df["TM_Player_ID"].map(values_at(tm["val"], pd.Timestamp(start))),
                   V1=df["TM_Player_ID"].map(live["market_value_in_eur"]))
    df["Market_Value_EUR"] = df["V0"]      # model yalnızca eski değerleri görür
    vm = vmod.MarketValueModel(df)
    t = vm.train
    # Sözleşme bilgisi güncel çekimden gelebilir (kışın uzatılan sözleşme): sızıntı olmasın diye yok
    num = vmod.NUM_FEATURES + [c for c in vmod.EXTRA_PERF_FEATURES + vmod.PREV_FEATURES
                               if c in t.columns and t[c].nunique() > 1]
    folds = list(GroupKFold(vmod.N_FOLDS).split(t, vm.y, vm._groups()))
    t["LogPred"] = cross_val_predict(vmod._make_gb_model(num, vmod.CAT_FEATURES), t[num + vmod.CAT_FEATURES],
                                     vm.y, cv=folds)
    t["Ratio"] = np.exp(t["LogPred"]) / t["V0"]
    vm.predictions = t.assign(Value_Ratio=t["Ratio"])
    listed = vm.opportunities(min_value_eur=1e6, max_age=27, top_n=10 ** 6, min_ratio=0)
    leagues = fresh_leagues(versions)
    d = t[t["V1"].notna() & (t["V0"] >= MIN_VALUE_EUR) & t["League"].isin(leagues)]
    d = _add_change(d.sort_values("Min").drop_duplicates("TM_Player_ID", keep="last").copy())
    opp = d[d.index.isin(listed.index) & (d["Ratio"] >= 1.5)]
    # İki kıyas grubu: aynı yaş/değer sınırındaki herkes ve yalnızca aynı derecede iyi oynayıp ucuz GÖRÜNMEYENLER.
    # İkincisi katsayının kendi katkısını gösterir (listedekiler zaten iyi oynayan oyuncular).
    peers = d[(d["Age"] <= 27) & (d["V0"] >= 1e6) & ~d.index.isin(opp.index)]
    good = d[d.index.isin(listed.index) & (d["Ratio"] < 1.5)]
    ctl, cats = ["LogV0", "Age"], ["AgeBand", "League", "Score_Group"]
    return {"start": start, "data_commit": commit, "end": max(versions["transfermarkt_live"].values()), "n": int(len(d)),
            "leagues": sorted(d["League"].unique()), "all": summarize(d["Chg"]), "quintiles": quintiles(d),
            "effect": ols_effect(d, "LogChg", "LogPred", ctl, cats),
            "effect_score": ols_effect(d, "LogChg", "OptiScout_Score", ctl, cats),
            "opportunities": summarize(opp["Chg"]), "opportunity_peers": summarize(peers["Chg"]),
            "opportunity_good_peers": summarize(good["Chg"])}


# ---------------------------------------------------------------- rapor
def _pct(x, sign=False) -> str:
    return T("{sign}%{x:.0f}", sign="+" if sign and x > 0 else "−" if x < 0 else "", x=abs(x) * 100)


def _tr(x, digits=1) -> str:
    return decimal(f"{x:.{digits}f}").replace("-", "−")


def _qtable(rows: list) -> list:
    out = [T("| Modele göre | Fırsat katsayısı | Oyuncu | Ortanca değişim | %25+ artan | %25+ düşen |"),
           "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    return out + [f"| {T(r['group'])} | {_tr(r['ratio'], 2)} | {r['n']} | {_pct(r['median'], True)} | {_pct(r['up'])} | "
                  f"{_pct(r['down'])} |" for r in rows]


def to_markdown(rep: dict) -> str:
    L = [T("# Geriye Dönük Test: Model Gerçekten İşe Yarıyor mu?"), ""]
    b, a = rep.get("next_update"), rep.get("year")
    if b:
        o, p, gp = b["opportunities"], b["opportunity_peers"], b["opportunity_good_peers"]
        L += [T("## Bir sonraki Transfermarkt güncellemesi ({start} → {end})", start=b['start'], end=b['end']), "",
              T("Yaz değerleri ve sonbahar performansıyla tahmin yapıldı, sonra kış değerlerine bakıldı ({n} oyuncu, "
                "{v} lig).",
                n=b['n'], v=len(b['leagues'])), ""] + _qtable(b["quintiles"]) + [
              "", T("Değeri en az %25 artanların oranı (27 yaş ve altı, €1M ve üstü):"), "",
              T("| Grup | Oyuncu | %25+ artan | Ortanca değişim |"), "| :--- | ---: | ---: | ---: |",
              T("| **Fırsat listesi** (rolünde en iyi %25, katsayı ≥ 1,5) | {n} | **{v}** | {v2} |",
                n=o['n'], v=_pct(o['up']), v2=_pct(o['median'], True)),
              T("| Aynı derecede iyi oynayan ama ucuz görünmeyen (katsayı < 1,5) | {n} | {v} | {v2} |",
                n=gp['n'], v=_pct(gp['up']), v2=_pct(gp['median'], True)),
              T("| Listede olmayan herkes | {n} | {v} | {v2} |",
                n=p['n'], v=_pct(p['up']), v2=_pct(p['median'], True)), "",
              T("- Yaş, lig, rol ve başlangıç değeri sabit tutulunca etki {v} (t = {v2}). OptiScout skoru tek başına "
                "daha güçlü bir gösterge (t = {v3}).",
                v=_tr(b['effect']['effect'], 2), v2=_tr(b['effect']['t']), v3=_tr(b['effect_score']['t'])), ""]
    if a:
        L += [T("## Bir yıl sonrası ({v} sezonları)", v=', '.join(a['seasons'])), "",
              T("Her sezonun bitiminde, 1 Temmuz'da bilinenlerle tahmin yapıldı; bir yıl sonraki değere bakıldı ({n} "
                "oyuncu-sezon, 12 Avrupa ligi).",
                n=a['n']), ""] + _qtable(a["quintiles"]) + [
              "", T("Yaş, lig, mevki ve başlangıç değeri sabit tutulunca etkiler (t > 2 anlamlı sayılır):"), "",
              T("| Sezon | Basit model | Gelişmiş model (FotMob metrikleriyle) | Yalnızca FotMob reytingi |"),
              "| :--- | ---: | ---: | ---: |"]
        L += [f"| {T(e['season'])} | {_tr(e['basic']['effect'], 3)} (t {_tr(e['basic']['t'])}) | "
              f"{_tr(e['rich']['effect'], 3)} (t {_tr(e['rich']['t'])}) | t {_tr(e['rating']['t'])} |" for e in a["effects"]]
        g = a["growth"]
        if g["models"]:
            L += ["", T("**Değer artışını doğrudan öğrenen model** (önceki sezonlarla eğitildi, {test_season} "
                        "sezonunda sınandı; o sezonda en az %25 değerlenenlerin genel oranı {v}):",
                        test_season=g['test_season'], v=_pct(g['all']['up'])), "",
                  T("| Girdiler | Sıralama korelasyonu | İlk %10'da %25+ artan | Son %10'da %25+ artan |"),
                  "| :--- | ---: | ---: | ---: |"]
            L += [f"| {T(m['model'])} | {_tr(m['rank_corr'], 2)} | {_pct(m['top10']['up'])} | {_pct(m['bottom10']['up'])} |"
                  for m in g["models"]]
        L += [""]
    L += [T("## Nasıl okunmalı"), "",
          T("- Ölçülen şey Transfermarkt değeridir; gerçek bonservis ya da sahadaki başarı değildir."),
          T("- Kış testindeki sinyalin bir kısmı, Transfermarkt'ın modelin de gördüğü sonbahar performansına tepki "
            "vermesidir: modelin asıl becerisi, piyasa güncellenmeden önce doğru yönü görmektir."),
          T("- Bir yıl sonrası için etki küçüktür (yaz güncellemesi sezonu zaten fiyatlamıştır); genç yaş, tek "
            "başına çok daha güçlü bir değer artışı göstergesidir."),
          T("- Son değeri bulunmayan oyuncular (ligi bırakan, kapsam dışına giden) sayılmadı; sonuçlar bu yüzden "
            "biraz iyimser olabilir."), ""]
    return "\n".join(L)


def write_markdown(rep: dict) -> None:
    """Raporu iki dilde yazar: backtest_report.md (Türkçe) ve backtest_report.en.md (Metodoloji sayfasının İngilizcesi)."""
    previous = get_language()
    try:
        for code, path in (("tr", MD_PATH), ("en", MD_PATH.replace(".md", ".en.md"))):
            set_language(code)
            with open(path, "w", encoding="utf-8") as f:
                f.write(to_markdown(rep))
    finally:
        set_language(previous)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["year", "next"])
    ap.add_argument("--tm-dir", help="appearances/games/players/player_valuations .csv.gz dosyalarının klasörü")
    ap.add_argument("--seasons", type=int, nargs="+", default=[2022, 2023, 2024])
    ap.add_argument("--start", default="2026-07-31", help="B sınavının başlangıç değer tarihi")
    args = ap.parse_args(argv)
    try:
        with open(JSON_PATH, encoding="utf-8") as f:
            rep = json.load(f)
    except (OSError, ValueError):
        rep = {}
    tm = load_tm(args.tm_dir)
    if args.only != "next":
        rep["year"] = run_year(tm, args.seasons)
    if args.only != "year":
        rep["next_update"] = run_next_update(tm, args.start)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
        f.write("\n")
    write_markdown(rep)
    print(f"Yazildi: {JSON_PATH}, {MD_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
