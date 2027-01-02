"""
Lig güç katsayılarını varsayım yerine veriyle ölçer: `data/league_strength.json` ve `.md`.

Katsayının anlamı: "bu ligdeki üretim Big-5'te ne kadar eder?" Üç kaynak birleştirilir:

1. OYUNCU ÖLÇÜMÜ. Lig değiştiren oyuncuların (FotMob, 22 lig, son sezonlar) yeni ligdeki gol+asist ve şut
   üretimi, kalsalardı beklenen üretimle kıyaslanır. Beklenti yerinde kalan oyunculardan öğrenilir:
   ortalamaya dönüş (iyi sezonun ardından düşüş), yaş, mevki ve takım değiştirmenin etkisi ayrılır. Ligin gol
   ortamı da ayrılır: Bundesliga'da herkes daha çok, Arjantin'de daha az gol atar; bu güç farkı değildir.
2. KULÜP ÖLÇÜMÜ. Transfermarkt maç sonuçlarından (transfermarkt-datasets, CC0) kulüplerin hücum ve savunma
   gücü birlikte tahmin edilir (Poisson modeli). Ligleri birbirine Avrupa kupası maçları bağlar; bu yüzden
   UEFA dışındaki ligler (MLS, Brezilya, Arjantin) ve Championship için bu ölçüm YOKTUR.
3. ESKİ VARSAYIM (`ASSUMED_LEAGUE_STRENGTH`). Zayıf ağırlıkla; verisi az olan ligi aşırı uçtan korur.

Ağırlık = 1 / (ölçüm hatası² + yöntemin kendi belirsizliği²). Doğrulama: katsayılar yalnızca eski
transferlerle hesaplanır, `--cut` yılından sonra lig değiştiren oyuncuların üretimini tahmin etmede eski
varsayımlarla kıyaslanır.

Kullanım (ağ gerekir, ~15 dakika; yılda bir ya da iki kez yeterli):
    python scripts/calibrate_leagues.py
    python scripts/calibrate_leagues.py --fotmob-cache fm.pkl --games games.csv.gz --players players.csv.gz

Yeni sezonda `data/fotmob_history_seasons.json` > calibration bölümüne sezon numaraları eklenir.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from i18n import T, decimal, get_language, set_language  # noqa: E402

DATA_DIR = os.path.join(BASE_DIR, "data")
SEASONS_PATH = os.path.join(DATA_DIR, "fotmob_history_seasons.json")
JSON_PATH = os.path.join(DATA_DIR, "league_strength.json")
MD_PATH = os.path.join(DATA_DIR, "league_strength.md")
R2 = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"

LEAGUES = {  # klasör adı -> (uygulamadaki ad, Transfermarkt kodu)
    "premier_league": ("Premier League", "GB1"), "la_liga": ("La Liga", "ES1"),
    "bundesliga": ("Bundesliga", "L1"), "serie_a": ("Serie A", "IT1"), "ligue_1": ("Ligue 1", "FR1"),
    "super_lig": ("Süper Lig", "TR1"), "primeira_liga": ("Primeira Liga", "PO1"),
    "eredivisie": ("Eredivisie", "NL1"), "belgian_pro_league": ("Belgian Pro League", "BE1"),
    "championship": ("Championship", None), "brasileirao": ("Brasileirão", None),
    "liga_profesional_argentina": ("Liga Profesional Argentina", None), "mls": ("MLS", None),
    "austrian_bundesliga": ("Austrian Bundesliga", "A1"), "swiss_super_league": ("Swiss Super League", "C1"),
    "danish_superliga": ("Danish Superliga", "DK1"), "scottish_premiership": ("Scottish Premiership", "SC1"),
    "czech_first_league": ("Czech First League", "TS1"),
    "croatian_football_league": ("Croatian Football League", "KR1"), "ekstraklasa": ("Ekstraklasa", "PL1"),
    "super_league_greece": ("Super League Greece", "GR1"), "serbian_superliga": ("Serbian SuperLiga", "SER1"),
}
BIG5 = ["premier_league", "la_liga", "bundesliga", "serie_a", "ligue_1"]
EXTRA = [k for k in LEAGUES if k not in BIG5]
METRICS = ["GA", "SH"]        # gol+asist ve şut: 22 ligin hepsinde var (xG bazı liglerde yok)
MIN_MINUTES = 600
MIN_MOVERS = 25               # bundan az lig değiştiren varsa oyuncu ölçümü kullanılmaz
SHRINK_90S = 8                # az oynayanın oranını lig-mevki ortalamasına çeker
AGE_BANDS = [(0, 20), (20, 22), (22, 24), (28, 30), (30, 32), (32, 34), (34, 60)]
POSITIONS = ["FB", "DM", "CM", "AMW"]  # ST referans; stoper ve kaleci üretimi çok az olduğundan dışarıda
SD_PLAYER, SD_CLUB, SD_ASSUMED = 0.05, 0.08, 0.12   # yöntemlerin kendi belirsizliği (log ölçeğinde)
CLUB_SINCE_DAYS, CLUB_HALF_LIFE = 1100, 500
LIMITS = (0.45, 1.00)


# ---------------------------------------------------------------- veri
def fetch_fotmob(pause: float = 0.15) -> pd.DataFrame:
    from scripts.update_team_style import CONFIG_PATH, fetch_json
    with open(SEASONS_PATH, encoding="utf-8") as f:
        seasons = json.load(f)["calibration"]
    with open(CONFIG_PATH, encoding="utf-8") as f:
        ids = {k: v[0] for k, v in json.load(f)["leagues"].items()}
    frames = []
    for lig, by_season in seasons.items():
        for season, sid in by_season.items():
            base = f"https://data.fotmob.com/stats/{ids[lig]}/season/{sid}/"
            mins = fetch_json(base + "mins_played.json")
            if not mins:
                print(f"UYARI: {lig} {season} boş")
                continue
            rows = {r["ParticiantId"]: {"pid": r["ParticiantId"], "name": r["ParticipantName"],
                                        "team": r.get("TeamName"), "min": r["StatValue"],
                                        "pos": (r.get("Positions") or [None])[0]}
                    for r in mins["TopLists"][0]["StatList"]}
            for stat in ("goals", "goal_assist", "total_scoring_att"):
                time.sleep(pause)
                j = fetch_json(base + stat + ".json")
                for r in (j["TopLists"][0]["StatList"] if j else []):
                    if r["ParticiantId"] in rows:
                        rows[r["ParticiantId"]][stat] = r["StatValue"]
            frames.append(pd.DataFrame(rows.values()).assign(lig=lig, sezon=season))
        print(f"{lig}: {len(by_season)} sezon", flush=True)
    return pd.concat(frames, ignore_index=True)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw["min"] > 0].copy()
    d["sezon"] = d["sezon"].astype(str).str.replace("/", "-")
    # Sezonun başlangıcı (yıl): Avrupa takvimi Ağustos, takvim yılı ligleri Şubat
    d["t"] = d["sezon"].str[:4].astype(int) + np.where(d["sezon"].str.contains("-"), 0.6, 0.1)
    d["n90"] = d["min"] / 90
    d["GA"] = d["goals"].fillna(0) + d["goal_assist"].fillna(0)
    d["SH"] = d["total_scoring_att"] * d["n90"]          # 90 başına verilir; az oynayanda boş
    p = pd.to_numeric(d["pos"], errors="coerce")
    d["P"] = np.select([p == 11, p.between(33, 37), p.isin([31, 32, 38, 39, 61, 62, 68, 69]), p.between(63, 67),
                        p.between(71, 79), p.between(81, 89), p >= 100],
                       ["GK", "CB", "FB", "DM", "CM", "AMW", "ST"], default="?")
    return d


def birth_years(d: pd.DataFrame, players: pd.DataFrame) -> pd.Series:
    """Doğum yılı: önce repodaki FotMob-FBref eşleşmesi, yoksa Transfermarkt'ta tek olan isim."""
    from scripts.build_market_values import normalize
    f = pd.read_csv(os.path.join(DATA_DIR, "fotmob_players.csv"), usecols=["Row_Key", "FotMob_Player_Id"])
    f["b"] = pd.to_numeric(f["Row_Key"].str.split("|").str[-2], errors="coerce")
    f = f[f["b"] > 1900]
    p = players[(players["last_season"] >= 2020) & players["date_of_birth"].notna()].copy()
    p["k"] = p["name"].map(normalize)
    u = p.drop_duplicates("k", keep=False).set_index("k")["date_of_birth"]
    u = u.dt.year + u.dt.dayofyear / 365.25
    return d["pid"].map(dict(zip(f["FotMob_Player_Id"], f["b"] + 0.5))).fillna(d["name"].map(normalize).map(u))


# ---------------------------------------------------------------- 1) oyuncu ölçümü
def pairs(d: pd.DataFrame, col: str, before: float = None) -> pd.DataFrame:
    """Aynı oyuncunun art arda iki sezonu (aynı ya da farklı ligde).

    `before`: lig-mevki ortalamaları yalnızca bu tarihten önce başlayan sezonlardan hesaplanır
    (doğrulamada girdiler sınav döneminin üretimini görmesin).
    """
    x = d[(d["min"] >= MIN_MINUTES) & d[col].notna() & d["P"].isin(POSITIONS + ["ST"])].copy()
    ref = x if before is None else x[x["t"] < before]
    g = ref.groupby(["lig", "P"])[[col, "n90"]].sum()
    x["mu"] = (g[col] / g["n90"]).reindex(pd.MultiIndex.from_frame(x[["lig", "P"]])).to_numpy()
    x["shr"] = (x[col] + SHRINK_90S * x["mu"]) / (x["n90"] + SHRINK_90S)
    x = x.sort_values(["pid", "t"])
    n = x.groupby("pid").shift(-1)
    q = x.assign(l2=n["lig"], y2=n[col], n2=n["n90"], t2=n["t"], team2=n["team"])
    q = q[q["l2"].notna() & (q["t2"] - q["t"]).between(0.4, 1.6)]
    q["age2"] = q["t2"] - q["born"]
    return q[q["age2"].notna() & (q["mu"] > 0)]


def design(q: pd.DataFrame, leagues: list) -> pd.DataFrame:
    moved = q["lig"] != q["l2"]
    X = pd.DataFrame({"const": 1.0, "form": np.log(q["shr"] / q["mu"])}, index=q.index)
    X["form_moved"] = X["form"] * moved
    for p in POSITIONS:
        X[f"pos_{p}"] = (q["P"] == p).astype(float)
    for lo, hi in AGE_BANDS:
        X[f"age_{lo}"] = q["age2"].between(lo, hi, inclusive="left").astype(float)
    X["new_team"] = ((q["team"] != q["team2"]) & ~moved).astype(float)
    X["new_league"] = moved.astype(float)
    for lg in leagues:       # yeni lig - eski lig: katsayının logaritmasının eksi işaretlisi
        X[f"L_{lg}"] = (q["l2"] == lg).astype(float) - (q["lig"] == lg).astype(float)
    return X


def poisson(X: pd.DataFrame, y: pd.Series, offset: pd.Series, groups: pd.Series, iters: int = 50) -> tuple:
    """Poisson regresyonu (Newton) ve oyuncuya göre kümelenmiş standart hatalar."""
    A, yv, o = X.to_numpy(float), y.to_numpy(float), offset.to_numpy(float)
    b = np.zeros(A.shape[1])
    b[0] = np.log(yv.sum() / np.exp(o).sum())
    ridge = 1e-6 * np.eye(A.shape[1])
    for _ in range(iters):
        mu = np.exp(np.clip(o + A @ b, -20, 20))
        step = np.linalg.solve((A * mu[:, None]).T @ A + ridge, A.T @ (yv - mu))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    mu = np.exp(o + A @ b)
    inv = np.linalg.inv((A * mu[:, None]).T @ A + ridge)
    s = pd.DataFrame(A * (yv - mu)[:, None]).groupby(pd.factorize(groups)[0]).sum().to_numpy()
    se = np.sqrt(np.diag(inv @ (s.T @ s) @ inv))
    return pd.Series(b, X.columns), pd.Series(se, X.columns)


def fit_players(q: pd.DataFrame) -> tuple:
    mv = q[q["lig"] != q["l2"]]
    n = pd.concat([mv["lig"], mv["l2"]]).value_counts()
    leagues = [lg for lg in EXTRA if n.get(lg, 0) >= MIN_MOVERS]
    return poisson(design(q, leagues), q["y2"], np.log(q["n2"]) + np.log(q["mu"]), q["pid"]) + (n,)


def environment(d: pd.DataFrame, col: str) -> pd.Series:
    """Ligin 90 dakika başına üretimi / Big-5 ortalaması (gol ortamı)."""
    x = d[d[col].notna()]
    r = x.groupby("lig")[col].sum() / x.groupby("lig")["n90"].sum()
    return r / r[BIG5].mean()


def player_strength(d: pd.DataFrame, qs: dict) -> pd.DataFrame:
    """Gol+asist ve şut ölçümlerinin geometrik ortalaması; gol ortamı ayrılmış.

    Hücum katsayısı = güç / sqrt(gol ortamı): zayıf savunma da güçlü hücum da golü artırır, güç farkı
    ikisinin ortasındadır.
    """
    logs, ses, count = {}, {}, None
    for col, q in qs.items():
        b, se, n = fit_players(q)
        keep = [c for c in b.index if c.startswith("L_")]
        env = environment(d, col)
        logs[col] = pd.Series({c[2:]: -b[c] + 0.5 * np.log(env[c[2:]]) for c in keep})
        ses[col] = pd.Series({c[2:]: se[c] for c in keep})
        count = n if count is None else count
    return pd.DataFrame({"log": pd.DataFrame(logs).mean(axis=1), "se": pd.DataFrame(ses).max(axis=1),
                         "movers": count}).reindex(EXTRA)


# ---------------------------------------------------------------- 2) kulüp ölçümü
def club_strength(games: pd.DataFrame, end: pd.Timestamp = None, boots: int = 16) -> pd.DataFrame:
    """Lig -> ortalama kulüp gücü (Big-5 ortalamasına göre, log) ve yeniden örnekleme hatası."""
    g = games[(games["competition_type"] != "national_team_competition")].dropna(
        subset=["home_club_goals", "away_club_goals", "home_club_id", "away_club_id"])
    end = end or g["date"].max()
    g = g[(g["date"] <= end) & (g["date"] >= end - pd.Timedelta(days=CLUB_SINCE_DAYS))]
    est = pd.concat([_club_fit(g, end, None)] + [_club_fit(g, end, i) for i in range(boots)], axis=1)
    codes = {v[1]: k for k, v in LEAGUES.items() if v[1] and k not in BIG5}
    est = est[est.index.isin(codes)].rename(index=codes)
    return pd.DataFrame({"log": est.iloc[:, 0], "se": est.iloc[:, 1:].std(axis=1)}).reindex(EXTRA)


def _club_fit(g: pd.DataFrame, end: pd.Timestamp, seed) -> pd.Series:
    import scipy.sparse as sp
    from sklearn.linear_model import PoissonRegressor
    if seed is not None:
        g = g.sample(len(g), replace=True, random_state=seed)
    w = 0.5 ** ((end - g["date"]).dt.days / CLUB_HALF_LIFE)
    clubs = pd.Index(pd.unique(pd.concat([g["home_club_id"], g["away_club_id"]])))
    dom = g[g["competition_type"] == "domestic_league"]
    member = pd.concat([dom[[c, "competition_id", "season"]].set_axis(["club", "league", "season"], axis=1)
                        for c in ("home_club_id", "away_club_id")])
    league_of = clubs.to_series().map(member.groupby("club")["league"].agg(lambda s: s.mode()[0])).fillna("?")
    ligs = pd.Index(sorted(league_of.unique()))
    li, n, m, k = ligs.get_indexer(league_of), len(clubs), len(ligs), len(g)
    h, a, r = clubs.get_indexer(g["home_club_id"]), clubs.get_indexer(g["away_club_id"]), np.arange(k)
    scale = 3.0   # lig düzeyi terimler daha az cezalandırılır: kulüp kendi liginin ortalamasına küçülür

    def rows(att, dfn, home):
        data = np.r_[np.ones(2 * k), np.full(2 * k, scale), home]
        cols = np.r_[att, n + dfn, 2 * n + li[att], 2 * n + m + li[dfn], np.full(k, 2 * n + 2 * m)]
        return sp.csr_matrix((data, (np.tile(r, 5), cols)), shape=(k, 2 * n + 2 * m + 1))

    X = sp.vstack([rows(h, a, np.ones(k)), rows(a, h, np.zeros(k))])
    y = np.r_[g["home_club_goals"], g["away_club_goals"]].clip(max=6)
    b = PoissonRegressor(alpha=5e-4, max_iter=600).fit(X, y, sample_weight=np.r_[w, w]).coef_
    att = b[:n] + scale * b[2 * n:2 * n + m][li]
    dfn = b[n:2 * n] + scale * b[2 * n + m:2 * n + 2 * m][li]     # büyük = çok gol yiyen
    now = member[member["season"] == member.groupby("league")["season"].transform("max")].drop_duplicates(["club", "league"])
    ix = clubs.get_indexer(now["club"])
    s = pd.Series((att[ix] - dfn[ix]) / 2, index=now["league"].to_numpy()).groupby(level=0).mean()
    return s - s[[LEAGUES[x][1] for x in BIG5]].mean()


# ---------------------------------------------------------------- birleştirme ve doğrulama
def combine(player: pd.DataFrame, club: pd.DataFrame, assumed: pd.Series) -> pd.Series:
    logs = pd.DataFrame({"p": player["log"], "c": club["log"], "a": np.log(assumed)})
    w = pd.DataFrame({"p": 1 / (player["se"] ** 2 + SD_PLAYER ** 2), "c": 1 / (club["se"] ** 2 + SD_CLUB ** 2),
                      "a": 1 / SD_ASSUMED ** 2}).where(logs.notna(), 0).fillna(0)
    return np.exp((logs.fillna(0) * w).sum(axis=1) / w.sum(axis=1)).clip(*LIMITS)


def validate(d: pd.DataFrame, games: pd.DataFrame, assumed: pd.Series, cut: float) -> dict:
    """Katsayılar yalnızca `cut` öncesiyle hesaplanır; sonrasında lig değiştirenlerde sınanır.
    Lig-mevki ortalamaları da `cut` öncesinden gelir ve sınav döneminde sabit kalır."""
    old = d[d["t"] < cut]
    qs = {c: pairs(d, c, before=cut) for c in METRICS}
    qtr = {c: q[q["t2"] < cut] for c, q in qs.items()}
    new = combine(player_strength(old, qtr), club_strength(games, pd.Timestamp(f"{int(cut)}-01-01"), 4), assumed)
    sets = {"none": assumed * 0 + 1, "assumed": assumed, "calibrated": new}
    out = {"cut": int(cut)}
    for col, q in qs.items():
        te = q[(q["t2"] >= cut) & (q["lig"] != q["l2"]) & ~(q["lig"].isin(BIG5) & q["l2"].isin(BIG5))]
        b, _, _ = fit_players(qtr[col])
        X = design(te, [c[2:] for c in b.index if c.startswith("L_")])
        nuis = [c for c in b.index if not c.startswith("L_")]
        base = X[nuis] @ b[nuis]
        dev, res = {}, {}
        for name, s in sets.items():
            lf = pd.concat([np.log(s), pd.Series(0.0, index=BIG5)])
            mu = te["n2"] * te["mu"] * np.exp(base + te["lig"].map(lf) - te["l2"].map(lf))
            y = te["y2"]
            dev[name] = 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / mu), 0) - (y - mu))
            up, down = te["l2"].isin(BIG5), te["lig"].isin(BIG5)
            res[name] = {"error": round(float(dev[name].mean()), 3), "to_big5": round(float(y[up].sum() / mu[up].sum()), 2),
                         "from_big5": round(float(y[down].sum() / mu[down].sum()), 2)}
        gain = dev["assumed"] - dev["calibrated"]
        out[col] = {"n": int(len(te)), **res, "gain": round(float(gain.mean()), 3),
                    "gain_t": round(float(gain.mean() / (gain.std() / np.sqrt(len(gain)))), 1)}
    return out


def big5_gaps(qs: dict, d: pd.DataFrame) -> dict:
    """Big-5'in kendi içindeki farklar (Premier League = 1); bilgi için, uygulamaya otomatik yansımaz."""
    logs = []
    for col, q in qs.items():
        q = q[q["lig"].isin(BIG5) & q["l2"].isin(BIG5)]
        b, se = poisson(design(q, BIG5[1:]), q["y2"], np.log(q["n2"]) + np.log(q["mu"]), q["pid"])
        env = environment(d, col)
        logs.append(pd.Series({x: -b[f"L_{x}"] + 0.5 * np.log(env[x] / env["premier_league"]) for x in BIG5[1:]}))
    return {LEAGUES[k][0]: round(float(v), 2) for k, v in np.exp(pd.concat(logs, axis=1).mean(axis=1)).items()}


def build(raw: pd.DataFrame, games: pd.DataFrame, players: pd.DataFrame, cut: float) -> dict:
    from data_processor import ASSUMED_LEAGUE_STRENGTH
    d = prepare(raw)
    d["born"] = birth_years(d, players)
    assumed = pd.Series({k: ASSUMED_LEAGUE_STRENGTH[LEAGUES[k][0]] for k in EXTRA})
    qs = {c: pairs(d, c) for c in METRICS}
    player, club = player_strength(d, qs), club_strength(games)
    final = combine(player, club, assumed)

    def num(x, k=2):
        return None if pd.isna(x) else round(float(x), k)
    leagues = {LEAGUES[k][0]: {
        "strength": num(final[k]), "assumed": num(assumed[k]), "player": num(np.exp(player["log"][k])),
        "player_se": num(player["se"][k]), "movers": int(0 if pd.isna(player["movers"][k]) else player["movers"][k]),
        "club": num(np.exp(club["log"][k])), "club_se": num(club["se"][k])} for k in final.sort_values(ascending=False).index}
    q = qs["GA"]
    return {"player_seasons": int(len(d)), "seasons": [min(d["sezon"]), max(d["sezon"])],
            "pairs": int(len(q)), "movers": int((q["lig"] != q["l2"]).sum()), "games_end": str(games["date"].max().date()),
            "leagues": leagues, "big5_gaps": big5_gaps(qs, d), "validation": validate(d, games, assumed, cut)}


# ---------------------------------------------------------------- rapor
def _tr(x, digits=2) -> str:
    return "—" if x is None else decimal(f"{x:.{digits}f}").replace("-", "−")


def to_markdown(r: dict) -> str:
    v = r["validation"]
    L = [T("# Lig Katsayıları Nasıl Ölçüldü?"), "",
         T("Katsayı, \"bu ligdeki üretim Big-5'te ne kadar eder?\" sorusunun cevabıdır. {pairs} ardışık sezon "
           "çiftindeki **{movers} lig değişikliğinden** (FotMob, {n} lig) ve Avrupa kupalarıyla birbirine bağlanan "
           "maç sonuçlarından (transfermarkt-datasets) ölçüldü.",
           pairs=r['pairs'], movers=r['movers'], n=len(LEAGUES)), "",
         T("| Lig | Katsayı | Eski varsayım | Oyuncu ölçümü | Lig değiştiren | Kulüp ölçümü |"),
         "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for name, x in r["leagues"].items():
        L.append(f"| {name} | **{_tr(x['strength'])}** | {_tr(x['assumed'])} | {_tr(x['player'])} | {x['movers']} | {_tr(x['club'])} |")
    L += ["", T("## Doğrulama ({cut} ve sonrasında lig değiştirenler)", cut=v['cut']), "",
          T("Katsayılar yalnızca {cut} öncesiyle hesaplanıp sonraki transferlerde sınandı. \"Gerçek / beklenen\" 1'e "
            "ne kadar yakınsa o kadar iyi.",
            cut=v['cut']), "",
          T("| Üretim | Katsayılar | Tahmin hatası | Big-5'e gidenler: gerçek / beklenen | Big-5'ten çıkanlar: "
            "gerçek / beklenen |"),
          "| :--- | :--- | ---: | ---: | ---: |"]
    for col, label in (("GA", T("Gol+asist")), ("SH", T("Şut"))):
        for k, n in (("none", T("katsayı yok")), ("assumed", T("eski varsayım")), ("calibrated", T("**ölçülen**"))):
            x = v[col][k]
            L.append(f"| {label} ({v[col]['n']} transfer) | {n} | {_tr(x['error'], 3)} | {_tr(x['to_big5'])} | {_tr(x['from_big5'])} |")
    L += ["", T("## Sınırlar"), "",
          T("- Kulüpler, istatistiğin söylediğinden iyi olduğuna inandıkları oyuncuyu alır; bu yüzden oyuncu ölçümü "
            "ligleri olduğundan biraz güçlü gösterebilir."),
          T("- Katsayı gol+asist ve şuttan ölçüldü; savunma metriklerine de aynı katsayı uygulanır."),
          T("- MLS, Brezilya, Arjantin ve Championship için kulüp ölçümü yoktur (UEFA kupalarında oynamazlar). "
            "Sırbistan ve Çekya'da lig değiştiren oyuncu azdır; katsayıları daha belirsizdir."),
          T("- Big-5'in kendi içindeki ölçülen farklar (Premier League = 1): ")
          + ", ".join(f"{k} {_tr(x)}" for k, x in r["big5_gaps"].items())
          + T(". Uygulama bilerek daha yumuşak farklar kullanır."), ""]
    return "\n".join(L)


def write_markdown(rep: dict) -> None:
    """Raporu iki dilde yazar: league_strength.md (Türkçe) ve league_strength.en.md (Metodoloji sayfasının İngilizcesi)."""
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
    ap.add_argument("--fotmob-cache", help="çekilen FotMob tablosu (.pkl); varsa okunur, yoksa yazılır")
    ap.add_argument("--games", default=f"{R2}/games.csv.gz")
    ap.add_argument("--players", default=f"{R2}/players.csv.gz")
    ap.add_argument("--cut", type=float, default=2025.0)
    args = ap.parse_args(argv)
    if args.fotmob_cache and os.path.exists(args.fotmob_cache):
        raw = pd.read_pickle(args.fotmob_cache)
    else:
        raw = fetch_fotmob()
        if args.fotmob_cache:
            raw.to_pickle(args.fotmob_cache)
    games = pd.read_csv(args.games, parse_dates=["date"], low_memory=False)
    players = pd.read_csv(args.players, usecols=["name", "last_season", "date_of_birth"], parse_dates=["date_of_birth"])
    rep = build(raw, games, players, args.cut)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
        f.write("\n")
    write_markdown(rep)
    print(f"Yazildi: {JSON_PATH}, {MD_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
