"""
"Değeri artacaklar" modelinin eğitim tablosu ve sınavı.

Kaynak: transfermarkt-datasets (CC0). Her yıl 5 Ocak'ta bilinenler (o sezonun o güne kadarki maçları, son piyasa
değeri) ve bir yıl sonraki değer. 14 Avrupa ligi, en az 450 dakika, en az €500 bin.

Çıktılar:
    data/growth_train.csv.gz   oyuncu adı/numarası olmadan: yıl, girdiler, en az %25 arttı mı / düştü mü
    data/growth_report.json    sınav: her yıl yalnızca önceki yıllarla eğitilen modelin isabeti

Veri seti yenilendikçe yılda bir çalıştırmak yeterlidir:
    python scripts/build_growth_data.py
    python scripts/build_growth_data.py --tm-dir indirilen/   # dosyalar yerelden okunur
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from value_growth import (AGE_RANGE, FEATURES, MIN_MINUTES, MIN_RATE_MINUTES, MIN_VALUE_EUR, MOVE,  # noqa: E402
                          REPORT_PATH, SKIP_YEARS, TRAIN_PATH, encode, make_model)

R2 = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
LIVE_PATH = os.path.join(BASE_DIR, "data", "tm_live_values.csv")
FIRST_YEAR, FIRST_TEST = 2014, 2019
VALUE_WINDOW_DAYS, TOP = 200, 0.10


def load(tm_dir: str = None) -> dict:
    def path(n):
        return os.path.join(tm_dir, n) if tm_dir else f"{R2}/{n}"
    app = pd.read_csv(path("appearances.csv.gz"), parse_dates=["date"],
                      usecols=["game_id", "player_id", "player_club_id", "date", "goals", "assists", "minutes_played"])
    games = pd.read_csv(path("games.csv.gz"), parse_dates=["date"],
                        usecols=["game_id", "season", "competition_type", "date", "home_club_id", "away_club_id",
                                 "home_club_goals", "away_club_goals"])
    games = games[games["competition_type"] == "domestic_league"]
    app = app.merge(games[["game_id", "season"]], on="game_id")
    val = pd.read_csv(path("player_valuations.csv.gz"), parse_dates=["date"],
                      usecols=["player_id", "date", "market_value_in_eur"])
    players = pd.read_csv(path("players.csv.gz"), parse_dates=["date_of_birth"],
                          usecols=["player_id", "date_of_birth", "sub_position"]).set_index("player_id")
    return {"app": app, "games": games, "val": val, "players": players}


def last_value(val: pd.DataFrame, after: pd.Timestamp, until: pd.Timestamp) -> pd.Series:
    d = val[(val["date"] > after) & (val["date"] <= until)].sort_values("date")
    return d.drop_duplicates("player_id", keep="last").set_index("player_id")["market_value_in_eur"]


def cohort(tm: dict, year: int) -> pd.DataFrame:
    """5 Ocak `year` gününde bilinenler; V1 = bir yıl sonraki son değer (yoksa boş)."""
    t0 = pd.Timestamp(f"{year}-01-05")
    a = tm["app"][(tm["app"]["season"] == year - 1) & (tm["app"]["date"] < t0)]
    g = a.groupby("player_id")
    mins = g["minutes_played"].sum()
    d = pd.DataFrame({"Min": mins, "GA90": ((g["goals"].sum() + g["assists"].sum()) / mins.clip(lower=1) * 90)
                     .where(mins >= MIN_RATE_MINUTES)})
    d["club"] = a.sort_values("date").drop_duplicates("player_id", keep="last").set_index("player_id")["player_club_id"]
    m = tm["games"][(tm["games"]["season"] == year - 1) & (tm["games"]["date"] < t0)]
    sides = pd.concat([m[["home_club_id", "home_club_goals", "away_club_goals"]].set_axis(["c", "f", "a"], axis=1),
                       m[["away_club_id", "away_club_goals", "home_club_goals"]].set_axis(["c", "f", "a"], axis=1)])
    t = sides.groupby("c").agg(n=("f", "size"), f=("f", "sum"), a=("a", "sum"))
    d["Share"] = d["Min"] / (d["club"].map(t["n"]) * 90)
    d["TeamGD"] = d["club"].map((t["f"] - t["a"]) / t["n"])
    d["Age"] = ((t0 - tm["players"]["date_of_birth"]).dt.days / 365.25).reindex(d.index)
    d["Pos"] = tm["players"]["sub_position"].reindex(d.index)
    d["V0"] = last_value(tm["val"], t0 - pd.Timedelta(days=VALUE_WINDOW_DAYS), t0)
    d = d[d["Min"] >= MIN_RATE_MINUTES]
    club = d.groupby("club")["V0"]
    others = (club.transform("sum") - d["V0"].fillna(0)) / (club.transform("count") - d["V0"].notna())
    d["ClubV"] = np.log(others.where(others > 0))
    d["LogV0"] = np.log(d["V0"])
    d["V1"] = last_value(tm["val"], t0, t0 + pd.DateOffset(years=1, days=15))
    keep = (d["Min"] >= MIN_MINUTES) & (d["V0"] >= MIN_VALUE_EUR) & d["Age"].between(*AGE_RANGE)
    return d[keep].assign(Year=year).reset_index()


def label(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d["V1"].notna()].copy()
    d["Chg"] = d["V1"] / d["V0"] - 1
    return d.assign(Up=(d["Chg"] >= MOVE).astype(int), Down=(d["Chg"] <= -MOVE).astype(int))


def _share(s: pd.Series) -> float:
    return round(float(s.mean()), 3)


def evaluate(d: pd.DataFrame, years: list) -> pd.DataFrame:
    """Her yıl yalnızca önceki yıllarla eğitilip sınanır."""
    positions, out = sorted(d["Pos"].dropna().unique()), []
    for y in years:
        tr, te = d[(d["Year"] < y) & ~d["Year"].isin(SKIP_YEARS)], d[d["Year"] == y].copy()
        for col, target in (("P_Up", "Up"), ("P_Down", "Down")):
            te[col] = make_model().fit(encode(tr, positions), tr[target]).predict_proba(encode(te, positions))[:, 1]
        out.append(te)
    return pd.concat(out, ignore_index=True)


def summary(p: pd.DataFrame) -> dict:
    from sklearn.metrics import roc_auc_score
    def top(score):
        return p[score.groupby(p["Year"]).rank(pct=True) > 1 - TOP]
    best = top(p["P_Up"])
    return {"n": int(len(p)), "all_up": _share(p["Up"]), "all_down": _share(p["Down"]),
            "auc": round(float(np.mean([roc_auc_score(g["Up"], g["P_Up"]) for _, g in p.groupby("Year")])), 3),
            "top10": {"n": int(len(best)), "up": _share(best["Up"]), "down": _share(best["Down"]),
                      "median": round(float(best["Chg"].median()), 3)},
            "youngest10_up": _share(top(-p["Age"])["Up"])}


def report(d: pd.DataFrame, live: pd.DataFrame = None) -> dict:
    last = int(d["Year"].max())
    p = evaluate(d, [y for y in range(FIRST_TEST, last + 1) if y not in SKIP_YEARS])
    bins = pd.cut(p["P_Up"], [0, .1, .2, .3, .4, .5, .6, .7, 1])
    rep = {"years": [FIRST_TEST, last], "skipped": list(SKIP_YEARS), "move": MOVE, "walk_forward": summary(p),
           "calibration": [{"range": [float(b.left), float(b.right)], "n": int(len(g)), "predicted": _share(g["P_Up"]),
                            "up": _share(g["Up"]), "down": _share(g["Down"])} for b, g in p.groupby(bins, observed=True)],
           "expensive": {"min_value": 3e7, "predicted": _share(p.loc[p["V0"] > 3e7, "P_Up"]),
                         "up": _share(p.loc[p["V0"] > 3e7, "Up"])}}
    if live is not None and len(live):
        q = evaluate(pd.concat([d, live], ignore_index=True), [int(live["Year"].iloc[0])])
        rep["latest"] = {"from": f"{int(live['Year'].iloc[0])}-01-05", "to": live.attrs.get("date"), **summary(q)}
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tm-dir", help="appearances/games/players/player_valuations .csv.gz dosyalarının klasörü")
    args = ap.parse_args(argv)
    tm = load(args.tm_dir)
    end = tm["val"]["date"].max()
    full = [y for y in range(FIRST_YEAR, end.year + 1) if pd.Timestamp(f"{y + 1}-01-05") <= end]
    d = label(pd.concat([cohort(tm, y) for y in full], ignore_index=True))
    live, y = None, full[-1] + 1
    if os.path.exists(LIVE_PATH) and pd.Timestamp(f"{y}-01-05") <= end:
        v = pd.read_csv(LIVE_PATH).drop_duplicates("player_id", keep="last").set_index("player_id")
        live = cohort(tm, y)
        live["V1"] = live["player_id"].map(v["market_value_in_eur"])
        live = label(live)
        live.attrs["date"] = str(v["scraped"].max())
    rep = report(d, live)
    cols = ["Year"] + FEATURES + ["Up", "Down"]
    d[cols].round(3).sort_values(cols).to_csv(TRAIN_PATH, index=False, compression={"method": "gzip", "mtime": 0})
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"{TRAIN_PATH}: {len(d)} satır, {os.path.getsize(TRAIN_PATH) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
