"""
Takim stili verisi: FotMob'un lig istatistik dosyalarindan (data.fotmob.com) her takimin
sezon istatistiklerini ceker ve FBref kulup adlariyla eslestirip data/team_style.csv'ye yazar.

Cekilenler (takim basina): topa sahip olma, xG ve yenen xG, isabetli pas / uzun top / orta,
rakip ceza sahasinda topla bulusma, son ucte birde top kazanma, top kapma, araya girme,
buyuk firsat, isabetli sut, gol ve yenen gol. Bu ham sayilardan stil profili team_style.py'de
hesaplanir.

Lig ve sezon numaralari data/fotmob_leagues.json'dadir. Sezon numarasi her sezon degisir:
FotMob'da ligin "Stats" sayfasindaki data.fotmob.com/stats/<lig>/season/<NO>/ baglantisindan
alinir.

Kullanim:
    python scripts/update_team_style.py
    python scripts/update_team_style.py --league super_lig

Not: FotMob verisi ticari olmayan kullanim icindir; repoya yalnizca takim duzeyinde
toplam/ortalama sayilar yazilir.
"""

import argparse
import difflib
import glob
import gzip
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CONFIG_PATH = os.path.join(DATA_DIR, "fotmob_leagues.json")
OUT_PATH = os.path.join(DATA_DIR, "team_style.csv")
SEASON = "2026_2027"

# FotMob dosya adi -> cikti sutunu
STATS = {
    "possession_percentage_team": "Poss",
    "expected_goals_team": "xG",
    "expected_goals_conceded_team": "xGA",
    "accurate_pass_team": "Acc_Pass_pm",
    "accurate_long_balls_team": "Long_Balls_pm",
    "accurate_cross_team": "Crosses_pm",
    "touches_in_opp_box_team": "Box_Touches",
    "poss_won_att_3rd_team": "Poss_Won_Att3rd_pm",
    "interception_team": "Int_pm",
    "total_tackle_team": "Tkl_pm",
    "big_chance_team": "Big_Chances",
    "ontarget_scoring_att_team": "SoT_pm",
    "goals_team_match": "Goals_pm",
    "goals_conceded_team_match": "GA_pm",
}

BIG5_COMP = {"eng Premier League": "premier_league", "es La Liga": "la_liga", "de Bundesliga": "bundesliga",
             "it Serie A": "serie_a", "fr Ligue 1": "ligue_1"}

# Adi benzerlikle bulunamayan kulupler: (lig, FotMob adi) -> FBref adi
ALIASES = {
    ("mls", "Los Angeles FC"): "LAFC",
    ("mls", "LA Galaxy"): "LA Galaxy",
    ("mls", "New York City FC"): "NYCFC",
    ("championship", "Wolverhampton Wanderers"): "Wolves",
    ("championship", "Queens Park Rangers"): "QPR",
    ("bundesliga", "Borussia Mönchengladbach"): "Gladbach",
    ("danish_superliga", "OB"): "Odense",
    ("danish_superliga", "FC København"): "FC Copenhagen",
    ("serbian_superliga", "FK Crvena Zvezda"): "Red Star",
    ("austrian_bundesliga", "Wolfsberger AC"): "RZ Pellets WAC",
    ("ligue_1", "Paris Saint-Germain"): "Paris SG",
    ("eredivisie", "PSV Eindhoven"): "PSV",
    ("scottish_premiership", "Heart of Midlothian"): "Hearts",
}

STOP = r"\b(fc|fk|cf|sc|ac|afc|cd|sk|club|de|da|do|del|calcio|sv|vfb|vfl|tsg|bk|if|nk|ks|ud|rc|as|ssc|us|ss|og|kv|kaa|krc|rsc|royal|united|city)\b"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", re.sub(STOP, " ", s)).strip()


def name_score(a: str, b: str) -> float:
    """Iki kulup adinin benzerligi (0-1). Kisaltma/onek iliskisi ('Atletico MG' ~ 'Atletico Mineiro') guclu sayilir."""
    a, b = _norm(a), _norm(b)
    r = difflib.SequenceMatcher(None, a, b).ratio()
    ta, tb = a.split(), b.split()

    def covers(x, y):
        return all(any(v.startswith(u) or u.startswith(v) for v in y) for u in x)
    if ta and tb and (covers(ta, tb) or covers(tb, ta)):
        r = max(r, 0.9)
    return r


def match_clubs(fotmob_names: list, fbref_names: list, league: str) -> dict:
    """FotMob adlarini ayni ligdeki FBref adlarina birebir esler (macar algoritmasi)."""
    from scipy.optimize import linear_sum_assignment
    fbref_names = sorted(set(fbref_names))
    out = {}
    rest = []
    for t in fotmob_names:
        alias = ALIASES.get((league, t))
        if alias in fbref_names:
            out[t] = (alias, 1.0)
        elif t in fbref_names:
            out[t] = (t, 1.0)
        else:
            rest.append(t)
    free = [f for f in fbref_names if f not in {v[0] for v in out.values()}]
    if rest and free:
        m = np.array([[name_score(t, f) for f in free] for t in rest])
        ri, ci = linear_sum_assignment(-m)
        for i, j in zip(ri, ci):
            if m[i, j] >= 0.35:  # cok zayif eslesme: guvenilmez, birakilir
                out[rest[i]] = (free[j], float(m[i, j]))
    return out


def fbref_clubs() -> dict:
    """lig klasoru -> FBref kulup adlari"""
    clubs = {}
    light = os.path.join(DATA_DIR, f"players_data_light-{SEASON}.csv")
    if os.path.exists(light):
        d = pd.read_csv(light, usecols=["Squad", "Comp"])
        for comp, folder in BIG5_COMP.items():
            clubs[folder] = d.loc[d["Comp"] == comp, "Squad"].dropna().unique().tolist()
    for path in glob.glob(os.path.join(DATA_DIR, "leagues", f"*-{SEASON}.csv")):
        folder = os.path.basename(path).split(f"-{SEASON}")[0]
        clubs[folder] = pd.read_csv(path, usecols=["Squad"])["Squad"].dropna().unique().tolist()
    return clubs


def fetch_json(url: str, tries: int = 3):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return None  # bu ligde bu istatistik yok (ör. xG verilmeyen ligler; S3 403 doner)
            if attempt == tries - 1:
                raise
        except Exception:
            if attempt == tries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    return None


def fetch_league(folder: str, league_id: int, season_id: int, pause: float = 0.3) -> pd.DataFrame:
    rows = {}
    for stat, col in STATS.items():
        j = fetch_json(f"https://data.fotmob.com/stats/{league_id}/season/{season_id}/{stat}.json")
        time.sleep(pause)
        if not j:
            continue
        for t in j.get("TopLists", [{}])[0].get("StatList", []):
            r = rows.setdefault(t["TeamId"], {"League_Folder": folder, "FotMob_Team": t["ParticipantName"],
                                              "FotMob_Id": t["TeamId"]})
            r[col] = t.get("StatValue")
            r["Matches"] = max(r.get("Matches") or 0, t.get("MatchesPlayed") or 0)
    return pd.DataFrame(rows.values())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--league", action="append", help="yalnizca bu lig klasor(ler)i")
    parser.add_argument("--out", default=OUT_PATH)
    args = parser.parse_args(argv)

    with open(CONFIG_PATH, encoding="utf-8") as fh:
        leagues = json.load(fh)["leagues"]
    if args.league:
        leagues = {k: v for k, v in leagues.items() if k in args.league}
    clubs = fbref_clubs()

    frames, problems = [], []
    for folder, (league_id, season_id) in leagues.items():
        try:
            df = fetch_league(folder, league_id, season_id)
        except Exception as exc:  # tek lig hatasi digerlerini durdurmaz
            problems.append(f"{folder}: {exc}")
            continue
        if df.empty:
            problems.append(f"{folder}: veri yok (sezon numarasi eskimis olabilir)")
            continue
        mapping = match_clubs(df["FotMob_Team"].tolist(), clubs.get(folder, []), folder)
        df["Squad"] = df["FotMob_Team"].map(lambda t: mapping.get(t, (None, 0))[0])
        df["Name_Match"] = df["FotMob_Team"].map(lambda t: round(mapping.get(t, (None, 0))[1], 2))
        unmatched = df.loc[df["Squad"].isna(), "FotMob_Team"].tolist()
        if unmatched:
            problems.append(f"{folder}: FBref'te bulunamayan kulup(ler): {', '.join(unmatched)}")
        print(f"{folder}: {len(df)} takim, {int(df['Matches'].max())} mac")
        frames.append(df)

    if not frames:
        print("Hic veri cekilemedi.", file=sys.stderr)
        return 1
    out = pd.concat(frames, ignore_index=True)
    if args.league and os.path.exists(args.out):  # kismi guncelleme: diger ligleri koru
        old = pd.read_csv(args.out)
        out = pd.concat([old[~old["League_Folder"].isin(out["League_Folder"])], out], ignore_index=True)
    cols = ["League_Folder", "Squad", "FotMob_Team", "FotMob_Id", "Name_Match", "Matches"] + list(STATS.values())
    out = out.reindex(columns=cols).sort_values(["League_Folder", "Squad"])
    out.to_csv(args.out, index=False)
    print(f"Yazildi: {args.out} ({len(out)} takim)")
    for p in problems:
        print("UYARI:", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
