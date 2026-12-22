"""
Geçmiş sezon özelliklerini üretir: `data/prev_seasons.csv` (Transfermarkt oyuncu kimliğine göre).

Kaynak: transfermarkt-datasets (CC0) maç bazında oyuncu kayıtları
    https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/appearances.csv.gz
    https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/games.csv.gz

Veri seti ~14 Avrupa liginin (Premier League, LaLiga, Serie A, Bundesliga, Ligue 1, Eredivisie,
Primeira Liga, Süper Lig, Belçika, İskoçya, Yunanistan, Danimarka, Rusya, Ukrayna), Avrupa
kupalarının ve milli takım turnuvalarının maçlarını içerir. Diğer liglerden gelen oyuncular için
satır yoktur; değer modeli eksik değerleri kendisi işler.

Üretilen sütunlar:
    P1_Min, P1_GA90, P1_Apps : son tamamlanan sezonda lig dakikası, (gol+asist)/90 (450+ dk), maç sayısı
    P2_Min, P2_GA90          : bir önceki sezon
    Career_Min               : veri setindeki toplam lig dakikası (deneyim)
    NT_Min                   : son ~2,5 yılda milli takım turnuvası dakikası (Dünya Kupası, EURO, Copa...)
    Europe_Min               : son sezonda Avrupa kupası dakikası (kulübün gücüne bağlıdır; performans
                               değeri modelinde KULLANILMAZ, yalnızca bilgi ve kulüp dahil tahmin için)

Kullanım:
    python scripts/build_prev_seasons.py
    python scripts/build_prev_seasons.py --appearances indirilen/appearances.csv.gz --games indirilen/games.csv.gz
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_PATH = os.path.join(DATA_DIR, "prev_seasons.csv")
VERSIONS_PATH = os.path.join(DATA_DIR, "data_versions.json")
R2 = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
EUROPE_SUBTYPES = {"uefa_champions_league", "uefa_europa_league", "uefa_conference_league"}
EUROPE_IDS = {"CL", "EL", "UCOL"}
MIN_FOR_RATE = 450      # G+A/90 bu dakikanın altında gürültü; boş bırakılır
NT_WINDOW_DAYS = 920    # ~2,5 yıl: son Dünya Kupası + kıta turnuvası
KEEP_SEASONS = 3        # yalnızca son sezonlarda oynamış oyuncular yazılır (dosya küçük kalsın)


def last_completed_season(games: pd.DataFrame) -> int:
    """Son tamamlanan lig sezonu. En son lig maçı Ağustos-Mayıs arasındaysa o sezon sürüyordur."""
    lg = games[games["competition_type"] == "domestic_league"]
    last = lg.loc[pd.to_datetime(lg["date"]).idxmax()]
    month = pd.Timestamp(last["date"]).month
    return int(last["season"]) - 1 if month >= 8 or month <= 5 else int(last["season"])


def build(app: pd.DataFrame, games: pd.DataFrame, season: int = None) -> tuple:
    g = games[["game_id", "season", "competition_type"]]
    a = app.merge(g, on="game_id", how="left")
    a["ga"] = a["goals"].fillna(0) + a["assists"].fillna(0)
    a["minutes_played"] = a["minutes_played"].fillna(0)
    p1 = season if season is not None else last_completed_season(games)
    league = a["competition_type"] == "domestic_league"

    def season_block(s: int, prefix: str, with_apps: bool) -> pd.DataFrame:
        grp = a[league & (a["season"] == s)].groupby("player_id")
        m, ga = grp["minutes_played"].sum(), grp["ga"].sum()
        out = pd.DataFrame({f"{prefix}_Min": m,
                            f"{prefix}_GA90": np.where(m >= MIN_FOR_RATE, ga / m.clip(lower=1) * 90, np.nan)})
        if with_apps:
            out[f"{prefix}_Apps"] = grp.size()
        return out

    out = season_block(p1, "P1", True).join(season_block(p1 - 1, "P2", False), how="outer")
    out["Career_Min"] = a[league].groupby("player_id")["minutes_played"].sum()
    end = pd.to_datetime(a["date"]).max()
    nt = (a["competition_type"] == "national_team_competition") & \
        (pd.to_datetime(a["date"]) >= end - pd.Timedelta(days=NT_WINDOW_DAYS))
    out["NT_Min"] = a[nt].groupby("player_id")["minutes_played"].sum()
    eu = a["competition_id"].isin(EUROPE_IDS) & (a["season"] == p1)
    out["Europe_Min"] = a[eu].groupby("player_id")["minutes_played"].sum()

    recent = a[league & (a["season"] > p1 - KEEP_SEASONS)]["player_id"].unique()
    out = out[out.index.isin(recent)]
    for c in ["NT_Min", "Europe_Min", "P1_Min", "P2_Min", "Career_Min", "P1_Apps"]:
        out[c] = out[c].fillna(0)
    out["P1_GA90"] = out["P1_GA90"].round(3)
    out["P2_GA90"] = out["P2_GA90"].round(3)
    out = out.astype({c: int for c in ["P1_Min", "P2_Min", "Career_Min", "NT_Min", "Europe_Min", "P1_Apps"]})
    out.index.name = "TM_Player_ID"
    return out.reset_index().sort_values("TM_Player_ID"), p1, end.date().isoformat()


def update_versions(season: int, data_end: str) -> None:
    try:
        with open(VERSIONS_PATH, encoding="utf-8") as f:
            v = json.load(f)
    except (OSError, ValueError):
        v = {}
    v["prev_seasons"] = {"season": f"{season}-{(season + 1) % 100:02d}", "data_end": data_end,
                         "source": "transfermarkt-datasets (CC0)"}
    with open(VERSIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--appearances", default=f"{R2}/appearances.csv.gz")
    ap.add_argument("--games", default=f"{R2}/games.csv.gz")
    ap.add_argument("--season", type=int, help="Son tamamlanan sezonun başlangıç yılı (ör. 2025 = 2025-26)")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args(argv)
    app = pd.read_csv(args.appearances, usecols=["game_id", "player_id", "date", "competition_id",
                                                  "goals", "assists", "minutes_played"])
    games = pd.read_csv(args.games, usecols=["game_id", "season", "date", "competition_type"])
    out, season, end = build(app, games, args.season)
    text = out.to_csv(index=False, lineterminator="\n")
    try:
        with open(args.out, encoding="utf-8") as f:
            unchanged = f.read() == text
    except OSError:
        unchanged = False
    label = f"sezon {season}-{(season + 1) % 100:02d}, veri sonu {end}"
    if unchanged:
        print(f"Geçmiş sezon verisi değişmedi ({label}).")
        return 0
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    if args.out == OUT_PATH:
        update_versions(season, end)
    print(f"{len(out)} oyuncu, {label} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
