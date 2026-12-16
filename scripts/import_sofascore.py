"""
Sofascore oyuncu sezon istatistikleri: ikili mucadele ve hava topu kazanma (sayi ve yuzde),
top kaybi, son ucte birde isabetli pas, kilit pas ve Sofascore reytingi.

Sofascore'un JSON servisi tarayici disindan gelen istekleri engelledigi icin veri, sitenin
turnuva sayfasi acikken tarayicidan yavasca cekilir ve JSON olarak kaydedilir. Bu betik o
JSON'u FBref oyunculariyla esler ve data/sofascore_players.csv'ye yazar.

Eslestirme FotMob ile aynidir: Sofascore takimi -> FBref kulubu, sonra ayni kulup icinde oyuncu
adi (scripts/update_fotmob_players.match_players).

Kullanim:
    python scripts/import_sofascore.py sofascore.json --date 2026-12-16
"""

import argparse
import json
import os
import sys
from datetime import date

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from scripts.update_fotmob_players import fbref_players, match_players  # noqa: E402
from scripts.update_team_style import DATA_DIR, match_clubs  # noqa: E402

OUT_PATH = os.path.join(DATA_DIR, "sofascore_players.csv")
VERSIONS_PATH = os.path.join(DATA_DIR, "data_versions.json")

COLUMNS = {
    "minutesPlayed": "SS_Min",
    "totalDuelsWon": "SS_Duels_Won",
    "totalDuelsWonPercentage": "SS_Duel_Pct",
    "aerialDuelsWon": "SS_Aerials_Won",
    "aerialDuelsWonPercentage": "SS_Aerial_Pct",
    "groundDuelsWonPercentage": "SS_Ground_Duel_Pct",
    "possessionLost": "SS_Poss_Lost",
    "dispossessed": "SS_Dispossessed",
    "accurateFinalThirdPasses": "SS_Final_Third_Passes",
    "keyPasses": "SS_Key_Passes",
    "rating": "SS_Rating",
}


def build(rows: list) -> pd.DataFrame:
    ss = pd.DataFrame(rows).rename(columns=COLUMNS)
    ss = ss.rename(columns={"name": "FotMob_Name", "team": "FotMob_Team"})  # match_players bu adlari bekler
    fb = fbref_players()
    frames = []
    for folder, g in ss.groupby("league"):
        lfb = fb[fb["League_Folder"] == folder]
        clubs = match_clubs(g["FotMob_Team"].dropna().unique().tolist(), lfb["Squad"].unique().tolist(), folder)
        g = g.copy()
        g["Squad"] = g["FotMob_Team"].map(lambda t: clubs.get(t, (None, 0))[0])
        g["Row_Key"] = match_players(g, lfb)
        played = g["SS_Min"].fillna(0) >= 90
        rate = g.loc[played, "Row_Key"].notna().mean() if played.any() else 0
        print(f"{folder}: {len(g)} oyuncu, 90+ dk oynayanlarin %{rate * 100:.0f}'i FBref ile eslesti")
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    out = out[out["Row_Key"].notna()].rename(columns={"FotMob_Name": "SS_Name", "player_id": "SS_Player_Id"})
    cols = ["Row_Key", "league", "SS_Player_Id", "SS_Name"] + list(COLUMNS.values())
    # Ayni FBref satirina iki Sofascore kaydi dusmesin (ör. sezon ici transfer): cok oynayan kalir
    return (out.reindex(columns=cols).sort_values("SS_Min", ascending=False)
            .drop_duplicates("Row_Key").sort_values(["league", "Row_Key"]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_files", nargs="+")
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--out", default=OUT_PATH)
    args = parser.parse_args(argv)
    rows = []
    for path in args.json_files:
        with open(path, encoding="utf-8") as fh:
            rows.extend(json.load(fh))
    out = build(rows)
    out.to_csv(args.out, index=False)
    print(f"Yazildi: {args.out} ({len(out)} oyuncu)")
    if args.out == OUT_PATH and os.path.exists(VERSIONS_PATH):
        with open(VERSIONS_PATH, encoding="utf-8") as fh:
            versions = json.load(fh)
        versions["sofascore_updated"] = args.date
        with open(VERSIONS_PATH, "w", encoding="utf-8") as fh:
            json.dump(versions, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
