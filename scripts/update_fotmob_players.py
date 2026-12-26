"""
FotMob oyuncu istatistikleri: xG, xA, xGOT, yaratilan sans, buyuk firsat yaratma, rakip ceza
sahasinda topla bulusma, cizgi kiran pas, top kazanma, onde top kazanma, savunma aksiyonu,
pas ve dribbling basarisi, kalecide onlenen gol ve FotMob reytingi. Ayrica skora girmeyen, yalnizca
oyuncu profilinde gosterilen ayrintilar: mudahale, pas arasi, uzaklastirma, blok, suta yol acan
hata, kacirilan buyuk sans, kazandirilan/yaptirilan penalti, isabetli uzun top, kalecide yuksek top
alma ve kaleden cikis.

Kaynak: data.fotmob.com lig istatistik dosyalari (tarayici gerekmez). Lig ve sezon numaralari
data/fotmob_leagues.json'dadir (update_team_style.py ile ortak).

Eslestirme: FotMob takimi -> FBref kulubu (update_team_style.match_clubs), sonra ayni kulup
icinde oyuncu adlari (build_market_values.name_score + macar algoritmasi). Cikti FBref'in
Row_Key'i ile data/fotmob_players.csv'ye yazilir; data_processor bunu oyuncu verisine ekler.

Kapsam (0 ile "bilinmiyor" karistirilmaz):
  - "Toplam" listelerinde (xG, xA, sans, hata...) yer almayan ama dakikasi olan oyuncu 0 sayilir.
    Lig bu listeyi hic vermiyorsa (ör. Hirvatistan, Cekya ve Sirbistan'da xG) herkes bos kalir.
  - "90 dakika basina" listeleri yalnizca takiminin maclarinin yaklasik yarisinda oynayanlari icerir
    (esik dakika degil MAC sayisidir). Esigi gecip listede olmayan 0, gecmeyen bos kalir. Esigi
    gecenler isabetli pas listesinden okunur: oynayan herkesin en az bir isabetli pasi vardir.
  - Oranlar (pas %, reyting) ve yalnizca kalecilere ozgu onlenen gol hic doldurulmaz.

Kullanim:
    python scripts/update_fotmob_players.py
    python scripts/update_fotmob_players.py --league super_lig
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from scripts.build_market_values import name_score, normalize  # noqa: E402
from scripts.update_team_style import (BIG5_COMP, CONFIG_PATH, DATA_DIR, SEASON,  # noqa: E402
                                       fetch_json, match_clubs)

OUT_PATH = os.path.join(DATA_DIR, "fotmob_players.csv")

# dosya -> (sutun, alan, tur)
#   alan: "value" (StatValue) ya da "sub" (SubStatValue)
#   tur : "count" toplam sayi: lig bu listeyi veriyorsa listede olmayan 0, vermiyorsa herkes bos
#         "count90" 90'lik listeden toplam: listede olmayan, mac esigini gectiyse 0, gecmediyse bos
#         "per90" count90 gibi, ama toplam verilmez; 90'lik degerden hesaplanir (deger x dakika / 90)
#         "per90count" per90 gibi, tam sayiya yuvarlanir. Kaleciler bu listede hic yoktur (0 degil,
#         bilinmiyor): bos kalir
#         "rate" oran, ortalama ya da yalnizca listedekiler icin anlamli deger (yoksa bos)
PLAYER_STATS = {
    "expected_goals": [("FM_xG", "value", "count")],
    "expected_assists": [("FM_xA", "value", "count")],
    "expected_goalsontarget": [("FM_xGOT", "value", "count")],
    "total_att_assist": [("FM_Chances", "value", "count")],
    "big_chance_created": [("FM_BigChances_Created", "value", "count")],
    "touches_in_opp_box": [("FM_Box_Touches", "sub", "count90")],
    "lbp_total": [("FM_Line_Breaking", "sub", "count90")],
    "ball_recovery": [("FM_Recoveries", "sub", "count90")],
    "defensive_contributions": [("FM_Def_Actions", "sub", "count90")],
    "poss_won_att_3rd": [("FM_Poss_Won_Att3rd", "value", "per90")],
    "won_contest": [("FM_Dribbles", "value", "per90"), ("FM_Dribble_Pct", "sub", "rate")],
    "accurate_pass": [("FM_Acc_Pass_p90", "value", "rate"), ("FM_Pass_Pct", "sub", "rate")],
    "accurate_long_balls": [("FM_Long_Ball_Pct", "sub", "rate"), ("FM_Acc_Long_Balls", "value", "per90count")],
    "_goals_prevented": [("FM_Goals_Prevented", "value", "rate")],
    "rating": [("FM_Rating", "value", "rate")],
    "goals": [("FM_Pen_Goals", "sub", "count")],  # penaltisiz xG icin (data_processor._non_penalty_xg)
    # Profil ayrintilari (skora girmez; data_processor.FOTMOB_DETAIL)
    "total_tackle": [("FM_Tackles", "sub", "count90")],
    "interception": [("FM_Interceptions", "sub", "count90")],
    "effective_clearance": [("FM_Clearances", "sub", "count90")],
    "outfielder_block": [("FM_Blocks", "sub", "count90")],
    "error_lead_to_shot": [("FM_Errors_Shot", "value", "count")],
    "big_chance_missed": [("FM_BigChances_Missed", "value", "count")],
    "penalty_won": [("FM_Pens_Won", "value", "count")],
    "penalty_conceded": [("FM_Pens_Conceded", "value", "count")],
    "total_high_claim": [("FM_High_Claims", "sub", "count90")],
    "total_keeper_sweeper": [("FM_Sweeper", "sub", "count90")],
}
QUALIFIER_STAT = "accurate_pass"  # mac esigini gecen herkes bu listededir (bkz. "count90")
KEEPER_STAT = "total_high_claim"  # yalnizca kaleciler; 22 ligin hepsinde var


def fetch_league_players(league_id: int, season_id: int, pause: float = 0.3) -> pd.DataFrame:
    base = f"https://data.fotmob.com/stats/{league_id}/season/{season_id}/"
    mins = fetch_json(base + "mins_played.json")
    if not mins:
        return pd.DataFrame()
    rows = {}
    for r in mins["TopLists"][0]["StatList"]:
        rows[r["ParticiantId"]] = {"FotMob_Player_Id": r["ParticiantId"], "FotMob_Name": r["ParticipantName"],
                                   "FotMob_Team": r.get("TeamName"), "FM_Min": r.get("StatValue"),
                                   "FM_MP": r.get("SubStatValue")}
    lists = {}
    for stat in PLAYER_STATS:
        time.sleep(pause)
        lists[stat] = fetch_json(base + stat + ".json")
    qualified, keepers = ({r["ParticiantId"] for r in lists[s]["TopLists"][0]["StatList"]} if lists.get(s) else set()
                          for s in (QUALIFIER_STAT, KEEPER_STAT))
    for stat, outs in PLAYER_STATS.items():
        j = lists[stat]
        if not j:
            continue  # lig bu istatistigi vermiyor: 0 degil, bilinmiyor
        seen = set()
        for r in j["TopLists"][0]["StatList"]:
            pid = r["ParticiantId"]
            if pid not in rows:
                continue
            seen.add(pid)
            for col, field, kind in outs:
                v = r.get("StatValue" if field == "value" else "SubStatValue")
                if kind in ("per90", "per90count") and v is not None:
                    v = v * (r.get("MinutesPlayed") or 0) / 90.0
                    if kind == "per90count":
                        v = float(round(v))
                rows[pid][col] = v
        zero_for = {"count": set(rows), "count90": qualified, "per90": qualified, "per90count": qualified - keepers}
        for col, _, kind in outs:
            for pid in (zero_for.get(kind, set()) & rows.keys()) - seen:
                rows[pid].setdefault(col, 0.0)
    return pd.DataFrame(rows.values())


def fbref_players() -> pd.DataFrame:
    """lig klasoru, Squad, Player, Born, Row_Key (data_processor ile ayni anahtar)."""
    frames = []
    light = os.path.join(DATA_DIR, f"players_data_light-{SEASON}.csv")
    if os.path.exists(light):
        d = pd.read_csv(light, usecols=["Player", "Squad", "Born", "Comp"])
        d["League_Folder"] = d["Comp"].map(BIG5_COMP)
        frames.append(d.drop(columns="Comp"))
    for path in glob.glob(os.path.join(DATA_DIR, "leagues", f"*-{SEASON}.csv")):
        d = pd.read_csv(path, usecols=["Player", "Squad", "Born"])
        d["League_Folder"] = os.path.basename(path).split(f"-{SEASON}")[0]
        frames.append(d)
    fb = pd.concat(frames, ignore_index=True).dropna(subset=["Player", "Squad"])
    # data_processor ile ayni anahtar: dogum yili bilinmiyorsa 0
    born = pd.to_numeric(fb["Born"], errors="coerce").fillna(0).astype(int).astype(str)
    fb["Row_Key"] = fb["Player"].astype(str) + "|" + born + "|" + fb["Squad"].astype(str)
    return fb.drop_duplicates("Row_Key")


def match_players(fm: pd.DataFrame, fb: pd.DataFrame) -> pd.Series:
    """FotMob satirlari -> FBref Row_Key (ayni kulup icinde). Eslesmeyen NaN."""
    from scipy.optimize import linear_sum_assignment
    out = pd.Series(np.nan, index=fm.index, dtype=object)
    for squad, g in fm.groupby("Squad"):
        cands = fb[fb["Squad"] == squad]
        if cands.empty:
            continue
        a = [normalize(x) for x in g["FotMob_Name"]]
        b = [normalize(x) for x in cands["Player"]]
        m = np.array([[name_score(x, y)[1] for y in b] for x in a])
        ri, ci = linear_sum_assignment(-m)
        for i, j in zip(ri, ci):
            if m[i, j] >= 0.85:
                out.loc[g.index[i]] = cands["Row_Key"].iloc[j]
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--league", action="append", help="yalnizca bu lig klasor(ler)i")
    parser.add_argument("--out", default=OUT_PATH)
    args = parser.parse_args(argv)

    with open(CONFIG_PATH, encoding="utf-8") as fh:
        leagues = json.load(fh)["leagues"]
    if args.league:
        leagues = {k: v for k, v in leagues.items() if k in args.league}
    fb = fbref_players()

    frames, problems = [], []
    for folder, (league_id, season_id) in leagues.items():
        try:
            fm = fetch_league_players(league_id, season_id)
        except Exception as exc:  # tek lig hatasi digerlerini durdurmaz
            problems.append(f"{folder}: {exc}")
            continue
        if fm.empty:
            problems.append(f"{folder}: veri yok (sezon numarasi eskimis olabilir)")
            continue
        lfb = fb[fb["League_Folder"] == folder]
        clubs = match_clubs(fm["FotMob_Team"].dropna().unique().tolist(), lfb["Squad"].unique().tolist(), folder)
        fm["Squad"] = fm["FotMob_Team"].map(lambda t: clubs.get(t, (None, 0))[0])
        fm["Row_Key"] = match_players(fm, lfb)
        played = fm["FM_Min"].fillna(0) >= 90
        rate = fm.loc[played, "Row_Key"].notna().mean() if played.any() else 0
        print(f"{folder}: {len(fm)} oyuncu, 90+ dk oynayanlarin %{rate * 100:.0f}'i FBref ile eslesti")
        frames.append(fm.assign(League_Folder=folder))

    if not frames:
        print("Hic veri cekilemedi.", file=sys.stderr)
        return 1
    out = pd.concat(frames, ignore_index=True)
    out = out[out["Row_Key"].notna()]
    if args.league and os.path.exists(args.out):  # kismi guncelleme: diger ligleri koru
        old = pd.read_csv(args.out)
        out = pd.concat([old[~old["League_Folder"].isin(out["League_Folder"])], out], ignore_index=True)
    stat_cols = [c for outs in PLAYER_STATS.values() for c, _, _ in outs]
    cols = ["Row_Key", "League_Folder", "FotMob_Player_Id", "FotMob_Name", "FM_Min", "FM_MP"] + stat_cols
    out = out.reindex(columns=cols).drop_duplicates("Row_Key").sort_values(["League_Folder", "Row_Key"])
    out[stat_cols] = out[stat_cols].round(3)
    out.to_csv(args.out, index=False)
    print(f"Yazildi: {args.out} ({len(out)} oyuncu)")
    for p in problems:
        print("UYARI:", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
