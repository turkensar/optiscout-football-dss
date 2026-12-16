"""
Transfermarkt'tan elle (tarayicidan) cekilen guncel kadro sayfalarini data/tm_live_values.csv'ye
yazar. Kaggle'daki Transfermarkt kopyasi (davidcariboo/player-scores) Temmuz 2026'dan beri
guncellenmedigi icin, Transfermarkt'in kendi piyasa degeri guncellemelerini (ör. Aralik 2026)
bu dosya tasir.

Girdi: kadro sayfalarindan cikarilmis satirlar (JSON listesi). Her satir:
    league, club, club_id, player_id, name, position, dob, foot, joined, contract, mv
    ör. {"league": "ES1", "club": "Real Madrid", "player_id": "108390", "mv": "€14.00M",
         "dob": "11/05/1992 (34)", "contract": "30/06/2028", ...}

build_market_values.load_transfermarkt bu dosyayi Kaggle verisinin ustune yazar: ayni oyuncu
numarasinda kulup, deger, sozlesme ve mevki guncellenir; Kaggle'da olmayan (yaz transferiyle
gelen yeni) oyuncular eklenir. Bir lig yeniden cekilince o ligin eski satirlari degistirilir.

Kullanim:
    python scripts/import_tm_live.py tm_es_de.json --date 2026-12-16
"""

import argparse
import json
import os
import re
import sys
from datetime import date

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE_PATH = os.path.join(BASE_DIR, "data", "tm_live_values.csv")
VERSIONS_PATH = os.path.join(BASE_DIR, "data", "data_versions.json")

# Transfermarkt lig kodu -> okunur ad (kenar cubugu ve README icin)
TM_LEAGUES = {
    "GB1": "Premier League", "ES1": "La Liga", "L1": "Bundesliga", "IT1": "Serie A", "FR1": "Ligue 1",
    "TR1": "Süper Lig", "PO1": "Primeira Liga", "NL1": "Eredivisie", "BE1": "Belçika", "GB2": "Championship",
    "BRA1": "Brasileirão", "AR1N": "Arjantin", "ARG1": "Arjantin", "MLS1": "MLS", "A1": "Avusturya", "C1": "İsviçre",
    "DK1": "Danimarka", "SC1": "İskoçya", "TS1": "Çekya", "KR1": "Hırvatistan", "PL1": "Polonya",
    "GR1": "Yunanistan", "SER1": "Sırbistan",
}


def parse_value(text) -> float:
    """'€14.00M' -> 14_000_000, '€900k' -> 900_000, '-' -> NaN"""
    if not isinstance(text, str):
        return float("nan")
    m = re.search(r"([\d.,]+)\s*(bn|m|k|th\.|mio\.?|tsd\.?)?", text.lower().replace("€", ""))
    if not m:
        return float("nan")
    num = float(m.group(1).replace(",", "."))
    unit = (m.group(2) or "").strip(".")
    mult = {"bn": 1e9, "m": 1e6, "mio": 1e6, "k": 1e3, "th": 1e3, "tsd": 1e3}.get(unit, 1.0)
    return num * mult


def parse_date(text):
    """'22/04/1992 (34)' ya da '30/06/2028' -> '1992-04-22'; bos ya da '-' -> None"""
    if not isinstance(text, str):
        return None
    m = re.search(r"(\d{1,2})[./](\d{1,2})[./](\d{4})", text)
    if not m:
        m2 = re.search(r"([A-Z][a-z]{2}) (\d{1,2}), (\d{4})", text)  # 'Jun 30, 2028'
        if not m2:
            return None
        return pd.to_datetime(m2.group(0), format="%b %d, %Y").strftime("%Y-%m-%d")
    d, mo, y = m.groups()
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"


def to_frame(rows: list, scraped: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "player_id": pd.to_numeric(df["player_id"], errors="coerce").astype("Int64"),
        "name": df["name"].str.strip(),
        "current_club_name": df["club"].str.strip(),
        "tm_league": df["league"],
        "sub_position": df.get("position"),
        "date_of_birth": df["dob"].map(parse_date),
        "foot": df.get("foot").replace({"": None, "-": None}),
        "contract_expiration_date": df["contract"].map(parse_date),
        "market_value_in_eur": df["mv"].map(parse_value),
        "scraped": scraped,
    })
    out = out[out["player_id"].notna()].drop_duplicates("player_id", keep="last")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_files", nargs="+")
    parser.add_argument("--date", default=date.today().isoformat(), help="cekim tarihi (YYYY-AA-GG)")
    parser.add_argument("--out", default=LIVE_PATH)
    args = parser.parse_args(argv)

    rows = []
    for path in args.json_files:
        with open(path, encoding="utf-8") as fh:
            rows.extend(json.load(fh))
    new = to_frame(rows, args.date)
    leagues = sorted(new["tm_league"].unique())
    if os.path.exists(args.out):
        old = pd.read_csv(args.out, dtype={"player_id": "Int64"})
        old = old[~old["tm_league"].isin(leagues)]
        old = old[~old["player_id"].isin(new["player_id"])]  # lig degistiren oyuncu: yeni satir gecerli
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["tm_league", "current_club_name", "name"])
    new.to_csv(args.out, index=False)

    if args.out == LIVE_PATH and os.path.exists(VERSIONS_PATH):
        with open(VERSIONS_PATH, encoding="utf-8") as fh:
            versions = json.load(fh)
        live = versions.get("transfermarkt_live", {})
        live.update({lg: args.date for lg in leagues})
        versions["transfermarkt_live"] = dict(sorted(live.items()))
        with open(VERSIONS_PATH, "w", encoding="utf-8") as fh:
            json.dump(versions, fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    for lg in leagues:
        part = new[new["tm_league"] == lg]
        print(f"{TM_LEAGUES.get(lg, lg)}: {part['current_club_name'].nunique()} kulup, {len(part)} oyuncu, "
              f"degeri olan {part['market_value_in_eur'].notna().sum()}")
    print(f"Yazildi: {args.out} ({len(new)} oyuncu)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
