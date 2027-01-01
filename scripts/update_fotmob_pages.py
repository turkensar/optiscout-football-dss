"""
FotMob oyuncu sayfalarindan ayrintilar: calim yeme, isabetli orta, kalecide gole yol acan hata,
penaltisiz xG, oyuncu sahadayken yenen gol ve xG, gollerin atilis bicimi.

Bu bilgiler toplu lig listelerinde yoktur; her oyuncunun herkese acik sayfasi (fotmob.com/players/...)
tek tek okunur. Bu yuzden varsayilan kapsam yalnizca Super Lig'dir, istekler araliklidir ve haftalik ise
bagli degildir: elle, seyrek calistirilir. /api adresleri kullanilmaz (robots.txt yasaklar); site engel
cikarirsa (403/429 ya da veri icermeyen sayfa) betik durur, engel asilmaya calisilmaz.

Sezon icinde lig degistiren oyuncunun sayfasi eski ligini gosterebilir: dakika (kalecide mac sayisi)
data/fotmob_players.csv ile tutmuyorsa oyuncu atlanir. Sayfada yer almayan sayi 0'dir (FotMob sifirlari yazmaz), oran ise bos kalir.
Cikti: data/fotmob_pages.csv (yalnizca profil sayfasinda gosterilir, skora girmez).

Kullanim:
    python scripts/update_fotmob_pages.py
    python scripts/update_fotmob_pages.py --league super_lig --min-minutes 90
    python scripts/update_fotmob_pages.py --big5 --missing --min-minutes 270   # 5 buyuk lig, ~1-2 saat

--missing: dosyada olmayanlari ceker ve her 50 oyuncuda bir kaydeder. Yarida kesilirse (Ctrl+C, internet,
sitenin durdurmasi) okunanlar kaybolmaz; ayni komut kaldigi yerden devam eder.
"""

import argparse
import datetime as dt
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LISTS_PATH = os.path.join(BASE_DIR, "data", "fotmob_players.csv")
OUT_PATH = os.path.join(BASE_DIR, "data", "fotmob_pages.csv")
MINUTE_TOLERANCE = 200  # sayfa dogru ligi gosteriyorsa en fazla ~2 mac fark (liste daha eski olabilir)
BIG5 = ["premier_league", "la_liga", "serie_a", "bundesliga", "ligue_1"]
SAVE_EVERY = 50         # --missing ile calisirken ara kayit
EXACT = 5               # sayfada once baska lig listeleniyorsa dakika birebir tutmali


class Blocked(RuntimeError):
    """Site istegi geri cevirdi: durulur."""


def fetch_page(player_id: int) -> dict:
    """Oyuncu sayfasindaki veri; sayfa yoksa bos sozluk."""
    req = urllib.request.Request(f"https://www.fotmob.com/players/{player_id}/x",
                                 headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                raw = resp.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {}
            if exc.code in (401, 403, 429):
                raise Blocked(f"HTTP {exc.code}") from exc
            if attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        time.sleep(3 * (attempt + 1))
    html = (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("utf-8", "replace")
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise Blocked("sayfada veri yok (dogrulama ekrani olabilir)")
    return json.loads(m.group(1))["props"]["pageProps"].get("data") or {}


def _num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


def parse_page(data: dict) -> dict:
    """Sayfa verisi -> satir. Istatistik yoksa bos sozluk."""
    season = data.get("firstSeasonStats") or {}
    groups = (season.get("statsSection") or {}).get("items") or []
    s = {i.get("localizedTitleId"): _num(i.get("statValue")) for g in groups for i in g.get("items", [])}
    top = {i.get("title"): _num(i.get("statValue")) for i in (season.get("topStatCard") or {}).get("items", [])}
    if not s or not (top.get("Minutes") or top.get("Matches")):
        return {}
    first = (((data.get("statSeasons") or [{}])[0]).get("tournaments") or [{}])[0]
    out = {"League_Id": first.get("tournamentId"), "FP_MP": top.get("Matches"), "FP_Min": top.get("Minutes")}
    if "keeper_high_claim" in s or "saves" in s:
        out["FP_Errors_Goal"] = s.get("error_led_to_goal", 0.0)  # yalnizca kaleci sayfalarinda verilir
        return out
    out.update({"FP_Dribbled_Past": s.get("dribbled_past") or 0.0, "FP_Crosses": s.get("crosses_succeeeded") or 0.0,
                "FP_Cross_Pct": s.get("crosses_succeeeded_accuracy"), "FP_npxG": s.get("non_penalty_xg") or 0.0,
                "FP_OnPitch_GA": s.get("goals_conceded_while_on_pitch") or 0.0,
                "FP_OnPitch_xGA": s.get("expected_goals_against_while_on_pitch")})
    goals = [x for x in season.get("shotmap") or [] if x.get("eventType") == "Goal" and not x.get("isOwnGoal")]
    if len(goals) == (s.get("goals") or 0):  # sut haritasi eksikse dagilim yazilmaz
        out["FP_Goals"] = len(goals)
        for col, key, val in (("FP_Goals_Left", "shotType", "LeftFoot"), ("FP_Goals_Right", "shotType", "RightFoot"),
                              ("FP_Goals_Head", "shotType", "Header"), ("FP_Goals_OutBox", "box", "OutsideBox"),
                              ("FP_Goals_Pen", "situation", "Penalty"), ("FP_Goals_FK", "situation", "FreeKick")):
            out[col] = sum(x.get(key) == val for x in goals)
    return out


def same_league(row: dict, league_id: int, minutes: float, matches: float) -> bool:
    """Sayfadaki sayilar bu ligin mi? Kaleci sayfasi dakika vermez, mac sayisina bakilir."""
    first = row["League_Id"] == league_id
    if row["FP_Min"] is None:
        return abs((row["FP_MP"] or 0) - matches) <= (2 if first else 0)
    return abs(row["FP_Min"] - minutes) <= (MINUTE_TOLERANCE if first else EXACT)


def save(old: pd.DataFrame, rows: list, path: str) -> None:
    """Eski satirlar + yeni okunanlar. Once gecici dosyaya yazilir: kayit sirasinda kesilirse eski dosya bozulmaz."""
    out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if len(old) else pd.DataFrame(rows)
    tmp = path + ".tmp"
    out.sort_values(["League_Folder", "Row_Key"]).to_csv(tmp, index=False)
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", action="append", help="lig klasoru (varsayilan super_lig)")
    ap.add_argument("--big5", action="store_true", help="5 buyuk lig")
    ap.add_argument("--min-minutes", type=int, default=90)
    ap.add_argument("--pause", type=float, default=1.5)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--missing", action="store_true", help="yalnizca dosyada olmayan oyunculari cek")
    args = ap.parse_args(argv)
    leagues = (args.league or []) + (BIG5 if args.big5 else []) or ["super_lig"]
    with open(os.path.join(BASE_DIR, "data", "fotmob_leagues.json"), encoding="utf-8") as fh:
        ids = {k: v[0] for k, v in json.load(fh)["leagues"].items()}
    lists = pd.read_csv(LISTS_PATH)
    todo = lists[lists["League_Folder"].isin(leagues) & (lists["FM_Min"] >= args.min_minutes)]
    old = pd.read_csv(args.out) if os.path.exists(args.out) and args.missing else None
    if old is not None:
        todo = todo[~todo["Row_Key"].isin(old["Row_Key"])]
    elif args.missing:
        old = pd.DataFrame()
    print(f"{len(todo)} oyuncu okunacak, yaklasik {len(todo) * (args.pause + 1.2) / 60:.0f} dakika.", flush=True)
    rows, skipped, stopped = [], [], None
    for n, r in enumerate(todo.itertuples(), 1):
        try:
            row = parse_page(fetch_page(int(r.FotMob_Player_Id)))
        except (Blocked, KeyboardInterrupt) as exc:
            stopped = f"FotMob istegi geri cevirdi ({exc})" if isinstance(exc, Blocked) else "elle durduruldu"
            break
        except (OSError, ValueError, KeyError) as exc:
            row = {}
            print(f"UYARI: {r.Row_Key}: {exc}")
        if row and same_league(row, ids[r.League_Folder], r.FM_Min, r.FM_MP):
            row = {k: v for k, v in row.items() if k not in ("League_Id", "FP_MP")}
            row["FP_Min"] = row["FP_Min"] or r.FM_Min
            rows.append({"Row_Key": r.Row_Key, "League_Folder": r.League_Folder,
                         "Date": dt.date.today().isoformat(), **row})
        else:
            skipped.append(r.Row_Key)
        if n % SAVE_EVERY == 0:
            if old is not None and rows:
                save(old, rows, args.out)
            print(f"{n}/{len(todo)}" + (" (kaydedildi)" if old is not None else ""), flush=True)
        try:
            time.sleep(args.pause)
        except KeyboardInterrupt:
            stopped = "elle durduruldu"
            break
    if stopped:
        if old is not None and rows:
            save(old, rows, args.out)
            print(f"DURDU: {stopped}. Okunan {len(rows)} oyuncu kaydedildi; ayni komut kaldigi yerden devam eder.",
                  file=sys.stderr)
        else:
            print(f"DURDU: {stopped}. Dosya degistirilmedi.", file=sys.stderr)
        return 1
    if old is not None and len(todo) == 0:
        print("Eksik oyuncu yok.")
        return 0
    if not rows or (old is None and len(rows) < 0.8 * len(todo)):
        print(f"Oyuncularin yalnizca {len(rows)}/{len(todo)}'i okundu; dosya degistirilmedi.", file=sys.stderr)
        return 1
    if old is None:
        old = pd.read_csv(args.out) if os.path.exists(args.out) else pd.DataFrame()
        old = old[~old["League_Folder"].isin(leagues)] if len(old) else old  # diger ligler korunur
    save(old, rows, args.out)
    print(f"Yazildi: {args.out} ({len(rows)} oyuncu); atlanan {len(skipped)}: {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
