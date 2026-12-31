"""
Form gecmisi: her veri guncellemesinden sonra oyuncu skorlarinin kucuk bir anlik goruntusunu
data/history/<tarih>.csv.gz olarak saklar. Zamanla "formu yukselen/dusen oyuncular" ve oyuncu
form grafikleri icin gecmis birikir (veri dosyalari her hafta ustune yazildigi icin bu bilgi
baska turlu kaybolur).

Anlik goruntu, uygulamadaki varsayilan ayarlarla degil SABIT ayarlarla alinir (min 90 dakika,
varsayilan lig katsayilari, yalnizca FBref metrikleri) ki farkli tarihlerdeki skorlar birbiriyle
kiyaslanabilsin. FotMob/Sofascore metrikleri eski tarihlerde olmadigindan kullanilmaz; bu yuzden
buradaki skor, uygulamadaki guncel OptiScout skorundan biraz farkli olabilir.

SKOR YONTEMI DEGISINCE (agirliklar, lig katsayilari, guven duzeltmesi...) gecmis yeniden
hesaplanmalidir; yoksa yontem farki "form degisimi" gibi gorunur:
    python scripts/snapshot.py --rebuild
Eski ham veriler git gecmisinden okunur (tam klon gerekir), skorlar bugunku kodla hesaplanir.

Dosya adi verinin tarihidir: data_versions.json'daki en yeni tarih (Big-5 ya da herhangi bir
ek lig). Ayni veri tarihi icin tekrar calisirsa (ör. yalnizca eslestirme iyilesti) dosya yenilenir.

Kullanim (repo kok dizininde; update_data.py ve update_leagues.py bunu kendisi cagirir):
    python scripts/snapshot.py
    python scripts/snapshot.py --date 2026-11-30
Veri bir onceki anlik goruntuden beri degismediyse yeni dosya yazilmaz.
"""

import argparse
import datetime as dt
import glob
import os
import subprocess
import sys
import tempfile

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
HISTORY_DIR = os.path.join(BASE_DIR, "data", "history")

SNAPSHOT_MIN_MINUTES = 90
LIGHT_NAME = "players_data_light-2026_2027.csv"
# Ham veri hangi commit'te? Yazilmayan tarihler icin: anlik goruntu dosyasini EKLEYEN commit.
REBUILD_COMMITS = {"2026-11-11": "98a35c8", "2026-11-17": "e96a4d7", "2026-12-01": "6d445e1",
                   "2026-12-07": "b77a465", "2026-12-11": "9a23916", "2026-12-14": "25c7a9d",
                   "2027-01-01": "c6869d2"}
SCORE_COLUMNS = ["OptiScout_Score", "Attacking_Score", "Creativity_Score", "Defensive_Score",
                 "Impact_Score", "Goalkeeping_Score"]
COLUMNS = ["Player_ID", "Player", "Squad", "League", "Score_Group", "Age", "MP", "Min", "Gls", "Ast"] + SCORE_COLUMNS


def data_date() -> str:
    """Verinin tarihi: Big-5 ve ek liglerin guncellenme tarihlerinin en yenisi (yoksa bugun)."""
    import json
    try:
        with open(os.path.join(BASE_DIR, "data", "data_versions.json"), encoding="utf-8") as fh:
            v = json.load(fh)
    except (OSError, ValueError):
        return dt.date.today().isoformat()
    dates = [v.get("big5_updated")] + list(v.get("leagues", {}).values())
    dates = [d for d in dates if d]
    return max(dates) if dates else dt.date.today().isoformat()


def build_snapshot(processor=None) -> pd.DataFrame:
    from data_processor import FootballDataProcessor

    proc = processor or FootballDataProcessor(external_metrics=False)
    df = proc.clean_and_engineer(min_minutes=SNAPSHOT_MIN_MINUTES)
    out = df[[c for c in COLUMNS if c in df.columns]].copy()
    for c in SCORE_COLUMNS:
        if c in out.columns:
            out[c] = out[c].round(1)
    return out.sort_values(["League", "Squad", "Player"]).reset_index(drop=True)


def latest_snapshot(history_dir: str = HISTORY_DIR):
    files = sorted(glob.glob(os.path.join(history_dir, "*.csv.gz")))
    return (files[-1], pd.read_csv(files[-1])) if files else (None, None)


def same_data(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Oynanan dakikalar ve skorlar ayniysa veri degismemistir."""
    if a is None or b is None or len(a) != len(b):
        return False
    key = ["Player_ID", "Squad"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    if len(m) != len(a):
        return False
    return bool((m["Min_a"] == m["Min_b"]).all() and
                (m["OptiScout_Score_a"].fillna(-1) == m["OptiScout_Score_b"].fillna(-1)).all())


def save_snapshot(snap: pd.DataFrame, date: str, history_dir: str = HISTORY_DIR, force: bool = False):
    """Anlik goruntuyu yazar; veri degismediyse (force yoksa) yazmaz. Yazilan yolu ya da None doner."""
    os.makedirs(history_dir, exist_ok=True)
    path = os.path.join(history_dir, f"{date}.csv.gz")
    _, prev = latest_snapshot(history_dir)
    if not force and same_data(prev, snap):
        return None
    # mtime=0: ayni icerik her zaman ayni dosyayi uretsin (git gereksiz fark gormesin)
    snap.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    return path


def _git(*args) -> bytes:
    return subprocess.run(["git", "-C", BASE_DIR, *args], check=True, capture_output=True).stdout


def rebuild(history_dir: str = HISTORY_DIR) -> list:
    """Butun anlik goruntuleri, o tarihin ham verisi ve BUGUNKU skor koduyla yeniden uretir."""
    from data_processor import FootballDataProcessor
    done = []
    for path in sorted(glob.glob(os.path.join(history_dir, "*.csv.gz"))):
        date = os.path.basename(path).split(".")[0]
        commit = REBUILD_COMMITS.get(date) or _git(
            "log", "--diff-filter=A", "--format=%h", "-1", "--", f"data/history/{date}.csv.gz").decode().strip()
        if not commit:
            print(f"UYARI: {date} icin commit bulunamadi, dosya oldugu gibi kaldi.")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            leagues = os.path.join(tmp, "leagues")
            os.makedirs(leagues)
            with open(os.path.join(tmp, LIGHT_NAME), "wb") as fh:
                fh.write(_git("show", f"{commit}:data/{LIGHT_NAME}"))
            for name in _git("ls-tree", "--name-only", commit, "data/leagues/").decode().split("\n"):
                if name.endswith(".csv"):
                    with open(os.path.join(leagues, os.path.basename(name)), "wb") as fh:
                        fh.write(_git("show", f"{commit}:{name}"))
            snap = build_snapshot(FootballDataProcessor(
                light_path=os.path.join(tmp, LIGHT_NAME), full_path=os.path.join(tmp, "yok.csv"),
                leagues_dir=leagues, external_metrics=False))
        snap.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        print(f"{date} ({commit}): {len(snap)} oyuncu")
        done.append(path)
    return done


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", default=None, help="Varsayilan: verinin tarihi (data_versions.json)")
    parser.add_argument("--force", action="store_true", help="Veri degismemis olsa da yaz")
    parser.add_argument("--rebuild", action="store_true", help="Butun gecmisi bugunku skor koduyla yeniden hesapla")
    args = parser.parse_args(argv)
    if args.rebuild:
        return 0 if rebuild() else 1
    snap = build_snapshot()
    path = save_snapshot(snap, args.date or data_date(), force=args.force)
    print(f"Form gecmisi: {os.path.relpath(path, BASE_DIR)} ({len(snap)} oyuncu)" if path
          else "Form gecmisi: veri bir onceki anlik goruntuyle ayni, yeni dosya yazilmadi.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
