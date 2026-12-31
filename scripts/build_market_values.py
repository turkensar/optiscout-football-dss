"""
FBref oyuncularini Transfermarkt piyasa degerleriyle eslestirir ve
`data/market_values.csv` dosyasini uretir.

Kaynak: transfermarkt-datasets (CC0) players tablosu
    https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/players.csv.gz

Kullanim (repo kok dizininde):
    python scripts/build_market_values.py
    python scripts/build_market_values.py --tm data/players.csv.gz --fbref data/players_data_light-2026_2027.csv data/leagues/super_lig-2026_2027.csv

Varsayilan olarak ana veri dosyasi + `data/leagues/` klasorundeki tum ek lig dosyalari eslestirilir.

Eslestirme adimlari (her FBref satiri icin, ayni dogum yilindaki adaylar arasinda):
    1. exact   : normalize edilmis tam isim ayni
    2. tokens  : bir ismin tum kelimeleri digerinin icinde (ör. "Vinicius Junior" <-> "Vinicius Jose Paixao de Oliveira Junior")
       Tek kelimelik isim uzun ismin icindeyse bu zayif bir ipucudur ve iki alt ture ayrilir:
       tokens_first: digerinin ILK kelimesi (ör. "Rayan" <-> "Rayan Kwedi Mandengue"). Ortak bir
         ilk isimdir; kulup tutmuyorsa uyruk tutmalidir (tek isimle anilan transferler: "Ederson").
       tokens_inner: digerinin soyadi ya da orta ismi (ör. "Santos" <-> "Ayoni Santos",
         "Arthur" <-> "Benjamin Arthur"). Kulup tutmuyorsa kabul edilmez.
       Ikisi de cok kelimeli "tokens" eslesmesinden zayif sayilir; esit adaylar arasinda kulup secer.
    3. surname : soyad ayni, ilk ismin ilk 3 harfi ayni (ör. "Alex Grimaldo" <-> "Alejandro Grimaldo")
    4. fuzzy   : difflib benzerligi >= 0.85
Birden fazla aday kalirsa kulup adi benzerligi ile secilir; yine belirsizse eslestirilmez.
Ayni Transfermarkt kaydini birden fazla FBref oyuncusu sahiplenirse yalnizca isim eslesmesi en
guclu olan(lar) tutulur (ör. "Pedro" kaydi Flamengo'daki "Pedro"ya aittir, "Pedro Perotti"ye degil).
"""

import argparse
import difflib
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

try:  # isteğe bağlı hızlandırma (bkz. _YearIndex); yoksa eski tam tarama kullanılır
    from rapidfuzz import fuzz as _rf_fuzz, process as _rf_process
except ImportError:  # pragma: no cover
    _rf_fuzz = _rf_process = None

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# NFKD'nin ayristirmadigi harfler
SPECIAL_CHARS = str.maketrans({
    "ø": "o", "Ø": "o", "ß": "ss", "æ": "ae", "Æ": "ae", "ł": "l", "Ł": "l",
    "đ": "d", "Đ": "d", "ı": "i", "œ": "oe", "Œ": "oe", "þ": "th", "ð": "d",
})

CLUB_NOISE = {"fc", "cf", "ac", "as", "sc", "ss", "ssc", "afc", "rc", "ud", "cd", "sv", "vfb",
              "vfl", "tsg", "fk", "1", "de", "club", "calcio", "football", "futbol", "hotspur",
              "united", "city", "the", "and", "1899", "1846", "1904", "05", "04", "09", "olympique"}


def normalize(text: str) -> str:
    text = str(text).translate(SPECIAL_CHARS)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def club_tokens(name: str) -> set:
    return {t for t in normalize(name).split() if t not in CLUB_NOISE and len(t) > 1}


def club_similarity(a: str, b: str) -> float:
    ta, tb = club_tokens(a), club_tokens(b)
    if ta and tb and (ta & tb):
        return 1.0
    return difflib.SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def name_score(fb: str, tm: str) -> tuple:
    """(yontem, skor) dondurur; eslesme yoksa (None, 0)."""
    if fb == tm:
        return "exact", 1.0
    fb_t, tm_t = set(fb.split()), set(tm.split())
    if fb_t and tm_t and (fb_t <= tm_t or tm_t <= fb_t):
        short, long_ = (fb.split(), tm.split()) if len(fb_t) <= len(tm_t) else (tm.split(), fb.split())
        if len(short) == 1 and len(long_) > 1:
            # Yalnizca tek bir kelime ortak: kulup (ya da ilk isimde uyruk) teyidi gerekir
            return ("tokens_first" if short[0] == long_[0] else "tokens_inner"), 0.94
        return "tokens", 0.95
    fb_l, tm_l = fb.split(), tm.split()
    if (len(fb_l) > 1 and len(tm_l) > 1 and fb_l[-1] == tm_l[-1]
            and fb_l[0][:3] == tm_l[0][:3]):
        return "surname", 0.9  # "alex grimaldo" <-> "alejandro grimaldo"
    sm = difflib.SequenceMatcher(None, fb, tm)
    if sm.real_quick_ratio() >= 0.85 and sm.quick_ratio() >= 0.85:
        ratio = sm.ratio()
        if ratio >= 0.85:
            return "fuzzy", ratio
    if len(fb_l) > 1 and len(tm_l) > 1 and fb_l[-1] == tm_l[-1] and len(fb_l[-1]) >= 4:
        # Ilk isim kisaltma/lakap ("kostas" <-> "konstantinos"): ancak ayni kulup + ayni dogum yili
        # + uyumlu mevkiyle kabul edilir (bkz. _match_row)
        return "surname_club", 0.85
    return None, 0.0


# Piyasa degeri ve sozlesmesi guncel sayilan kayitlar (bu sezondan eski kayitlarin
# degeri yaniltici olur). Daha eski / degersiz kayitlar yalnizca MEVKI icin kullanilir.
VALUE_MIN_SEASON = 2022

# Transfermarkt alt mevkisi -> ana mevki grubu (FBref ile tutarlilik kontrolu icin)
SUB_POSITION_GROUP = {
    "Goalkeeper": "GK",
    "Centre-Back": "DF", "Left-Back": "DF", "Right-Back": "DF",
    "Defensive Midfield": "MF", "Central Midfield": "MF", "Attacking Midfield": "MF",
    "Left Midfield": "MF", "Right Midfield": "MF",
    "Left Winger": "FW", "Right Winger": "FW", "Centre-Forward": "FW", "Second Striker": "FW",
}


def positions_compatible(fbref_pos: str, sub_position) -> bool:
    """FBref ana mevkisi ile Transfermarkt alt mevkisi ayni kisiye ait olabilir mi?

    Yalnizca acik celiskiler reddedilir (yanlis kisiyle eslesmenin isareti):
    kaleci <-> saha oyuncusu, savunmaci <-> santrfor/kanat. Orta saha her iki yone de
    kayabilir (ör. FBref'te MF gorunen santrforlar), bu yuzden ona dokunulmaz.
    """
    if not isinstance(sub_position, str) or not isinstance(fbref_pos, str) or not fbref_pos:
        return True
    pos = set(fbref_pos.replace(" ", "").split(","))
    group = SUB_POSITION_GROUP.get(sub_position)
    if group is None:
        return True
    if (group == "GK") != ("GK" in pos):
        return False
    if group == "DF" and pos <= {"FW"}:
        return False
    if group == "FW" and pos <= {"DF"} and sub_position not in ("Left Winger", "Right Winger"):
        return False
    return True


LIVE_PATH = os.path.join(BASE_DIR, "data", "tm_live_values.csv")
# Elle bulunan yanlis eslesmeler: Row_Key + TM oyuncu numarasi (ör. "Pedro Castro" <-> Zenit'teki "Pedro")
EXCLUSIONS_PATH = os.path.join(BASE_DIR, "data", "match_exclusions.csv")


def load_exclusions(path: str = EXCLUSIONS_PATH) -> set:
    if not path or not os.path.exists(path):
        return set()
    ex = pd.read_csv(path, comment="#")
    return {(str(k), int(t)) for k, t in zip(ex["Row_Key"], ex["TM_Player_ID"])}


def apply_live_values(tm: pd.DataFrame, live_path: str = LIVE_PATH) -> pd.DataFrame:
    """Transfermarkt'tan elle cekilen guncel kadro verisini (scripts/import_tm_live.py) Kaggle
    kopyasinin ustune yazar: ayni oyuncuda kulup, deger, sozlesme, mevki ve ayak guncellenir;
    Kaggle'da olmayan oyuncular (yaz transferiyle gelen yeni kayitlar) eklenir."""
    if not live_path or not os.path.exists(live_path):
        return tm
    live = pd.read_csv(live_path, dtype={"player_id": "Int64"})
    live = live[live["player_id"].notna()].drop_duplicates("player_id", keep="last")
    if live.empty:
        return tm
    tm = tm.copy()
    tm["player_id"] = pd.to_numeric(tm["player_id"], errors="coerce").astype("Int64")
    cols = ["current_club_name", "market_value_in_eur", "contract_expiration_date", "sub_position", "foot"]
    upd = live.set_index("player_id")
    hit = tm["player_id"].isin(upd.index)
    # Kulubu degismis oyuncunun eski sozlesmesi eski kulubune aittir; canlida yazmiyorsa bos kalir
    live_club = tm.loc[hit, "player_id"].map(upd["current_club_name"])
    old_club = tm.loc[hit, "current_club_name"] if "current_club_name" in tm.columns else live_club
    changed = pd.Series([isinstance(o, str) and isinstance(n, str) and club_similarity(n, o) < 0.8
                         for o, n in zip(old_club, live_club)], index=live_club.index, dtype=bool)
    for col in cols:
        if col not in tm.columns:
            tm[col] = pd.NA
        new_vals = tm.loc[hit, "player_id"].map(upd[col])
        if col != "market_value_in_eur":
            # Bos sutun sayisal okunur, hepsi bos map() de Int64 dondurur; metinle birlesmez (pandas 3.1 hata verir)
            tm[col] = tm[col].astype(object)
            new_vals = new_vals.astype(object).where(new_vals.notna(), None)
        # Bos gelen alan (ör. sozlesmesi yazmayan oyuncu) eski degeri silmez; deger ise her zaman yenilenir
        keep_old = new_vals.isna() & (col != "market_value_in_eur")
        if col == "contract_expiration_date":
            keep_old &= ~changed
        tm.loc[hit, col] = new_vals.where(~keep_old, tm.loc[hit, col]).to_numpy()
    if "last_season" in tm.columns:
        tm.loc[hit, "last_season"] = tm["last_season"].max()
    extra = live[~live["player_id"].isin(tm["player_id"])]
    if not extra.empty:
        add = extra[["player_id", "name", "date_of_birth"] + cols].copy()
        if "last_season" in tm.columns:
            add["last_season"] = tm["last_season"].max()
        tm = pd.concat([tm, add], ignore_index=True)
    return tm


def load_transfermarkt(path: str, live_path: str = LIVE_PATH) -> pd.DataFrame:
    tm = apply_live_values(pd.read_csv(path), live_path)
    season_ok = tm["last_season"] >= VALUE_MIN_SEASON if "last_season" in tm.columns else True
    tm["value_ok"] = tm["market_value_in_eur"].notna() & season_ok
    # Kaggle "1978-06-09 00:00:00", canlı liste "2005-05-15" yazar. pandas biçimi ilk satırdan
    # çıkarıp diğerlerini boş saydığından yalnızca gün kısmı okunur.
    tm["birth_year"] = pd.to_datetime(tm["date_of_birth"].astype("string").str[:10], errors="coerce").dt.year
    tm = tm[tm["birth_year"].notna()].copy()
    tm["birth_year"] = tm["birth_year"].astype(int)
    tm["norm_name"] = tm["name"].map(normalize)
    return tm


def load_fbref(paths) -> pd.DataFrame:
    if isinstance(paths, str):
        paths = [paths]
    cols = ["Player", "Squad", "Born", "Age", "Pos", "Nation"]
    fb = pd.concat([pd.read_csv(p, usecols=lambda c: c in cols) for p in paths], ignore_index=True)
    fb["Player"] = fb["Player"].fillna("").astype(str).str.strip()
    fb["Squad"] = fb["Squad"].fillna("").astype(str).str.strip()
    fb["Born"] = pd.to_numeric(fb["Born"], errors="coerce")
    fb = fb[fb["Born"].notna()].copy()
    fb["Born"] = fb["Born"].astype(int)
    fb["Pos"] = fb["Pos"].fillna("").astype(str)
    # "br BRA" -> "BRA"
    fb["Nation"] = fb["Nation"].fillna("").astype(str).str.split().str[-1].fillna("") if "Nation" in fb else ""
    fb["norm_name"] = fb["Player"].map(normalize)
    # data_processor.py ile ayni anahtar
    fb["Row_Key"] = fb["Player"] + "|" + fb["Born"].astype(str) + "|" + fb["Squad"]
    return fb.drop_duplicates("Row_Key")


class _YearIndex:
    """Ayni dogum yilindaki Transfermarkt kayitlari ve hizli aday arama.

    name_score yalnizca su durumlarda eslesme dondurur: isimler ayni, bir kelime ortak
    (tokens), soyad ayni (surname) ya da difflib benzerligi >= 0.85 (fuzzy). difflib orani,
    rapidfuzz'un Indel oranindan hicbir zaman buyuk olamaz; bu yuzden rapidfuzz ile >= 0.85
    olmayan, ortak kelimesi ve ortak soyadi olmayan kayitlar hic denenmeden elenir. Sonuc eski
    tam taramayla birebir aynidir, yalnizca cok daha hizlidir. rapidfuzz kurulu degilse bu
    yilin butun kayitlari aday sayilir (eski davranis).
    """

    def __init__(self, grp: pd.DataFrame):
        self.rows = list(grp.itertuples(index=False))
        self.names = [r.norm_name for r in self.rows]
        self.by_token = {}
        for i, name in enumerate(self.names):
            for tok in set(name.split()):
                self.by_token.setdefault(tok, []).append(i)

    def candidates(self, fb_names: list) -> list:
        if _rf_process is None:
            all_ids = list(range(len(self.rows)))
            return [all_ids for _ in fb_names]
        # Yuvarlama payi icin esik 84: kesin eleme yine name_score'da (difflib) yapilir
        sim = _rf_process.cdist(fb_names, self.names, scorer=_rf_fuzz.ratio, score_cutoff=84,
                                dtype=np.uint8, workers=-1)
        out = []
        for k, name in enumerate(fb_names):
            ids = set(np.flatnonzero(sim[k]).tolist())
            for tok in set(name.split()):
                ids.update(self.by_token.get(tok, ()))
            out.append(sorted(ids))
        return out


def _match_row(row, cands, exclusions) -> list:
    """Tek bir FBref satiri icin aday Transfermarkt kayitlari arasindan en iyi eslesmeyi secer."""
    scored = []
    for c in cands:
        if exclusions and (row.Row_Key, int(c.player_id)) in exclusions:
            continue
        method, score = name_score(row.norm_name, c.norm_name)
        if not method:
            continue
        if method == "surname_club" and club_similarity(row.Squad, c.current_club_name) < 0.8:
            continue  # yalnizca soyad ortak: ancak ayni kulupteyse ayni kisi sayilir
        # Degeri olmayan / eski kayit: yalnizca birebir isim eslesmesinde (mevki icin) kabul
        if not c.value_ok and method != "exact":
            continue
        # Mevki acikca celisiyorsa bu baska bir kisidir
        if not positions_compatible(row.Pos, getattr(c, "sub_position", None)):
            continue
        # Guncel degeri olan kayit, ayni isimli eski kayda tercih edilir
        score = score + (0.001 if c.value_ok else 0.0)
        scored.append((score, club_similarity(row.Squad, c.current_club_name), method, c))
    if not scored:
        return []
    best_name = max(s[0] for s in scored)
    top = [s for s in scored if s[0] == best_name]
    if len(top) > 1:
        top.sort(key=lambda s: s[1], reverse=True)
        # Kulup de ayirt etmiyorsa belirsiz -> eslestirme
        if top[0][1] - top[1][1] < 0.2:
            return []
    score, club_sim, method, c = top[0]
    if method in ("fuzzy", "surname", "tokens_inner") and club_sim < 0.5:
        return []  # zayif isim benzerligi + farkli kulup: guvenilmez
    return [{
        "Row_Key": row.Row_Key,
        "Player": row.Player,
        "Squad": row.Squad,
        "TM_Player_ID": c.player_id,
        "TM_Name": c.name,
        "TM_Club": c.current_club_name,
        "TM_Sub_Position": getattr(c, "sub_position", None),
        # Eski kayitta sozlesme ve deger guncel degildir -> bos birakilir
        "TM_Contract_Expiry": getattr(c, "contract_expiration_date", None) if c.value_ok else None,
        "TM_Foot": getattr(c, "foot", None),
        "TM_Height_cm": getattr(c, "height_in_cm", None),
        "Market_Value_EUR": int(c.market_value_in_eur) if c.value_ok else None,
        "Match_Method": method if c.value_ok else f"{method}_position_only",
        "_score": score,
        "_needs_nation": method == "tokens_first" and club_sim < 0.5,
        "_nation": row.Nation,
        "_tm_country": getattr(c, "country_of_citizenship", None),
        "_ord": row.fb_order,
    }]


def match(fb: pd.DataFrame, tm: pd.DataFrame, exclusions: set = None) -> pd.DataFrame:
    if "value_ok" not in tm.columns:
        tm = tm.assign(value_ok=tm["market_value_in_eur"].notna())
    if "Pos" not in fb.columns:
        fb = fb.assign(Pos="")
    if "Nation" not in fb.columns:
        fb = fb.assign(Nation="")
    exclusions = load_exclusions() if exclusions is None else exclusions
    by_year = {year: _YearIndex(grp) for year, grp in tm.groupby("birth_year")}
    fb = fb.assign(fb_order=np.arange(len(fb)))
    fb_by_year = {year: grp for year, grp in fb.groupby("Born")}
    out = []
    for year, fb_year in fb_by_year.items():
        idx = by_year.get(year)
        if idx is None:
            continue
        cand_lists = idx.candidates(fb_year["norm_name"].tolist())
        for row, cand_ids in zip(fb_year.itertuples(index=False), cand_lists):
            out.extend(_match_row(row, [idx.rows[i] for i in cand_ids], exclusions))
    res = pd.DataFrame(out)
    if res.empty:
        return res
    res = res.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)  # FBref sirasi korunur
    # 1) Yalnizca ilk isim ortak ve kulup farkli: uyruk da tutmali. FBref uyruk kodu (BRA) ile
    #    Transfermarkt ulke adi (Brazil) eslemesi, birebir isim eslesmelerinden ogrenilir.
    exact = res[res["Match_Method"].str.startswith("exact") & res["_tm_country"].notna() & (res["_nation"] != "")]
    nation_map = exact.groupby("_nation")["_tm_country"].agg(lambda s: s.mode().iloc[0]).to_dict()
    nat_ok = [nation_map.get(n) is not None and nation_map.get(n) == t
              for n, t in zip(res["_nation"], res["_tm_country"])]
    res = res[~res["_needs_nation"] | pd.Series(nat_ok, index=res.index)]
    # 2) Ayni Transfermarkt kaydi birden fazla FBref oyuncusunda: en guclu isim eslesmesi kalir
    #    (ayni oyuncunun iki kulup satiri esit skorlu oldugu icin ikisi de kalir)
    best = res.groupby("TM_Player_ID")["_score"].transform("max")
    res = res[res["_score"] >= best - 1e-9]
    return res.drop(columns=["_score", "_needs_nation", "_nation", "_tm_country"]).reset_index(drop=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tm", default=os.path.join(BASE_DIR, "data", "players.csv.gz"))
    leagues_dir = os.path.join(BASE_DIR, "data", "leagues")
    default_fbref = [os.path.join(BASE_DIR, "data", "players_data_light-2026_2027.csv")]
    if os.path.isdir(leagues_dir):
        default_fbref += sorted(os.path.join(leagues_dir, f) for f in os.listdir(leagues_dir) if f.endswith(".csv"))
    parser.add_argument("--fbref", nargs="+", default=default_fbref)
    parser.add_argument("--out", default=os.path.join(BASE_DIR, "data", "market_values.csv"))
    args = parser.parse_args(argv)

    if not os.path.exists(args.tm):
        print(f"Transfermarkt dosyasi bulunamadi: {args.tm}", file=sys.stderr)
        return 1

    fb = load_fbref(args.fbref)
    tm = load_transfermarkt(args.tm)
    matched = match(fb, tm)
    matched.to_csv(args.out, index=False)

    rate = 100.0 * len(matched) / max(len(fb), 1)
    print(f"FBref satiri: {len(fb)} | eslesen: {len(matched)} ({rate:.1f}%)")
    print(matched["Match_Method"].value_counts().to_string())
    print(f"Yazildi: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
