"""
Ek liglerin (Süper Lig, Primeira Liga, Eredivisie, Belçika) FBref tablolarini kendi
bilgisayarinda acilan bir tarayici penceresiyle ceker ve data/leagues/ dosyalarini yeniler.

FBref otomatik istekleri Cloudflare ile engelledigi icin bu betik GitHub'da degil,
SENIN bilgisayarinda calisir. Gercek bir Chrome penceresi acilir; Cloudflare dogrulamasi
cikarsa onu sen tamamlarsin, betik tabloyu bekleyip devam eder. Sayfalar arasinda
FBref'in hiz sinirina uymak icin birkac saniye beklenir (20 sayfa ~ 2-3 dakika).

Ilk kurulum (bir kez):
    pip install -r requirements-update.txt
    python -m playwright install chromium

Kullanim (repo kok dizininde):
    python scripts/update_leagues.py                     # 4 lig
    python scripts/update_leagues.py --league super_lig  # tek lig
    python scripts/update_leagues.py --skip-market-values  # piyasa degeri eslestirmesini atla
    python scripts/update_leagues.py --html-dir C:\\Users\\ben\\Downloads\\fbref
        # Otomatik pencere dogrulamada takilirsa: 20 sayfayi kendi tarayicinda acip Ctrl+S ile
        # (Web sayfasi, tamami) bir klasore kaydet; betik hangi lig/tablo oldugunu kendisi tanir.

Calisma sirasi: tablolari cek -> data/<lig>/*.csv -> add_league.py -> build_market_values.py.
Bir tablo bariz bicimde eksikse (oyuncu sayisi oncekinin %80'inin altinda) o lig guncellenmez.
"""

import argparse
import csv
import datetime as dt
import io
import json
import os
import random
import re
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
sys.path.insert(0, BASE_DIR)

SEASON = "2026_2027"
PROFILE_DIR = os.path.join(os.path.expanduser("~"), ".optiscout-browser")
MIN_ROW_RATIO = 0.8
DELAY_RANGE = (4.0, 6.5)        # FBref: dakikada en fazla ~10 istek
CHALLENGE_TIMEOUT_S = 180       # Cloudflare dogrulamasi icin beklenecek sure

# klasor adi -> (FBref lig no, URL adi, Comp degeri)
BUILTIN_LEAGUES = {
    "super_lig": (26, "Super-Lig", "tr Süper Lig"),
    "primeira_liga": (32, "Primeira-Liga", "pt Primeira Liga"),
    "eredivisie": (23, "Eredivisie", "nl Eredivisie"),
    "belgian_pro_league": (37, "Belgian-Pro-League", "be Belgian Pro League"),
}
# --html-dir ile kaydedilen sayfalardan tanınan YENİ ligler buraya yazılır; sonraki
# çalıştırmalarda (tarayıcı modu, --league) da bilinirler.
REGISTRY_PATH = os.path.join(DATA_DIR, "extra_leagues.json")
# Big-5 lig adları: yeni bir lig bu adlardan biriyle çakışırsa (Brezilya "Serie A") ayrıştırılır
BIG5_NAMES = {"Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"}
# URL adından okunur lig adı üretilemeyen ya da çakışan ligler için güzel adlar (ülke kodu, URL adı)
NICE_NAMES = {("BRA", "Serie-A"): "Brasileirão", (24, "Serie-A"): "Brasileirão",
              ("USA", "Major-League-Soccer"): "MLS", (22, "Major-League-Soccer"): "MLS"}


def load_registry() -> dict:
    if not os.path.exists(REGISTRY_PATH):
        return {}
    with open(REGISTRY_PATH, encoding="utf-8") as fh:
        return {k: tuple(v) for k, v in json.load(fh).items()}


def save_registry(registry: dict) -> None:
    with open(REGISTRY_PATH, "w", encoding="utf-8") as fh:
        json.dump({k: list(v) for k, v in sorted(registry.items())}, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


LEAGUES = {**BUILTIN_LEAGUES, **load_registry()}


def new_league_entry(comp_id: int, slug: str, country: str = None, flag: str = None):
    """Bilinmeyen bir FBref ligi için (klasör, (lig no, URL adı, Comp)) üretir."""
    name = NICE_NAMES.get((country, slug)) or NICE_NAMES.get((comp_id, slug)) or slug.replace("-", " ")
    folder = re.sub(r"[^a-z0-9]+", "_", name.lower().replace("ã", "a")).strip("_")
    if name in BIG5_NAMES:
        tag = country or str(comp_id)
        name, folder = f"{name} ({tag})", f"{folder}_{tag.lower()}"
    code = flag or (country or "xx").lower()
    return folder, (comp_id, slug, f"{code} {name}")

# dosya adi -> (FBref sayfa adi, oyuncu tablosunun id'si)
PAGES = {
    "stats": ("stats", "stats_standard"),
    "keepers": ("keepers", "stats_keeper"),
    "shooting": ("shooting", "stats_shooting"),
    "playingtime": ("playingtime", "stats_playing_time"),
    "misc": ("misc", "stats_misc"),
}


class UpdateError(RuntimeError):
    pass


def page_url(comp_id: int, slug: str, page: str) -> str:
    return f"https://fbref.com/en/comps/{comp_id}/{page}/{slug}-Stats"


def _cell_text(cell) -> str:
    text = cell.get_text(" ", strip=True)
    # Sayilardaki binlik ayiricilari kaldir ("1,234" -> "1234"); FBref'in CSV ciktisi da boyledir
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", text):
        text = text.replace(",", "")
    return text


def find_table(html: str, table_id: str):
    """Tabloyu bulur; FBref bazi tablolari HTML yorumu icinde gonderir, onlara da bakar."""
    from bs4 import BeautifulSoup, Comment

    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id=table_id)
    if table is not None:
        return table
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        if f'id="{table_id}"' in comment:
            table = BeautifulSoup(str(comment), "html.parser").find("table", id=table_id)
            if table is not None:
                return table
    return None


def table_html_to_csv(html: str, table_id: str) -> str:
    """FBref oyuncu tablosunu, sitenin 'Get table as CSV' ciktisiyla ayni bicimde metne cevirir.

    Cikti: grup basligi satiri, sutun basligi satiri (son sutun '-9999'), oyuncu satirlari
    (son hucre FBref oyuncu kimligi). add_league.read_fbref_table bu bicimi okur.
    """
    table = find_table(html, table_id)
    if table is None:
        raise UpdateError(f"Sayfada '{table_id}' tablosu yok")
    head_rows = table.find("thead").find_all("tr")
    header = [_cell_text(c) for c in head_rows[-1].find_all(["th", "td"])]
    group = []
    if len(head_rows) > 1:
        for c in head_rows[0].find_all(["th", "td"]):
            span = int(c.get("colspan", 1))
            label = c.get_text(" ", strip=True)
            group.extend([label] * span)
    group = (group + [""] * len(header))[:len(header)]

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(group + ["-additional"])
    writer.writerow(header + ["-9999"])
    n = 0
    for tr in table.find("tbody").find_all("tr"):
        classes = " ".join(tr.get("class", []))
        if "thead" in classes or "spacer" in classes or "partial_table" in classes:
            continue
        cells = tr.find_all(["th", "td"])
        if not cells or cells[0].get_text(strip=True) == "Rk":
            continue
        player_cell = tr.find(attrs={"data-stat": "player"})
        player_id = player_cell.get("data-append-csv", "") if player_cell is not None else ""
        if not player_id:
            continue
        writer.writerow([_cell_text(c) for c in cells] + [player_id])
        n += 1
    if n == 0:
        raise UpdateError(f"'{table_id}' tablosunda oyuncu satiri yok")
    return out.getvalue()


def count_rows(csv_text_or_path: str, is_path: bool = False) -> int:
    if is_path:
        if not os.path.exists(csv_text_or_path):
            return 0
        with open(csv_text_or_path, encoding="utf-8-sig") as fh:
            csv_text_or_path = fh.read()
    rows = list(csv.reader(io.StringIO(csv_text_or_path)))
    return sum(1 for r in rows if r and r[0] not in ("Rk", "") and not r[0].startswith("--")
               and r[-1] not in ("-9999", "-additional"))


class FBrefBrowser:
    """Kalici profille gercek bir tarayici penceresi. Cloudflare cerezleri profilde kalir,
    bu yuzden dogrulama genelde yalnizca ilk calistirmada istenir."""

    def __init__(self, headless: bool = False):
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        kwargs = dict(user_data_dir=PROFILE_DIR, headless=headless, viewport={"width": 1280, "height": 900})
        try:
            self.ctx = self._pw.chromium.launch_persistent_context(channel="chrome", **kwargs)
        except Exception:
            # Chrome kurulu degilse Playwright'in kendi Chromium'u
            self.ctx = self._pw.chromium.launch_persistent_context(**kwargs)
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()

    def _live_page(self):
        """Dogrulama sirasinda sekme yenilenebilir/degisebilir; acik bir sekme bul."""
        if not self.page.is_closed():
            return self.page
        open_pages = [p for p in self.ctx.pages if not p.is_closed()]
        if not open_pages:
            raise UpdateError("Tarayici penceresi kapandi. Pencereyi kapatmadan tekrar calistir "
                              "ya da --html-dir yontemini kullan (README).")
        self.page = open_pages[-1]
        return self.page

    def fetch(self, url: str, table_id: str) -> str:
        from playwright.sync_api import Error as PlaywrightError

        try:
            self._live_page().goto(url, wait_until="domcontentloaded", timeout=60_000)
        except PlaywrightError as exc:
            if "closed" in str(exc).lower():
                raise UpdateError("Tarayici penceresi kapandi.") from exc
            # Dogrulama sayfasi yonlendirme yaparken goto hata verebilir; asagida beklenir
        deadline = time.time() + CHALLENGE_TIMEOUT_S
        warned = False
        while time.time() < deadline:
            try:
                page = self._live_page()
                html = page.content()
                title = (page.title() or "").lower()
            except PlaywrightError as exc:
                # Sayfa o anda yonleniyor (dogrulama tamamlaninca olur): biraz bekle, tekrar dene
                if "closed" in str(exc).lower() and not any(not p.is_closed() for p in self.ctx.pages):
                    raise UpdateError("Tarayici penceresi kapandi. Pencereyi kapatmadan tekrar calistir "
                                      "ya da --html-dir yontemini kullan (README).") from exc
                time.sleep(2)
                continue
            if f'id="{table_id}"' in html:
                return html
            if not warned and ("just a moment" in title or "bir dakika" in title or "challenge" in html[:5000].lower()):
                print("   Tarayicida dogrulama cikti; lutfen pencerede tamamla. Bekliyorum...")
                warned = True
            if "429" in title or "too many requests" in html[:3000].lower():
                raise UpdateError("FBref hiz sinirina takildi (429). Bir saat sonra tekrar dene.")
            time.sleep(2)
        raise UpdateError(f"Tablo yuklenmedi: {url}")

    def close(self):
        try:
            self.ctx.close()
        finally:
            self._pw.stop()


COMP_URL = r'/en/comps/(\d+)/(?:[a-z]+/)?(?:\d{4}(?:-\d{4})?/)?(?:[a-z]+/)?([A-Za-z0-9-]+?)-Stats'


def detect_saved_page(html: str, register: bool = False):
    """Kaydedilmis bir FBref sayfasinin (lig klasoru, tablo adi) ikilisini bulur; taninmazsa None.
    register=True ise listede olmayan bir lig de taninir ve LEAGUES'e eklenir."""
    m = re.search(r'<link[^>]+rel="canonical"[^>]+href="[^"]*/en/comps/(\d+)/', html) or \
        re.search(r'<meta[^>]+property="og:url"[^>]+content="[^"]*/en/comps/(\d+)/', html)
    if not m:
        return None
    comp_id = int(m.group(1))
    name = next((n for n, (_, tid) in PAGES.items() if f'id="{tid}"' in html), None)
    folder = next((f for f, (cid, _, _) in LEAGUES.items() if cid == comp_id), None)
    if folder is None and register and name:
        full = re.search(r'(?:rel="canonical"|property="og:url")[^>]+"[^"]*' + COMP_URL, html) or \
            re.search(r'"[^"]*' + COMP_URL, html)
        slug = full.group(2) if full and int(full.group(1)) == comp_id else None
        if slug:
            # Sayfanin ust menusu tum ulkeleri listeler; ligin ulkesi "Governing Country" satirindadir
            c = re.search(r'Governing Country</strong>:\s*<a[^>]+/en/country/([A-Z]{3})/[^>]*>[^<]*</a>'
                          r'\s*(?:<span[^>]*>([a-z-]+)</span>)?', html)
            folder, entry = new_league_entry(comp_id, slug, c.group(1) if c else None,
                                             c.group(2) if c else None)
            LEAGUES[folder] = entry
    return (folder, name) if folder and name else None


def read_saved_page(path: str) -> str:
    """Kaydedilmis sayfanin HTML'i. .html/.htm dogrudan okunur; .mhtml/.mht (Chrome'un
    "Web sayfasi, tek dosya" secenegi) icindeki ana HTML belgesi cikarilir."""
    if path.lower().endswith((".mhtml", ".mht")):
        import email
        from email import policy
        with open(path, "rb") as fh:
            msg = email.message_from_bytes(fh.read(), policy=policy.default)
        for part in msg.walk():
            if part.get_content_type() == "text/html":  # ilk HTML parcasi ana sayfadir
                raw = part.get_payload(decode=True) or b""
                # Chrome karakter kumesini her zaman yazmiyor; FBref UTF-8'dir
                charset = part.get_content_charset() or "utf-8"
                try:
                    return raw.decode(charset)
                except (LookupError, UnicodeDecodeError):
                    return raw.decode("utf-8", errors="replace")
        return ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


SAVED_EXTENSIONS = (".html", ".htm", ".mhtml", ".mht")
# Bir ligin 5 sayfasi en fazla bu kadar farkli zamanlarda kaydedilmis olabilir; daha fazlasi
# farkli haftalarin tablolarini karistirir (ör. yeni istatistik + eski oynama suresi)
MAX_SAVE_SPREAD_H = 12
SAVED_MTIMES = {}


def index_saved_pages(html_dir: str) -> dict:
    """Klasordeki kayitli sayfalari {(lig, tablo): html} olarak dondurur.
    Ayni lig ve tablo icin birden fazla dosya varsa EN YENI kaydedilen kullanilir."""
    found, found_mtime = {}, {}
    for fname in sorted(os.listdir(html_dir)):
        if not fname.lower().endswith(SAVED_EXTENSIONS):
            continue
        path = os.path.join(html_dir, fname)
        key = detect_saved_page(read_saved_page(path), register=True)
        if not key:
            print(f"   (tanınmadı, atlandı: {fname})")
            continue
        mtime = os.path.getmtime(path)
        if key not in found or mtime > found_mtime[key]:
            found[key], found_mtime[key] = path, mtime
    for (folder, name), path in sorted(found.items()):
        when = dt.datetime.fromtimestamp(found_mtime[(folder, name)]).strftime("%Y-%m-%d %H:%M")
        print(f"   {folder}/{name}: {os.path.basename(path)} ({when})")
    SAVED_MTIMES.clear()
    SAVED_MTIMES.update(found_mtime)
    return {k: read_saved_page(p) for k, p in found.items()}


def stale_pages(folder: str) -> list:
    """Ligin en yeni kaydindan MAX_SAVE_SPREAD_H saatten eski kaydedilmis sayfalari."""
    times = {n: SAVED_MTIMES[(folder, n)] for n in PAGES if (folder, n) in SAVED_MTIMES}
    if not times:
        return []
    newest = max(times.values())
    return [n for n, t in times.items() if newest - t > MAX_SAVE_SPREAD_H * 3600]


def update_league(get_html, folder: str, first: bool) -> str:
    """get_html(url, table_id, name) -> sayfa HTML'i (tarayicidan ya da kaydedilmis dosyadan)."""
    comp_id, slug, comp = LEAGUES[folder]
    src_dir = os.path.join(DATA_DIR, folder)
    os.makedirs(src_dir, exist_ok=True)
    fetched = {}
    for name, (page, table_id) in PAGES.items():
        url = page_url(comp_id, slug, page)
        print(f"   {name:<12} {url}")
        text = table_html_to_csv(get_html(url, table_id, name, first), table_id)
        first = False
        old_n = count_rows(os.path.join(src_dir, f"{name}.csv"), is_path=True)
        new_n = count_rows(text)
        if old_n and new_n < MIN_ROW_RATIO * old_n:
            raise UpdateError(f"{folder}/{name}: {new_n} oyuncu (onceki {old_n}); guncellenmedi")
        fetched[name] = text
    # Bes tablo da saglamsa yaz (yarim guncelleme olmasin)
    for name, text in fetched.items():
        with open(os.path.join(src_dir, f"{name}.csv"), "w", encoding="utf-8", newline="") as fh:
            fh.write(text)

    from scripts.add_league import main as add_league
    out = os.path.join(DATA_DIR, "leagues", f"{folder}-{SEASON}.csv")
    if add_league(["--src", src_dir, "--comp", comp, "--out", out]) != 0:
        raise UpdateError(f"{folder}: add_league basarisiz")
    return out


def mark_updated(folders):
    """Yalnizca gercekten guncellenen liglerin tarihini yazar (data_versions.json > leagues)."""
    path = os.path.join(DATA_DIR, "data_versions.json")
    versions = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            versions = json.load(fh)
    today = dt.date.today().isoformat()
    leagues = versions.get("leagues", {})
    for folder in folders:
        leagues[folder] = today
    versions["leagues"] = leagues
    versions.pop("leagues_updated", None)  # eski tek tarihli alan
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(versions, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--league", choices=sorted(LEAGUES), action="append",
                        help="Yalnizca bu lig(ler). Birden fazla kez verilebilir.")
    parser.add_argument("--skip-market-values", action="store_true")
    parser.add_argument("--html-dir", help="Tarayici yerine, elle kaydedilmis FBref sayfalarinin (Ctrl+S) klasoru")
    parser.add_argument("--tm", help="Transfermarkt players.csv yolu (varsayilan: build_market_values'in varsayilani)")
    args = parser.parse_args(argv)

    try:
        import bs4  # noqa: F401
        if not args.html_dir:
            import playwright  # noqa: F401
    except ImportError:
        print("Eksik paket. Once: pip install -r requirements-update.txt && python -m playwright install chromium",
              file=sys.stderr)
        return 1

    if args.html_dir:
        saved = index_saved_pages(args.html_dir)  # klasordeki yeni ligleri de LEAGUES'e ekler
        leagues = [f for f in (args.league or list(LEAGUES)) if any((f, n) in saved for n in PAGES)]
        for f in leagues:
            missing = [n for n in PAGES if (f, n) not in saved]
            if missing:
                print(f"   UYARI: {f} icin eksik sayfa: {', '.join(missing)} (bu lig atlanacak)")
        old = {f: stale_pages(f) for f in leagues}
        for f, pages in old.items():
            if pages:
                print(f"   UYARI: {f} icin su sayfalar digerlerinden eski: {', '.join(pages)}. "
                      "Farkli tarihli tablolar karisacagi icin bu lig atlanacak; o sayfalari yeniden kaydet.")
        leagues = [f for f in leagues if not old[f]]
        if not leagues:
            print("Guncellenecek lig kalmadi.", file=sys.stderr)
            return 1
        if not leagues:
            print("Klasorde taninan FBref sayfasi yok.", file=sys.stderr)
            return 1

        def get_html(url, table_id, name, first, _folder=None):
            key = next(((f, n) for (f, n) in saved if n == name and page_url(LEAGUES[f][0], LEAGUES[f][1],
                                                                            PAGES[n][0]) == url), None)
            if key is None:
                raise UpdateError(f"Kayitli sayfa eksik: {url}")
            return saved[key]

        class _NoBrowser:
            def close(self):
                pass
        browser = _NoBrowser()
    else:
        leagues = args.league or list(LEAGUES)
        browser = FBrefBrowser()

        def get_html(url, table_id, name, first):
            if not first:
                time.sleep(random.uniform(*DELAY_RANGE))
            return browser.fetch(url, table_id)
    done, failed = [], []
    try:
        for i, folder in enumerate(leagues):
            print(f"[{i + 1}/{len(leagues)}] {LEAGUES[folder][2]}")
            try:
                update_league(get_html, folder, first=(i == 0))
                done.append(folder)
            except UpdateError as exc:
                print(f"   ATLANDI: {exc}", file=sys.stderr)
                failed.append(folder)
                if "429" in str(exc):
                    break
    finally:
        browser.close()

    if done:
        new = {f: LEAGUES[f] for f in done if f not in BUILTIN_LEAGUES}
        if new:
            save_registry({**load_registry(), **new})
            from data_processor import DEFAULT_LEAGUE_STRENGTH, UNKNOWN_LEAGUE_STRENGTH
            for f, (_, _, comp) in new.items():
                lg = comp.split(" ", 1)[1]
                k = DEFAULT_LEAGUE_STRENGTH.get(lg)
                print(f"   Yeni lig: {lg} -> lig katsayisi "
                      + (f"{k:.2f}" if k else f"{UNKNOWN_LEAGUE_STRENGTH:.2f} (varsayilan; data_processor.py'de ayarla)"))
        mark_updated(done)
        from scripts.snapshot import main as snapshot
        snapshot([])
        if not args.skip_market_values:
            from scripts.build_market_values import main as build_market_values
            tm_args = ["--tm", args.tm] if args.tm else []
            tm_default = os.path.join(DATA_DIR, "players.csv.gz")
            if args.tm or os.path.exists(tm_default):
                print("Piyasa degerleri yeniden eslestiriliyor (~3 dk)...")
                build_market_values(tm_args)
            else:
                print("Not: data/players.csv.gz yok; piyasa degeri eslestirmesi haftalik GitHub isinde yapilacak.")
    print(f"Guncellenen: {', '.join(done) or '-'}" + (f" | Basarisiz: {', '.join(failed)}" if failed else ""))
    if done:
        print("Simdi kontrol et: python -m pytest -q   ardindan git add data && git commit && git push")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
