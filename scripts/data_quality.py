"""
Veri kalite raporu: her veri güncellemesinden sonra (scripts/update_data.py) ya da elle çalışır.

    python scripts/data_quality.py                         # rapor yaz
    python scripts/data_quality.py --previous-mv eski.csv  # oyuncu bazında değişimleri de karşılaştır

Kontroller:
  * Lig başına oyuncu kaydı, kulüp sayısı, piyasa değeri / alt mevki / FotMob / Sofascore eşleşme oranı
  * Sezon içinde kulüp değiştiren oyuncular (birden çok kulüp satırı) ve güncel kadroya göre ayrılanlar
  * Bir önceki rapora göre: lig kaydı ya da eşleşme oranı belirgin düştü mü?
  * Bir önceki market_values.csv'ye göre: yeni / kaybolan oyuncu, olağan dışı değer değişimi
  * Kaynak tarihleri: hangi veri ne kadar eski?

Çıktılar: data/quality_report.md (okunabilir) ve data/quality_report.json (bir sonraki karşılaştırma
için). Sorun bulunursa uyarı yazar (GitHub Actions'ta sarı uyarı). Rapor veri güncellemesini
durdurmaz; yalnızca neyin bozulmuş olabileceğini gösterir.
"""
import argparse
import datetime as dt
import json
import os
import sys

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from data_processor import FootballDataProcessor  # noqa: E402
from i18n import translate  # noqa: E402

DATA_DIR = os.path.join(BASE_DIR, "data")
REPORT_MD = os.path.join(DATA_DIR, "quality_report.md")
REPORT_JSON = os.path.join(DATA_DIR, "quality_report.json")
VERSIONS = os.path.join(DATA_DIR, "data_versions.json")

# Uyarı eşikleri
MATCH_DROP_PP = 10.0        # bir ligin eşleşme oranı önceki rapora göre bu kadar puan düşerse
ROWS_DROP_SHARE = 0.20      # bir ligin oyuncu kaydı %20'den fazla azalırsa
MIN_MATCH_RATE = 70.0       # piyasa değeri eşleşmesi bu oranın altındaki lig
VALUE_JUMP_SHARE = 0.60     # oyuncu değeri %60'tan fazla değiştiyse ...
VALUE_JUMP_MIN_EUR = 10e6   # ... ve fark en az €10M ise "olağan dışı"
STALE_DAYS = 45             # kaynak bu kadar günden eskiyse


def _pct(mask: pd.Series) -> float:
    return round(100.0 * float(mask.mean()), 1) if len(mask) else 0.0


def league_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for league, g in df.groupby("League"):
        rows.append({
            "League": league,
            "Rows": int(len(g)),
            "Clubs": int(g["Squad"].nunique()),
            "Value_%": _pct(g["Market_Value_EUR"].notna()),
            "SubPos_%": _pct(g["TM_Sub_Position"].notna()) if "TM_Sub_Position" in g else 0.0,
            "FotMob_%": _pct(g["FotMob_Rating"].notna()) if "FotMob_Rating" in g else 0.0,
            "Sofascore_%": _pct(g["Sofascore_Rating"].notna()) if "Sofascore_Rating" in g else 0.0,
            "Multi_Club_Rows": int(g["Player_ID"].isin(df.loc[df["Player_ID"].duplicated(), "Player_ID"]).sum()),
            "Left_Club": int(g["Left_Club"].sum()) if "Left_Club" in g else 0,
        })
    return pd.DataFrame(rows).sort_values("League").reset_index(drop=True)


def value_changes(prev_mv: pd.DataFrame, cur_mv: pd.DataFrame) -> dict:
    """Oyuncu bazında: yeni / kaybolan eşleşme ve olağan dışı değer değişimleri."""
    p = prev_mv.drop_duplicates("Row_Key").set_index("Row_Key")
    c = cur_mv.drop_duplicates("Row_Key").set_index("Row_Key")
    p_val = p["Market_Value_EUR"].dropna()
    c_val = c["Market_Value_EUR"].dropna()
    common = p_val.index.intersection(c_val.index)
    diff = (c_val[common] - p_val[common])
    rel = diff.abs() / p_val[common].where(p_val[common] > 0)
    jumps = diff[(rel > VALUE_JUMP_SHARE) & (diff.abs() >= VALUE_JUMP_MIN_EUR)]
    jump_rows = [{"Row_Key": k, "Before": float(p_val[k]), "After": float(c_val[k])}
                 for k in jumps.abs().sort_values(ascending=False).index[:25]]
    return {
        "new_matches": int(len(c_val.index.difference(p_val.index))),
        "lost_matches": int(len(p_val.index.difference(c_val.index))),
        "changed_values": int((diff != 0).sum()),
        "unusual_jumps": jump_rows,
    }


def source_ages(today: dt.date) -> dict:
    # Elle çekim tarihleri yerel (İstanbul) saatle yazılır, CI UTC çalışır: gelecekte görünen tarih 0 gün sayılır.
    try:
        with open(VERSIONS, encoding="utf-8") as f:
            v = json.load(f)
    except (OSError, ValueError):
        return {}
    ages = {}
    for key in ("big5_updated", "transfermarkt_snapshot", "team_style_updated", "fotmob_players_updated",
                "sofascore_updated"):
        if v.get(key):
            try:
                ages[key] = max(0, (today - dt.date.fromisoformat(str(v[key])[:10])).days)
            except ValueError:
                pass
    for league, date in (v.get("leagues") or {}).items():  # ek ligler (FBref sayfaları)
        try:
            ages[f"fbref:{league}"] = max(0, (today - dt.date.fromisoformat(str(date)[:10])).days)
        except ValueError:
            pass
    live = v.get("transfermarkt_live") or {}
    for code, date in live.items():
        try:
            ages[f"transfermarkt_live:{code}"] = max(0, (today - dt.date.fromisoformat(date)).days)
        except ValueError:
            pass
    return ages


def build_report(df: pd.DataFrame, previous: dict = None, prev_mv: pd.DataFrame = None,
                 cur_mv: pd.DataFrame = None, today: dt.date = None) -> dict:
    today = today or dt.date.today()
    leagues = league_table(df)
    summary = {
        "rows": int(len(df)),
        "players": int(df["Player_ID"].nunique()),
        "value_%": _pct(df["Market_Value_EUR"].notna()),
        "multi_club_players": int(df.loc[df["Player_ID"].duplicated(), "Player_ID"].nunique()),
        "left_club_rows": int(df["Left_Club"].sum()) if "Left_Club" in df else 0,
    }
    found = []  # (Türkçe metin, değerler): iki dilde yazılır
    for _, r in leagues.iterrows():
        if r["Value_%"] < MIN_MATCH_RATE:
            found.append(("{league}: piyasa değeri eşleşmesi düşük (%{rate}).",
                          {"league": r["League"], "rate": r["Value_%"]}))
    prev_leagues = {r["League"]: r for r in (previous or {}).get("leagues", [])}
    for _, r in leagues.iterrows():
        old = prev_leagues.get(r["League"])
        if not old:
            continue
        if old["Value_%"] - r["Value_%"] >= MATCH_DROP_PP:
            found.append(("{league}: piyasa değeri eşleşmesi %{before} → %{after} düştü.",
                          {"league": r["League"], "before": old["Value_%"], "after": r["Value_%"]}))
        if old["Rows"] and (old["Rows"] - r["Rows"]) / old["Rows"] > ROWS_DROP_SHARE:
            found.append(("{league}: oyuncu kaydı {before} → {after} azaldı.",
                          {"league": r["League"], "before": old["Rows"], "after": r["Rows"]}))
    for league in set(prev_leagues) - set(leagues["League"]):
        found.append(("{league}: lig veriden kayboldu.", {"league": league}))
    changes = value_changes(prev_mv, cur_mv) if prev_mv is not None and cur_mv is not None else None
    if changes and changes["unusual_jumps"]:
        found.append(("{n} oyuncunun piyasa değeri olağan dışı değişti (>%{share} ve ≥ €{eur:.0f}M); kontrol edin.",
                      {"n": len(changes["unusual_jumps"]), "share": int(VALUE_JUMP_SHARE * 100),
                       "eur": VALUE_JUMP_MIN_EUR / 1e6}))
    ages = source_ages(today)
    for key, days in ages.items():
        if days > STALE_DAYS and not key.startswith("transfermarkt_snapshot"):
            found.append(("Kaynak eski: {key} {days} gündür güncellenmedi.", {"key": key, "days": days}))
    return {
        "date": today.isoformat(),
        "summary": summary,
        "leagues": leagues.to_dict("records"),
        "changes": changes,
        "source_age_days": ages,
        "warnings": [translate("tr", text, **values) for text, values in found],
        "warnings_en": [translate("en", text, **values) for text, values in found],
    }


def to_markdown(rep: dict) -> str:
    s = rep["summary"]
    lines = [
        f"# Veri Kalite Raporu · {rep['date']}",
        "",
        f"- **Oyuncu kaydı:** {s['rows']:,} ({s['players']:,} farklı oyuncu)",
        f"- **Piyasa değeri eşleşmesi:** %{s['value_%']}",
        f"- **Sezon içinde kulüp değiştiren oyuncu:** {s['multi_club_players']}",
        f"- **Güncel Transfermarkt kadrosuna göre kulübünden ayrılan satır:** {s['left_club_rows']}",
        "",
    ]
    if rep["warnings"]:
        lines += ["## ⚠️ Uyarılar", ""] + [f"- {w}" for w in rep["warnings"]] + [""]
    else:
        lines += ["## ✅ Uyarı yok", ""]
    if rep.get("changes"):
        c = rep["changes"]
        lines += ["## Bir önceki güncellemeye göre", "",
                  f"- Yeni değer eşleşmesi: {c['new_matches']} · kaybolan: {c['lost_matches']} · "
                  f"değeri değişen: {c['changed_values']}", ""]
        if c["unusual_jumps"]:
            lines += ["| Oyuncu | Önce | Sonra |", "| :--- | ---: | ---: |"]
            lines += [f"| {j['Row_Key']} | €{j['Before'] / 1e6:.1f}M | €{j['After'] / 1e6:.1f}M |"
                      for j in c["unusual_jumps"]]
            lines.append("")
    lines += ["## Lig bazında", "",
              "| Lig | Kayıt | Kulüp | Değer % | Alt mevki % | FotMob % | Sofascore % | Çok kulüplü | Ayrılan |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["leagues"]:
        lines.append(f"| {r['League']} | {r['Rows']} | {r['Clubs']} | {r['Value_%']} | {r['SubPos_%']} | "
                     f"{r['FotMob_%']} | {r['Sofascore_%']} | {r['Multi_Club_Rows']} | {r['Left_Club']} |")
    if rep.get("source_age_days"):
        groups = {}
        for k, v in rep["source_age_days"].items():
            name = k.split(":")[0]
            groups.setdefault(name, []).append(v)
        labels = {"big5_updated": "Big-5 (FBref/Kaggle)", "fbref": "Ek ligler (FBref)",
                  "transfermarkt_snapshot": "Transfermarkt Kaggle kopyası",
                  "transfermarkt_live": "Güncel Transfermarkt (elle çekilen ligler)",
                  "sofascore_updated": "Sofascore", "team_style_updated": "Takım stili (FotMob)",
                  "fotmob_players_updated": "FotMob oyuncu"}
        lines += ["", "## Kaynak yaşları", ""]
        for name, vals in groups.items():
            span = f"{min(vals)}–{max(vals)}" if len(vals) > 1 and min(vals) != max(vals) else f"{max(vals)}"
            lines.append(f"- {labels.get(name, name)}: {span} gün" + (f" ({len(vals)} kaynak)" if len(vals) > 1 else ""))
    return "\n".join(lines) + "\n"


def emit_warnings(warnings: list) -> None:
    prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") else "UYARI: "
    for w in warnings:
        print(prefix + "Veri kalitesi: " + w)


def main(argv=None, previous_mv: pd.DataFrame = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--previous-mv", help="Karşılaştırma için önceki market_values.csv")
    parser.add_argument("--out-md", default=REPORT_MD)
    parser.add_argument("--out-json", default=REPORT_JSON)
    args = parser.parse_args(argv)

    previous = None
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json, encoding="utf-8") as f:
                previous = json.load(f)
        except (OSError, ValueError):
            previous = None
    if previous_mv is None and args.previous_mv and os.path.exists(args.previous_mv):
        previous_mv = pd.read_csv(args.previous_mv)
    mv_path = os.path.join(DATA_DIR, "market_values.csv")
    cur_mv = pd.read_csv(mv_path) if os.path.exists(mv_path) else None

    df = FootballDataProcessor().clean_and_engineer(min_minutes=0)
    rep = build_report(df, previous, previous_mv, cur_mv)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(to_markdown(rep))
    print(f"Veri kalite raporu yazıldı: {os.path.relpath(args.out_md, BASE_DIR)} "
          f"({len(rep['warnings'])} uyarı)")
    emit_warnings(rep["warnings"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
