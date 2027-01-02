"""
Tek sayfalık scout raporu (PNG ve PDF): oyuncu profilinin paylaşılabilir / yazdırılabilir hali.

İçerik: başlık bilgileri, dört özet kutu (OptiScout, dakika + güven, piyasa değeri, sözleşme),
rol içi yüzdelik radarı, güçlü yönler ve gelişim alanları, benzer oyuncular. Görsel dil
Kafa Kafaya kartlarıyla aynıdır (headtohead.py: renkler ve Inter yazı tipi). Ek bağımlılık
gerekmez: çizim Pillow ile yapılır, PDF de Pillow ile kaydedilir.
"""
import io
import math

import pandas as pd

from headtohead import BG, CARD, DIM, LINE, MUTED, TXT, _fit, _font, tr_num, tr_upper
from i18n import T, thousands
import player_profile as pp

W, H = 1240, 1754  # A4 dikey, 150 dpi
GREEN = (34, 197, 94)
RED = (248, 113, 113)
GOLD = (253, 185, 18)
RADAR_H, SW_H = 530, 280
_RADAR_SHORT = {"Rakip ceza sahasında topla buluşma /90": "Ceza sahası teması /90",
                "Penaltısız gol + asist /90": "PS'siz G+A /90", "Top kapma + pas arası /90": "Top kapma+araya /90",
                "Son 1/3'te isabetli pas /90": "Son 1/3 pas /90", "Gol yemeden biten maç": "Gol yemeden maç"}
_FOOT = {"right": "sağ ayaklı", "left": "sol ayaklı", "both": "iki ayaklı"}


def _money(v) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"€{v / 1e6:,.1f}M".replace(".0M", "M") if v >= 1e6 else f"€{v / 1e3:,.0f}K"


def _subtitle(info: dict, sub_position_tr: dict = None) -> str:
    parts = [info.get("club"), info.get("league"), info.get("role")]
    sp = info.get("sub_position")
    if isinstance(sp, str):
        sp = (sub_position_tr or {}).get(sp, sp)
        if sp != info.get("role"):
            parts.append(sp)
    if info.get("age") is not None:
        parts.append(T("{age} yaş", age=info["age"]))
    if isinstance(info.get("foot"), str):
        parts.append(T(_FOOT.get(info["foot"], info["foot"])))
    if info.get("height") is not None and pd.notna(info.get("height")):
        parts.append(tr_num(f"{info['height'] / 100:.2f}") + " m")
    return " · ".join(str(p) for p in parts if p)


def _radar(img, cx, cy, radius, labels, values):
    from PIL import Image, ImageDraw
    d = ImageDraw.Draw(img)
    n = len(labels)
    ang = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]
    for ring in (25, 50, 75, 100):
        pts = [(cx + radius * ring / 100 * math.cos(a), cy + radius * ring / 100 * math.sin(a)) for a in ang]
        d.polygon(pts, outline=LINE if ring != 50 else DIM, width=2 if ring == 50 else 1)
    for a in ang:
        d.line((cx, cy, cx + radius * math.cos(a), cy + radius * math.sin(a)), fill=LINE, width=1)
    pts = [(cx + radius * max(v, 3) / 100 * math.cos(a), cy + radius * max(v, 3) / 100 * math.sin(a))
           for v, a in zip(values, ang)]
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).polygon(pts, fill=GREEN + (70,))
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))
    d = ImageDraw.Draw(img)
    d.line(pts + [pts[0]], fill=GREEN, width=4, joint="curve")
    for p in pts:
        d.ellipse((p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6), fill=GREEN)
    short = {T(k): T(v) for k, v in _RADAR_SHORT.items()}
    vf = _font("InterDisplay-ExtraBold.otf", 22)
    for lab, v, a in zip(labels, values, ang):
        x, y = cx + (radius + 26) * math.cos(a), cy + (radius + 26) * math.sin(a)
        anchor_x = "l" if math.cos(a) > 0.25 else ("r" if math.cos(a) < -0.25 else "m")
        lab = short.get(lab, lab)
        f = _fit(d, lab, "Inter-Bold.otf", 19, 230, 13)
        d.text((x, y - 12), lab, font=f, fill=MUTED, anchor=anchor_x + "m")
        d.text((x, y + 13), f"{v:.0f}", font=vf, fill=TXT, anchor=anchor_x + "m")
    return img


def render_scout_report(info: dict, table: pd.DataFrame, similar: pd.DataFrame = None,
                        footer: str = "", sub_position_tr: dict = None) -> tuple:
    """(png_bytes, pdf_bytes) döndürür. table: player_profile.profile_table çıktısı."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    M = 72
    # Başlık
    d.text((M, 64), T("OPTISCOUT · SCOUT RAPORU"), font=_font("Inter-Bold.otf", 24), fill=MUTED)
    name = str(info.get("name", ""))
    d.text((M, 104), name, font=_fit(d, name, "InterDisplay-ExtraBold.otf", 76, W - 2 * M), fill=TXT)
    sub = _subtitle(info, sub_position_tr)
    d.text((M, 200), sub, font=_fit(d, sub, "Inter-Regular.otf", 28, W - 2 * M, 16), fill=MUTED)

    # Özet kutuları
    conf = info.get("confidence")
    boxes = [
        ("OPTISCOUT", "—" if pd.isna(info.get("score")) else tr_num(f"{info['score']:.1f}"), T("rol içi 0–100")),
        (T("DAKİKA"), "—" if info.get("minutes") is None else thousands(info["minutes"]),
         T("güven %{conf:.0f}", conf=conf) if conf is not None and pd.notna(conf) else ""),
        (T("PİYASA DEĞERİ"), _money(info.get("value_eur")), "Transfermarkt"),
        (T("SÖZLEŞME"), info.get("contract") if isinstance(info.get("contract"), str) else "—",
         info.get("contract_expiry") if isinstance(info.get("contract_expiry"), str) else ""),
    ]
    bw, by, bh, gap = (W - 2 * M - 3 * 20) // 4, 262, 150, 20
    for i, (lab, val, note) in enumerate(boxes):
        x = M + i * (bw + gap)
        d.rounded_rectangle((x, by, x + bw, by + bh), radius=18, fill=CARD)
        d.text((x + 24, by + 22), lab, font=_font("Inter-Bold.otf", 18), fill=MUTED)
        d.text((x + 24, by + 52), str(val), font=_fit(d, str(val), "InterDisplay-ExtraBold.otf", 46, bw - 48),
               fill=GOLD if i == 0 else TXT)
        if note:
            d.text((x + 24, by + 112), str(note), font=_fit(d, str(note), "Inter-Regular.otf", 18, bw - 48, 12),
                   fill=DIM)

    # Radar
    top = by + bh + 40
    d.rounded_rectangle((M, top, W - M, top + RADAR_H), radius=22, fill=CARD)
    d.text((M + 28, top + 24), tr_upper(T("Rolündeki oyunculara göre yüzdelik · {role}", role=info.get("role", ""))),
           font=_font("Inter-Bold.otf", 20), fill=MUTED)
    radar = table.dropna(subset=["Percentile"]).drop_duplicates("Label").head(12)
    if len(radar) >= 3:
        _radar(img, W // 2, top + RADAR_H // 2 + 38, 185, radar["Label"].tolist(), radar["Percentile"].tolist())
        d = ImageDraw.Draw(img)
        d.text((W - M - 28, top + RADAR_H - 24), T("koyu halka: rol ortalaması (50)"), font=_font("Inter-Regular.otf", 16),
               fill=DIM, anchor="rs")

    # Güçlü yönler / gelişim alanları
    strong, weak = pp.strengths_weaknesses(table)
    top2 = top + RADAR_H + 26
    colw = (W - 2 * M - 30) // 2
    for j, (title, rows, col, empty) in enumerate([
        (T("GÜÇLÜ YÖNLER"), strong, GREEN, T("Rolünde ilk %30'a giren metriği yok")),
        (T("GELİŞİM ALANLARI"), weak, RED, T("Rolünde son %35'te kalan metriği yok")),
    ]):
        x = M + j * (colw + 30)
        d.rounded_rectangle((x, top2, x + colw, top2 + SW_H), radius=22, fill=CARD)
        d.text((x + 28, top2 + 24), title, font=_font("Inter-Bold.otf", 20), fill=col)
        if rows.empty:
            d.text((x + 28, top2 + 70), empty, font=_font("Inter-Regular.otf", 20), fill=DIM)
        for k, (_, r) in enumerate(rows.head(4).iterrows()):
            y = top2 + 66 + k * 50
            d.text((x + 28, y), str(r["Label"]), font=_fit(d, str(r["Label"]), "Inter-Bold.otf", 22, colw - 150, 14),
                   fill=TXT)
            d.text((x + colw - 28, y), str(r["Value_Text"]), font=_font("InterDisplay-ExtraBold.otf", 24), fill=TXT,
                   anchor="ra")
            d.text((x + 28, y + 28), pp.describe(r["Percentile"]), font=_font("Inter-Regular.otf", 17), fill=MUTED)

    # Benzer oyuncular
    top3 = top2 + SW_H + 26
    d.rounded_rectangle((M, top3, W - M, H - 120), radius=22, fill=CARD)
    d.text((M + 28, top3 + 24), T("BENZER OYUNCULAR · stil + seviye benzerliği"), font=_font("Inter-Bold.otf", 20),
           fill=MUTED)
    if similar is not None and not similar.empty:
        hf, rf = _font("Inter-Bold.otf", 16), _font("Inter-Regular.otf", 21)
        cols = [(M + 28, T("OYUNCU"), "l"), (M + 470, T("KULÜP"), "l"), (W - M - 330, T("BENZERLİK"), "r"),
                (W - M - 180, "OPTISCOUT", "r"), (W - M - 28, T("DEĞER"), "r")]
        for x, h, a in cols:
            d.text((x, top3 + 66), h, font=hf, fill=DIM, anchor=a + "a")
        for k, (_, r) in enumerate(similar.head(5).iterrows()):
            y = top3 + 96 + k * 38
            d.text((M + 28, y), str(r["Player"]), font=_fit(d, str(r["Player"]), "Inter-Bold.otf", 21, 420, 13), fill=TXT)
            d.text((M + 470, y), str(r["Squad"]), font=_fit(d, str(r["Squad"]), "Inter-Regular.otf", 21, 280, 13),
                   fill=MUTED)
            d.text((W - M - 330, y), tr_num(f"{r['Similarity_Score']:.0f}"), font=rf, fill=TXT, anchor="ra")
            d.text((W - M - 180, y), tr_num(f"{r['OptiScout_Score']:.1f}"), font=rf, fill=TXT, anchor="ra")
            d.text((W - M - 28, y), _money(r.get("Market_Value_EUR")), font=rf, fill=TXT, anchor="ra")
    else:
        d.text((M + 28, top3 + 70), T("Benzer oyuncu bulunamadı."), font=_font("Inter-Regular.otf", 20), fill=DIM)

    # Alt bilgi
    d.line((M, H - 92, W - M, H - 92), fill=LINE, width=2)
    d.text((M, H - 72), footer, font=_fit(d, footer, "Inter-Regular.otf", 18, W - 2 * M, 12), fill=DIM)

    png = io.BytesIO()
    img.save(png, format="PNG")
    pdf = io.BytesIO()
    img.save(pdf, format="PDF", resolution=150.0)
    return png.getvalue(), pdf.getvalue()
