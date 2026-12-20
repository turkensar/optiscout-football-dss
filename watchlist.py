"""
İzleme listesi: oyuncu, not, etiket ve eklenme tarihi. Arayüzden bağımsız yardımcılar.

Liste oturumda (st.session_state["watchlist"]) tutulur: {Row_Key: {"note", "tags", "added"}}.
Streamlit Cloud'da kalıcı bir dosya alanı olmadığından liste JSON olarak indirilip sonra
geri yüklenebilir; JSON biçimi sürümlüdür ve oyuncu adı/kulübü de saklanır (veri güncellenip
Row_Key değişse bile listeyi okumak mümkün olsun).
"""
import datetime as dt
import json

import pandas as pd

FORMAT_VERSION = 1


def add(wl: dict, row_key: str, player: str = "", squad: str = "", note: str = "", tags: list = None) -> dict:
    wl = dict(wl or {})
    old = wl.get(row_key, {})
    wl[row_key] = {
        "player": player or old.get("player", ""),
        "squad": squad or old.get("squad", ""),
        "note": note if note else old.get("note", ""),
        "tags": list(tags) if tags is not None else old.get("tags", []),
        "added": old.get("added") or dt.date.today().isoformat(),
    }
    return wl


def remove(wl: dict, row_key: str) -> dict:
    wl = dict(wl or {})
    wl.pop(row_key, None)
    return wl


def to_json(wl: dict) -> str:
    return json.dumps({"format": FORMAT_VERSION, "app": "OptiScout", "players": wl}, ensure_ascii=False, indent=1)


def from_json(text: str) -> dict:
    """JSON'dan liste. Biçim bozuksa ValueError."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("Dosya okunamadı (JSON değil).") from exc
    players = data.get("players") if isinstance(data, dict) else None
    if not isinstance(players, dict):
        raise ValueError("Bu bir OptiScout izleme listesi değil.")
    out = {}
    for key, v in players.items():
        if not isinstance(v, dict):
            continue
        out[str(key)] = {"player": str(v.get("player", "")), "squad": str(v.get("squad", "")),
                         "note": str(v.get("note", "")), "tags": [str(t) for t in v.get("tags", []) or []],
                         "added": str(v.get("added", ""))}
    return out


def merge(a: dict, b: dict) -> dict:
    """İki listeyi birleştirir; aynı oyuncuda dolu not / etiket korunur."""
    out = dict(a or {})
    for k, v in (b or {}).items():
        if k in out:
            cur = dict(out[k])
            cur["note"] = cur.get("note") or v.get("note", "")
            cur["tags"] = sorted(set(cur.get("tags", [])) | set(v.get("tags", [])))
            out[k] = cur
        else:
            out[k] = v
    return out


def resolve(wl: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Listedeki oyuncuların güncel satırları. Row_Key bulunamazsa ad + kulüp ile, o da yoksa
    yalnızca ad ile eşleştirir (veri güncellemesinde doğum yılı / kulüp yazımı değişmiş olabilir).
    Bulunamayanlar Missing=True ile, istatistikler boş döner."""
    rows = []
    cur = df[df["Is_Current_Club"]] if "Is_Current_Club" in df.columns else df
    by_key = cur.set_index("Row_Key", drop=False)
    for key, v in (wl or {}).items():
        hit = None
        if key in by_key.index:
            hit = by_key.loc[key]
            if isinstance(hit, pd.DataFrame):
                hit = hit.iloc[0]
        else:
            same = cur[(cur["Player"] == v.get("player")) & (cur["Squad"] == v.get("squad"))]
            if same.empty:
                same = cur[cur["Player"] == v.get("player")]
            if len(same) == 1:
                hit = same.iloc[0]
        base = {"WL_Key": key, "Note": v.get("note", ""), "Tags": ", ".join(v.get("tags", [])),
                "Added": v.get("added", ""), "Missing": hit is None}
        if hit is None:
            base.update({"Player": v.get("player", key), "Squad": v.get("squad", "")})
        else:
            base.update(hit.to_dict())
        rows.append(base)
    return pd.DataFrame(rows)
