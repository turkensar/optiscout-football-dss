"""Oyuncu Profili sayfası: radar, güçlü ve zayıf yönler, rolündeki sıralama, benzer oyuncular."""
from ui import page_setup

globals().update(page_setup())

import player_profile as pp  # noqa: E402
import scout_report  # noqa: E402
import watchlist as wlm  # noqa: E402

st.subheader("👤 Oyuncu Profili")

# Seçilebilecek oyuncular: seçili liglerdeki güncel kulüp satırları, skora göre
pool = filtered_df
if "Is_Current_Club" in pool.columns:
    pool = pool[pool["Is_Current_Club"]]
pool = pool.sort_values("OptiScout_Score", ascending=False)
labels = dict(zip(pool["Row_Key"], pool["Player"] + " · " + pool["Squad"] + " (" + pool["League"] + ")"))
keys = list(labels)
if not keys:
    st.info("Seçili liglerde oyuncu yok.")
    st.stop()

wanted = st.session_state.get("profile_key")
if wanted not in labels:
    wanted = keys[0]
row_key = st.selectbox(
    "Oyuncu", keys, index=keys.index(wanted), format_func=lambda k: labels[k], key="profile_select",
    help="Yazarak arayabilirsin. Diğer sayfalardaki tablolarda bir oyuncunun satırına tıklayınca da bu sayfa açılır.",
)
st.session_state["profile_key"] = row_key

row = pp.pick_row(pool, row_key)
info = pp.header(row)
table = pp.profile_table(df, row_key)  # yüzdelik: rolündeki bütün oyuncular (süre filtresini geçen)
strong, weak = pp.strengths_weaknesses(table)

# ---- Başlık
st.markdown(f"### {info['name']}")
sub = [info["club"], info["league"], info["role"]]
if isinstance(info["sub_position"], str):
    _sp = SUB_POSITION_TR.get(info["sub_position"], info["sub_position"])
    if _sp != info["role"]:
        sub.append(_sp)
if info["age"] is not None:
    sub.append(f"{info['age']} yaş")
if isinstance(info["foot"], str):
    sub.append({"right": "sağ ayaklı", "left": "sol ayaklı", "both": "iki ayaklı"}.get(info["foot"], info["foot"]))
if pd.notna(info["height"]):
    sub.append(f"{info['height'] / 100:.2f} m")
st.caption(" · ".join(str(x) for x in sub if x))

_wl = st.session_state.setdefault("watchlist", {})
_in_wl = row_key in _wl
w1, w2 = st.columns([1, 4])
if w1.button("★ Listeden çıkar" if _in_wl else "⭐ İzleme listesine ekle", key="wl_toggle"):
    st.session_state["watchlist"] = (wlm.remove(_wl, row_key) if _in_wl
                                     else wlm.add(_wl, row_key, info["name"], info["club"]))
    st.rerun()
if _in_wl:
    _note = w2.text_input("Scout notu", value=_wl[row_key].get("note", ""), key=f"wl_note_{row_key}",
                          placeholder="ör. sol ayağı çok iyi, hava toplarında zayıf",
                          label_visibility="collapsed")
    if _note != _wl[row_key].get("note", ""):
        _wl[row_key]["note"] = _note

m1, m2, m3, m4 = st.columns(4)
m1.metric("OptiScout", f"{info['score']:.1f}" if pd.notna(info["score"]) else "—",
          help="Rolündeki oyuncularla kıyaslanan bu sezonun form skoru (0-100).")
conf = info["confidence"]
m2.metric("Dakika", f"{info['minutes']:,}" if info["minutes"] is not None else "—",
          delta=f"güven %{conf:.0f}" if pd.notna(conf) else None, delta_color="off",
          help="Güven: az dakikada skor ortalamaya (50) doğru çekilir; ~10 tam maçtan sonra %100.")
m3.metric("Piyasa Değeri", fmt_value(info["value_eur"] / 1e6) if pd.notna(info["value_eur"]) else "—")
m4.metric("Sözleşme", info["contract"] if isinstance(info["contract"], str) else "—",
          delta=info["contract_expiry"] if isinstance(info["contract_expiry"], str) else None, delta_color="off")

# ---- Radar + güçlü/zayıf yönler
c_radar, c_text = st.columns([3, 2])
with c_radar:
    radar = table.dropna(subset=["Percentile"]).drop_duplicates("Label")
    if len(radar) >= 3:
        # Uzun eksen adları kısaltılır (grafiğin kenarından taşmasın)
        short = {"Rakip ceza sahasında topla buluşma /90": "Ceza sahası teması /90",
                 "Penaltısız gol + asist /90": "PS'siz G+A /90", "Top kapma + pas arası /90": "Top kapma+araya /90",
                 "Son 1/3'te isabetli pas /90": "Son 1/3 pas /90"}
        names = [short.get(x, x) for x in radar["Label"]]
        theta = names + [names[0]]
        r = radar["Percentile"].tolist() + [radar["Percentile"].iloc[0]]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[50] * len(theta), theta=theta, mode="lines", name="Rol ortalaması",
                                      line=dict(color="#9ca3af", dash="dot")))
        fig.add_trace(go.Scatterpolar(r=r, theta=theta, fill="toself", name=info["name"],
                                      line=dict(color="#22c55e"), fillcolor="rgba(34,197,94,0.25)",
                                      hovertemplate="%{theta}: %{r:.0f}. yüzdelik<extra></extra>"))
        fig.update_layout(template="plotly_dark", height=470, margin=dict(l=60, r=60, t=40, b=30),
                          polar=dict(radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75, 100])),
                          legend=dict(orientation="h", y=-0.08),
                          title=f"Rolündeki oyunculara göre yüzdelik ({info['role']})")
        st.plotly_chart(fig, key="profile_radar")
    else:
        st.info("Radar için yeterli veri yok.")
with c_text:
    st.markdown("**💪 Güçlü yönler**")
    if strong.empty:
        st.caption("Rolünde üst %30'a giren bir metriği yok.")
    for _, s in strong.iterrows():
        st.markdown(f"- **{s['Label']}** ({s['Value_Text']}) · {pp.describe(s['Percentile'])}")
    st.markdown("**🔧 Gelişim alanları**")
    if weak.empty:
        st.caption("Rolünde alt %35'te kalan bir metriği yok.")
    for _, w in weak.iterrows():
        st.markdown(f"- **{w['Label']}** ({w['Value_Text']}) · {pp.describe(w['Percentile'])}")
    st.caption(f"Kıyas: {info['role']} rolündeki, süre filtresini (≥ {min_mins} dk) geçen oyuncular. "
               "FotMob/Sofascore verisi olmayan metrikler gösterilmez.")

with st.expander("📋 Bütün metrikler"):
    st.dataframe(
        table[["Group", "Label", "Value_Text", "Percentile", "Peers"]].rename(columns={
            "Group": "Tür", "Label": "Metrik", "Value_Text": "Değer", "Percentile": "Yüzdelik",
            "Peers": "Kıyaslanan oyuncu"}),
        hide_index=True, width="stretch",
        column_config={"Yüzdelik": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d")},
    )

# ---- Benzer oyuncular
st.markdown("**🔁 Benzer oyuncular** (aynı rol, stil + seviye benzerliği)")
try:
    similar = cached_similar_players(data_key, row_key, 5, 40, tuple(selected_leagues), team_style_weight)
except ValueError:
    similar = None
if similar is None or similar.empty:
    st.caption("Benzer oyuncu bulunamadı.")
else:
    player_table(
        similar[["Player", "Squad", "League", "Age", "Similarity_Score", "OptiScout_Score"]
                + (["Market_Value_M"] if has_values else [])],
        similar["Row_Key"], key="tbl_profile_similar", hide_index=True,
    )

# ---- Scout raporu (tek sayfa PNG / PDF)
st.markdown("---")
_v = load_data_versions()
_footer = ("Veri: FBref (Big-5 " + _v.get("big5_updated", "—") + "), Transfermarkt, FotMob, Sofascore · "
           f"Kıyas: {info['role']} rolü, ≥ {min_mins} dk · OptiScout · {pd.Timestamp.today():%d.%m.%Y}")


@st.cache_data(max_entries=32, show_spinner="Scout raporu hazırlanıyor...")
def _report(cache_key, footer):  # cache_key: oyuncu + ayarlar (rapor girdileri bunlardan türer)
    return scout_report.render_scout_report(info, table, similar, footer, SUB_POSITION_TR)


_png, _pdf = _report((data_key, row_key, tuple(selected_leagues), team_style_weight), _footer)
_fname = "scout_" + "".join(ch if ch.isalnum() else "_" for ch in str(info["name"])).strip("_").lower()
d1, d2, _ = st.columns([1, 1, 3])
d1.download_button("📄 Scout raporu (PDF)", _pdf, file_name=f"{_fname}.pdf", mime="application/pdf",
                   key="dl_report_pdf")
d2.download_button("🖼️ Scout raporu (PNG)", _png, file_name=f"{_fname}.png", mime="image/png",
                   key="dl_report_png")
with st.expander("Rapor önizlemesi"):
    st.image(_png, width=520)
