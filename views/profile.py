"""Oyuncu Profili sayfası: radar, güçlü ve zayıf yönler, rolündeki sıralama, benzer oyuncular."""
from ui import page_setup

globals().update(page_setup())

import headtohead as h2h  # noqa: E402
from data_processor import load_data_versions  # noqa: E402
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
          help="Güven: az dakikada skor liginin ortalamasına doğru çekilir; ~10 tam maçtan sonra %100.")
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

# ---- Oyun tarzı
_styles = row.get("Play_Style_Scores")
if isinstance(_styles, dict):
    st.markdown(f"**🎭 Oyun tarzı: {row['Play_Style_Label']}**")
    _names, _vals = list(_styles)[::-1], list(_styles.values())[::-1]
    fig_style = go.Figure(go.Bar(
        x=_vals, y=_names, orientation="h", marker_color=["#22c55e" if v > 0 else "#6b7280" for v in _vals],
        hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    fig_style.update_layout(template="plotly_dark", height=70 + 34 * len(_names), margin=dict(l=10, r=10, t=10, b=30),
                            xaxis=dict(title="Rolündeki ortalamaya göre", range=[-3, 3], zeroline=True))
    st.plotly_chart(fig_style, key="profile_play_style")
    st.caption("Oyuncunun ne kadar iyi olduğunu değil, rolündekilere göre neyi daha çok yaptığını gösterir; skora "
               "girmez. Puanı birbirine yakın iki tarz birlikte yazılır, hiçbiri öne çıkmıyorsa \"Çok yönlü\" denir.")
elif row["Score_Group"] in tactical_role.STYLES:
    st.caption(f"🎭 Oyun tarzı: en az {tactical_role.MIN_MINUTES} dakika ve FotMob/Sofascore verisi gerektiği için belirlenemedi.")

# ---- Değer tahmini + form geçmişi
c_val, c_form = st.columns(2)
with c_val:
    st.markdown("**💶 Değer tahmini**")
    pred = None
    if has_values:
        _vm = cached_value_model(data_key)
        _p = _vm.predictions
        _p = _p[_p["Row_Key"] == row_key] if "Row_Key" in _p.columns else _p.iloc[0:0]
        pred = _p.iloc[0] if len(_p) else None
    if pred is None:
        st.caption("Piyasa değeri bilinmediği için model tahmini yok.")
    else:
        _ratio = pred["Value_Ratio"]
        _verdict, _color = pp.value_verdict(_ratio)
        v1, v2, v3 = st.columns(3)
        v1.metric("Piyasa değeri", fmt_value(pred["Market_Value_EUR"] / 1e6))
        v2.metric("Performans değeri", fmt_value(pred["Pred_Value_EUR"] / 1e6),
                  help="Bu sezonun performansı, yaş, lig, rol ve sözleşme süresinden; kulübü bilmeden.")
        v3.metric("Fırsat katsayısı", f"{_ratio:.2f}×",
                  help="Performans değeri / piyasa değeri. 1,5 ve üstü: performansına göre ucuz; 0,67 ve altı: pahalı.")
        st.markdown(f":{_color}[**{_verdict}**]")
        _g = cached_growth(data_key)
        _g = _g[_g["Row_Key"] == row_key]
        if len(_g):
            st.markdown(f"📈 Bir yıl içinde değerinin en az %25 **artma olasılığı %{_g['P_Up'].iloc[0]:.0f}**, "
                        f"düşme olasılığı %{_g['P_Down'].iloc[0]:.0f}",
                        help="Geçmiş yıllarda benzer durumdaki oyuncuların (yaş, değer, mevki, oynama payı, gol+asist, "
                             "takım) oranı. Genel ortalama: artma %27, düşme %32. Ayrıntı: Piyasa Fırsatları sayfası.")
        _mt = _vm.metrics
        if pd.notna(pred.get("Pred_Club_EUR")):
            _club_eff = pred["Pred_Club_EUR"] / pred["Pred_Value_EUR"] - 1
            st.markdown(
                f"🏟️ Kulüp dahil tahmin: **{fmt_value(pred['Pred_Club_EUR'] / 1e6)}** · kulüp etkisi "
                f"**{_club_eff:+.0%}**",
                help="Takım arkadaşlarının değeri de bilinince yapılan, piyasaya daha yakın tahmin "
                     f"(ortanca hata %{_mt.get('median_pct_error_with_club', float('nan')) * 100:.0f}). "
                     "Performans değeriyle farkı, kulübün ve itibarın fiyata etkisidir: büyük kulüpte artı, "
                     "küçük kulüpte eksi. Fırsat aramada kulübü bilmeyen performans değeri kullanılır.")
        if pd.notna(pred.get("P1_Min")):
            _season = (load_data_versions().get("prev_seasons") or {}).get("season", "geçen sezon")
            _ga = pred.get("P1_GA90")
            _parts = [f"{int(pred['P1_Min'])} lig dakikası"]
            if pd.notna(_ga):
                _parts.append(f"{_ga:.2f} gol+asist/90")
            if pred.get("NT_Min", 0) > 0:
                _parts.append(f"milli takım turnuvalarında {int(pred['NT_Min'])} dk")
            st.caption(f"📅 {_season}: " + ", ".join(_parts) + ". Modele girdi olarak verildi.")
        _err = _mt.get("median_pct_error")
        st.caption(
            "Tahminler oyuncunun kendi değeri görülmeden yapıldı (çapraz doğrulama)."
            + (f" Performans değerinin ortanca hatası %{_err * 100:.0f}: kesin değil, bir yön gösterir." if _err else "")
            + " Sakatlık geçmişi, potansiyel ve kulübün itibarı modelde yok."
        )
with c_form:
    st.markdown("**📈 Form geçmişi**")
    _hist = cached_history()
    _pid = row.get("Player_ID") if hasattr(row, "get") else None
    series = h2h.form_series(_hist, [_pid]) if (_pid is not None and not _hist.empty) else pd.DataFrame()
    fs = pp.form_summary(series)
    if fs["points"] < 2:
        st.caption("Bu oyuncu için henüz yeterli veri geçmişi yok (en az iki güncelleme gerekir).")
    else:
        fig_h = go.Figure()
        fig_h.add_trace(go.Bar(x=series["Date"], y=series["Min"], name="Toplam dakika", yaxis="y2",
                               marker_color="rgba(148,163,184,0.25)",
                               hovertemplate="%{x|%d.%m}: %{y} dk<extra></extra>"))
        fig_h.add_trace(go.Scatter(x=series["Date"], y=series["OptiScout_Score"], mode="lines+markers",
                                   name="OptiScout", line=dict(color="#22c55e", width=3),
                                   hovertemplate="%{x|%d.%m.%Y}: %{y:.1f}<extra></extra>"))
        fig_h.update_layout(
            template="plotly_dark", height=260, margin=dict(l=40, r=40, t=10, b=30),
            legend=dict(orientation="h", y=-0.25),
            # En az 10 puanlık eksen: küçük oynamalar büyük düşüş/çıkış gibi görünmesin
            yaxis=dict(title="OptiScout", range=[min(fs["worst"] - 2, (fs["best"] + fs["worst"]) / 2 - 5),
                                                  max(fs["best"] + 2, (fs["best"] + fs["worst"]) / 2 + 5)]),
            xaxis=dict(tickformat="%d.%m"),
            yaxis2=dict(overlaying="y", side="right", showgrid=False, title="Dakika", rangemode="tozero"),
        )
        st.plotly_chart(fig_h, key="profile_form_history")
        _arrow = "▲" if fs["change"] > 0 else ("▼" if fs["change"] < 0 else "→")
        st.caption(
            f"{fs['first_date']:%d.%m} → {fs['last_date']:%d.%m}: {fs['first_score']:.1f} → {fs['last_score']:.1f} "
            f"({_arrow} {fs['change']:+.1f}), bu sürede +{fs['added_minutes']} dk. "
            + ("Dakika eklenmeden değişen skor, rolündeki diğer oyuncuların oynamasından kaynaklanır."
               if fs["added_minutes"] < 90 else "")
            + " Tarihler kıyaslanabilsin diye yalnızca FBref metrikleriyle hesaplanır; güncel skordan birkaç puan, bazı oyuncularda daha fazla farklı olabilir; değişimin yönüne bakın."
        )

# ---- FotMob ayrıntıları (skora girmez)
st.markdown("**🔎 Ayrıntılı metrikler**")
detail = pp.detail_table(df, row_key)
if detail.empty:
    st.caption("Bu oyuncu için FotMob ayrıntısı yok.")
else:
    st.dataframe(
        detail[["Label", "Total", "Per90", "Percentile", "Direction"]].rename(columns={
            "Label": "Metrik", "Total": "Sezon toplamı", "Per90": "90 dk başına", "Percentile": "Yüzdelik",
            "Direction": "Nasıl okunur"}),
        hide_index=True, width="stretch", key="profile_detail",
        column_config={
            "90 dk başına": st.column_config.NumberColumn(format="%.2f"),
            "Yüzdelik": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%d",
                help="Rolündeki oyuncular içinde, 90 dakika başına. Az olan iyi metriklerde ters çevrilir.")},
    )
    _few = "" if detail["Metric"].isin(["FM_Tackles", "FM_High_Claims"]).any() else (
        " Müdahale, uzaklaştırma gibi sayıları FotMob yalnızca takımının maçlarının yaklaşık yarısında "
        "oynayanlar için verir; bu oyuncu o sınırın altında.")
    st.caption("Kaynak: FotMob. OptiScout skoruna girmez. \"Takıma bağlı\" olanlar iyi ya da kötü diye "
               "okunmamalı: çok savunma yapan takımın stoperi daha çok uzaklaştırır, çok pozisyona giren "
               "forvet daha çok kaçırır." + _few)

_pages = pp.load_pages()
_pt = pp.page_table(df, row_key, _pages)
if not _pt.empty:
    st.markdown(f"**🔬 Ek ayrıntılar** ({info['league']} oyuncularıyla kıyas)")
    st.dataframe(
        _pt[["Label", "Total", "Per90", "Percentile", "Direction"]].rename(columns={
            "Label": "Metrik", "Total": "Sezon toplamı", "Per90": "90 dk başına", "Percentile": "Yüzdelik",
            "Direction": "Nasıl okunur"}),
        hide_index=True, width="stretch", key="profile_pages",
        column_config={
            "Sezon toplamı": st.column_config.NumberColumn(format="%.1f"),
            "90 dk başına": st.column_config.NumberColumn(format="%.2f"),
            "Yüzdelik": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%d",
                help="Aynı ligde aynı roldeki oyuncular içinde. Az olan iyi metriklerde ters çevrilir.")},
    )
    _me = _pages[_pages["Row_Key"] == row_key].iloc[0]
    _goals = pp.goal_breakdown(row_key, _pages)
    if _goals:
        st.markdown(f"⚽ {_goals}")
    _cp = _me.get("FP_Cross_Pct")
    st.caption((f"Orta isabeti %{_cp:.0f}. " if pd.notna(_cp) else "")
               + f"Kaynak: FotMob oyuncu sayfası, {pd.Timestamp(_me['Date']):%d.%m.%Y}. Skora girmez; "
                 "haftalık güncellemeyle yenilenmez.")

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
