"""Oyuncu Profili sayfası: radar, güçlü ve zayıf yönler, rolündeki sıralama, benzer oyuncular."""
from ui import page_setup

globals().update(page_setup())

import headtohead as h2h  # noqa: E402
from data_processor import load_data_versions  # noqa: E402
import player_profile as pp  # noqa: E402
import scout_report  # noqa: E402
import watchlist as wlm  # noqa: E402

st.subheader(T("👤 Oyuncu Profili"))

# Seçilebilecek oyuncular: seçili liglerdeki güncel kulüp satırları, skora göre
pool = filtered_df
if "Is_Current_Club" in pool.columns:
    pool = pool[pool["Is_Current_Club"]]
pool = pool.sort_values("OptiScout_Score", ascending=False)
labels = dict(zip(pool["Row_Key"], pool["Player"] + " · " + pool["Squad"] + " (" + pool["League"] + ")"))
keys = list(labels)
if not keys:
    st.info(T("Seçili liglerde oyuncu yok."))
    st.stop()

wanted = st.session_state.get("profile_key")
if wanted not in labels:
    wanted = keys[0]
row_key = st.selectbox(
    T("Oyuncu"), keys, index=keys.index(wanted), format_func=lambda k: labels[k], key="profile_select",
    help=T("Yazarak arayabilirsin. Diğer sayfalardaki tablolarda bir oyuncunun satırına tıklayınca da bu sayfa "
           "açılır."),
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
    sub.append(T("{age} yaş", age=info['age']))
if isinstance(info["foot"], str):
    sub.append({"right": T("sağ ayaklı"), "left": T("sol ayaklı"), "both": T("iki ayaklı")}.get(info["foot"], info["foot"]))
if pd.notna(info["height"]):
    sub.append(f"{info['height'] / 100:.2f} m")
st.caption(" · ".join(str(x) for x in sub if x))

_wl = st.session_state.setdefault("watchlist", {})
_in_wl = row_key in _wl
w1, w2 = st.columns([1, 4])
if w1.button(T("★ Listeden çıkar") if _in_wl else T("⭐ İzleme listesine ekle"), key="wl_toggle"):
    st.session_state["watchlist"] = (wlm.remove(_wl, row_key) if _in_wl
                                     else wlm.add(_wl, row_key, info["name"], info["club"]))
    st.rerun()
if _in_wl:
    _note = w2.text_input(T("Scout notu"), value=_wl[row_key].get("note", ""), key=f"wl_note_{row_key}",
                          placeholder=T("ör. sol ayağı çok iyi, hava toplarında zayıf"),
                          label_visibility="collapsed")
    if _note != _wl[row_key].get("note", ""):
        _wl[row_key]["note"] = _note

m1, m2, m3, m4 = st.columns(4)
m1.metric("OptiScout", f"{info['score']:.1f}" if pd.notna(info["score"]) else "—",
          help=T("Rolündeki oyuncularla kıyaslanan bu sezonun form skoru (0-100)."))
conf = info["confidence"]
m2.metric(T("Dakika"), thousands(info["minutes"]) if info["minutes"] is not None else "—",
          delta=T("güven %{conf:.0f}", conf=conf) if pd.notna(conf) else None, delta_color="off",
          help=T("Güven: az dakikada skor liginin ortalamasına doğru çekilir; ~10 tam maçtan sonra %100."))
m3.metric(T("Piyasa Değeri"), fmt_value(info["value_eur"] / 1e6) if pd.notna(info["value_eur"]) else "—")
m4.metric(T("Sözleşme"), info["contract"] if isinstance(info["contract"], str) else "—",
          delta=info["contract_expiry"] if isinstance(info["contract_expiry"], str) else None, delta_color="off")

# ---- Radar + güçlü/zayıf yönler
c_radar, c_text = st.columns([3, 2])
with c_radar:
    radar = table.dropna(subset=["Percentile"]).drop_duplicates("Label")
    if len(radar) >= 3:
        # Uzun eksen adları kısaltılır (grafiğin kenarından taşmasın)
        short = {T("Rakip ceza sahasında topla buluşma /90"): T("Ceza sahası teması /90"),
                 T("Penaltısız gol + asist /90"): T("PS'siz G+A /90"), T("Top kapma + pas arası /90"): T("Top kapma+araya /90"),
                 T("Son 1/3'te isabetli pas /90"): T("Son 1/3 pas /90")}
        names = [short.get(x, x) for x in radar["Label"]]
        theta = names + [names[0]]
        r = radar["Percentile"].tolist() + [radar["Percentile"].iloc[0]]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[50] * len(theta), theta=theta, mode="lines", name=T("Rol ortalaması"),
                                      line=dict(color="#9ca3af", dash="dot")))
        fig.add_trace(go.Scatterpolar(r=r, theta=theta, fill="toself", name=info["name"],
                                      line=dict(color="#22c55e"), fillcolor="rgba(34,197,94,0.25)",
                                      hovertemplate=T("%{theta}: %{r:.0f}. yüzdelik<extra></extra>")))
        fig.update_layout(template="plotly_dark", height=470, margin=dict(l=60, r=60, t=40, b=30),
                          polar=dict(radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75, 100])),
                          legend=dict(orientation="h", y=-0.08),
                          title=T("Rolündeki oyunculara göre yüzdelik ({role})", role=info['role']))
        st.plotly_chart(fig, key="profile_radar")
    else:
        st.info(T("Radar için yeterli veri yok."))
with c_text:
    st.markdown(T("**💪 Güçlü yönler**"))
    if strong.empty:
        st.caption(T("Rolünde üst %30'a giren bir metriği yok."))
    for _, s in strong.iterrows():
        st.markdown(f"- **{s['Label']}** ({s['Value_Text']}) · {pp.describe(s['Percentile'])}")
    st.markdown(T("**🔧 Gelişim alanları**"))
    if weak.empty:
        st.caption(T("Rolünde alt %35'te kalan bir metriği yok."))
    for _, w in weak.iterrows():
        st.markdown(f"- **{w['Label']}** ({w['Value_Text']}) · {pp.describe(w['Percentile'])}")
    st.caption(T("Kıyas: {role} rolündeki, süre filtresini (≥ {min_mins} dk) geçen oyuncular. FotMob/Sofascore "
                 "verisi olmayan metrikler gösterilmez.",
                 role=info['role'], min_mins=min_mins))

# ---- Oyun tarzı
_styles = row.get("Play_Style_Scores")
if isinstance(_styles, dict):
    st.markdown(T("**🎭 Oyun tarzı: {play_style_label}**", play_style_label=T_any(row['Play_Style_Label'])))
    _names, _vals = [T(s) for s in _styles][::-1], list(_styles.values())[::-1]
    fig_style = go.Figure(go.Bar(
        x=_vals, y=_names, orientation="h", marker_color=["#22c55e" if v > 0 else "#6b7280" for v in _vals],
        hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    fig_style.update_layout(template="plotly_dark", height=70 + 34 * len(_names), margin=dict(l=10, r=10, t=10, b=30),
                            xaxis=dict(title=T("Rolündeki ortalamaya göre"), range=[-3, 3], zeroline=True))
    st.plotly_chart(fig_style, key="profile_play_style")
    st.caption(T("Oyuncunun ne kadar iyi olduğunu değil, rolündekilere göre neyi daha çok yaptığını gösterir; skora "
                 "girmez. Puanı birbirine yakın iki tarz birlikte yazılır, hiçbiri öne çıkmıyorsa \"Çok yönlü\" denir."))
elif row["Score_Group"] in tactical_role.STYLES:
    st.caption(T("🎭 Oyun tarzı: en az {min_minutes} dakika ve FotMob/Sofascore verisi gerektiği için belirlenemedi.",
                 min_minutes=tactical_role.MIN_MINUTES))

# ---- Değer tahmini + form geçmişi
c_val, c_form = st.columns(2)
with c_val:
    st.markdown(T("**💶 Değer tahmini**"))
    pred = None
    if has_values:
        _vm = cached_value_model(data_key)
        _p = _vm.predictions
        _p = _p[_p["Row_Key"] == row_key] if "Row_Key" in _p.columns else _p.iloc[0:0]
        pred = _p.iloc[0] if len(_p) else None
    if pred is None:
        st.caption(T("Piyasa değeri bilinmediği için model tahmini yok."))
    else:
        _ratio = pred["Value_Ratio"]
        _verdict, _color = pp.value_verdict(_ratio)
        v1, v2, v3 = st.columns(3)
        v1.metric(T("Piyasa değeri"), fmt_value(pred["Market_Value_EUR"] / 1e6))
        v2.metric(T("Performans değeri"), fmt_value(pred["Pred_Value_EUR"] / 1e6),
                  help=T("Bu sezonun performansı, yaş, lig, rol ve sözleşme süresinden; kulübü bilmeden."))
        v3.metric(T("Fırsat katsayısı"), f"{_ratio:.2f}×",
                  help=T("Performans değeri / piyasa değeri. 1,5 ve üstü: performansına göre ucuz; 0,67 ve altı: "
                         "pahalı."))
        st.markdown(f":{_color}[**{_verdict}**]")
        _g = cached_growth(data_key)
        _g = _g[_g["Row_Key"] == row_key]
        if len(_g):
            st.markdown(T("📈 Bir yıl içinde değerinin en az %25 **artma olasılığı %{v:.0f}**, düşme olasılığı "
                          "%{v2:.0f}",
                          v=_g['P_Up'].iloc[0], v2=_g['P_Down'].iloc[0]),
                        help=T("Geçmiş yıllarda benzer durumdaki oyuncuların (yaş, değer, mevki, oynama payı, "
                               "gol+asist, takım) oranı. Genel ortalama: artma %27, düşme %32. Ayrıntı: Piyasa "
                               "Fırsatları sayfası."))
        _mt = _vm.metrics
        if pd.notna(pred.get("Pred_Club_EUR")):
            _club_eff = pred["Pred_Club_EUR"] / pred["Pred_Value_EUR"] - 1
            st.markdown(
                T("🏟️ Kulüp dahil tahmin: **{amount}** · kulüp etkisi **{club_eff:+.0%}**",
                  amount=fmt_value(pred['Pred_Club_EUR'] / 1e6), club_eff=_club_eff),
                help=T("Takım arkadaşlarının değeri de bilinince yapılan, piyasaya daha yakın tahmin (ortanca hata "
                       "%{v:.0f}). Performans değeriyle farkı, kulübün ve itibarın fiyata etkisidir: büyük kulüpte "
                       "artı, küçük kulüpte eksi. Fırsat aramada kulübü bilmeyen performans değeri kullanılır.",
                       v=_mt.get('median_pct_error_with_club', float('nan')) * 100))
        if pd.notna(pred.get("P1_Min")):
            _season = (load_data_versions().get("prev_seasons") or {}).get("season", T("geçen sezon"))
            _ga = pred.get("P1_GA90")
            _parts = [T("{v} lig dakikası", v=int(pred['P1_Min']))]
            if pd.notna(_ga):
                _parts.append(T("{ga:.2f} gol+asist/90", ga=_ga))
            if pred.get("NT_Min", 0) > 0:
                _parts.append(T("milli takım turnuvalarında {v} dk", v=int(pred['NT_Min'])))
            st.caption(f"📅 {_season}: " + ", ".join(_parts) + T(". Modele girdi olarak verildi."))
        _err = _mt.get("median_pct_error")
        st.caption(
            T("Tahminler oyuncunun kendi değeri görülmeden yapıldı (çapraz doğrulama).")
            + (T(" Performans değerinin ortanca hatası %{v:.0f}: kesin değil, bir yön gösterir.", v=_err * 100) if _err else "")
            + T(" Sakatlık geçmişi, potansiyel ve kulübün itibarı modelde yok.")
        )
with c_form:
    st.markdown(T("**📈 Form geçmişi**"))
    _hist = cached_history()
    _pid = row.get("Player_ID") if hasattr(row, "get") else None
    series = h2h.form_series(_hist, [_pid]) if (_pid is not None and not _hist.empty) else pd.DataFrame()
    fs = pp.form_summary(series)
    if fs["points"] < 2:
        st.caption(T("Bu oyuncu için henüz yeterli veri geçmişi yok (en az iki güncelleme gerekir)."))
    else:
        fig_h = go.Figure()
        fig_h.add_trace(go.Bar(x=series["Date"], y=series["Min"], name=T("Toplam dakika"), yaxis="y2",
                               marker_color="rgba(148,163,184,0.25)",
                               hovertemplate=T("%{x|%d.%m}: %{y} dk<extra></extra>")))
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
            yaxis2=dict(overlaying="y", side="right", showgrid=False, title=T("Dakika"), rangemode="tozero"),
        )
        st.plotly_chart(fig_h, key="profile_form_history")
        _arrow = "▲" if fs["change"] > 0 else ("▼" if fs["change"] < 0 else "→")
        st.caption(
            T("{first_date:%d.%m} → {last_date:%d.%m}: {first_score:.1f} → {last_score:.1f} ({arrow} {change:+.1f}), "
              "bu sürede +{added_minutes} dk. ",
              first_date=fs['first_date'], last_date=fs['last_date'], first_score=fs['first_score'],
              last_score=fs['last_score'], arrow=_arrow, change=fs['change'], added_minutes=fs['added_minutes'])
            + (T("Dakika eklenmeden değişen skor, rolündeki diğer oyuncuların oynamasından kaynaklanır.")
               if fs["added_minutes"] < 90 else "")
            + T(" Tarihler kıyaslanabilsin diye yalnızca FBref metrikleriyle hesaplanır; güncel skordan birkaç puan, "
                "bazı oyuncularda daha fazla farklı olabilir; değişimin yönüne bakın.")
        )

# ---- FotMob ayrıntıları (skora girmez)
st.markdown(T("**🔎 Ayrıntılı metrikler**"))
detail = pp.detail_table(df, row_key)
if detail.empty:
    st.caption(T("Bu oyuncu için FotMob ayrıntısı yok."))
else:
    st.dataframe(
        detail[["Label", "Total", "Per90", "Percentile", "Direction"]].rename(columns={
            "Label": T("Metrik"), "Total": T("Sezon toplamı"), "Per90": T("90 dk başına"), "Percentile": T("Yüzdelik"),
            "Direction": T("Nasıl okunur")}),
        hide_index=True, width="stretch", key="profile_detail",
        column_config={
            T("90 dk başına"): st.column_config.NumberColumn(format="%.2f"),
            T("Yüzdelik"): st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%d",
                help=T("Rolündeki oyuncular içinde, 90 dakika başına. Az olan iyi metriklerde ters çevrilir."))},
    )
    _few = "" if detail["Metric"].isin(["FM_Tackles", "FM_High_Claims"]).any() else (
        T(" Müdahale, uzaklaştırma gibi sayıları FotMob yalnızca takımının maçlarının yaklaşık yarısında oynayanlar "
          "için verir; bu oyuncu o sınırın altında."))
    st.caption(T("Kaynak: FotMob. OptiScout skoruna girmez. \"Takıma bağlı\" olanlar iyi ya da kötü diye okunmamalı: "
                 "çok savunma yapan takımın stoperi daha çok uzaklaştırır, çok pozisyona giren forvet daha çok "
                 "kaçırır.") + _few)

_pages = pp.load_pages()
_pt = pp.page_table(df, row_key, _pages)
if not _pt.empty:
    st.markdown(T("**🔬 Ek ayrıntılar** ({league} oyuncularıyla kıyas)", league=info['league']))
    st.dataframe(
        _pt[["Label", "Total", "Per90", "Percentile", "Direction"]].rename(columns={
            "Label": T("Metrik"), "Total": T("Sezon toplamı"), "Per90": T("90 dk başına"), "Percentile": T("Yüzdelik"),
            "Direction": T("Nasıl okunur")}),
        hide_index=True, width="stretch", key="profile_pages",
        column_config={
            T("Sezon toplamı"): st.column_config.NumberColumn(format="%.1f"),
            T("90 dk başına"): st.column_config.NumberColumn(format="%.2f"),
            T("Yüzdelik"): st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%d",
                help=T("Aynı ligde aynı roldeki oyuncular içinde. Az olan iyi metriklerde ters çevrilir."))},
    )
    _me = _pages[_pages["Row_Key"] == row_key].iloc[0]
    _goals = pp.goal_breakdown(row_key, _pages)
    if _goals:
        st.markdown(f"⚽ {_goals}")
    _cp = _me.get("FP_Cross_Pct")
    st.caption((T("Orta isabeti %{cp:.0f}. ", cp=_cp) if pd.notna(_cp) else "")
               + T("Kaynak: FotMob oyuncu sayfası, {v:%d.%m.%Y}. Skora girmez; haftalık güncellemeyle yenilenmez.",
                   v=pd.Timestamp(_me['Date'])))

with st.expander(T("📋 Bütün metrikler")):
    st.dataframe(
        table[["Group", "Label", "Value_Text", "Percentile", "Peers"]].assign(
            Group=table["Group"].map(T)).rename(columns={
            "Group": T("Tür"), "Label": T("Metrik"), "Value_Text": T("Değer"), "Percentile": T("Yüzdelik"),
            "Peers": T("Kıyaslanan oyuncu")}),
        hide_index=True, width="stretch",
        column_config={T("Yüzdelik"): st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d")},
    )

# ---- Benzer oyuncular
st.markdown(T("**🔁 Benzer oyuncular** (aynı rol, stil + seviye benzerliği)"))
try:
    similar = cached_similar_players(data_key, row_key, 5, 40, tuple(selected_leagues), team_style_weight)
except ValueError:
    similar = None
if similar is None or similar.empty:
    st.caption(T("Benzer oyuncu bulunamadı."))
else:
    player_table(
        similar[["Player", "Squad", "League", "Age", "Similarity_Score", "OptiScout_Score"]
                + (["Market_Value_M"] if has_values else [])],
        similar["Row_Key"], key="tbl_profile_similar", hide_index=True,
    )

# ---- Scout raporu (tek sayfa PNG / PDF)
st.markdown("---")
_v = load_data_versions()
_footer = (T("Veri: FBref (Big-5 ") + _v.get("big5_updated", "—") + T(
    "), Transfermarkt, FotMob, Sofascore · Kıyas: {role} rolü, ≥ {min_mins} dk · OptiScout · {v:%d.%m.%Y}",
    role=info['role'], min_mins=min_mins, v=pd.Timestamp.today()))


@st.cache_data(max_entries=32, show_spinner="Scout raporu hazırlanıyor...")
def _report(cache_key, footer):  # cache_key: oyuncu + ayarlar (rapor girdileri bunlardan türer)
    return scout_report.render_scout_report(info, table, similar, footer, SUB_POSITION_TR)


_png, _pdf = _report((data_key, row_key, tuple(selected_leagues), team_style_weight, get_language()), _footer)
_fname = "scout_" + "".join(ch if ch.isalnum() else "_" for ch in str(info["name"])).strip("_").lower()
d1, d2, _ = st.columns([1, 1, 3])
d1.download_button(T("📄 Scout raporu (PDF)"), _pdf, file_name=f"{_fname}.pdf", mime="application/pdf",
                   key="dl_report_pdf")
d2.download_button(T("🖼️ Scout raporu (PNG)"), _png, file_name=f"{_fname}.png", mime="image/png",
                   key="dl_report_png")
with st.expander(T("Rapor önizlemesi")):
    st.image(_png, width=520)
