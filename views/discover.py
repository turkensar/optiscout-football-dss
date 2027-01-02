"""Oyuncu Keşfi sayfası (eski 1. sekme)."""
from ui import page_setup

globals().update(page_setup())

col1, col2, col3 = st.columns(3)
with col1:
    role_options = ["ALL"] + [g for g in ROLE_GROUP_LABELS if g in set(df["Score_Group"])]
    pos_filter = st.selectbox(
        T("Rol Seçin"),
        role_options, key="disc_pos_filter",
        format_func=lambda g: T("Tümü") if g == "ALL" else ROLE_GROUP_LABELS[g],
        help=T("Skorlar rol grubu içinde hesaplanır: bekler beklerle, kanatlar kanatlarla kıyaslanır."),
    )
with col2:
    max_age_tab1 = st.slider(T("Maksimum Yaş"), 16, 40, 25, key="age_t1")
with col3:
    # Alt skorlar rol içinde hesaplandığı için yalnızca tek bir rol seçiliyken
    # anlamlıdır; "Tümü" görünümünde genel skor ve ham per-90 değerler sunulur.
    raw_metrics = ["Gls_p90", "Ast_p90", "xG_p90", "xA_p90", "Chances_p90", "Box_Touches_p90",
                   "Line_Breaking_p90", "Recoveries_p90", "Poss_Won_Att3rd_p90", "GA_non_pk_p90",
                   "Def_Actions_p90", "Duels_Won_p90", "Aerials_Won_p90", "Final_Third_Passes_p90",
                   "Poss_Lost_p90"]
    if pos_filter == "GK":
        raw_metrics = ["Goals_Prevented_p90", "Saves_p90"]
    sort_options = (
        ["OptiScout_Score"]
        + applicable_sub_scores(pos_filter)
        + raw_metrics
    )
    sort_metric = st.selectbox(
        T("Sıralama Ölçütü"),
        sort_options, key="disc_sort_metric",
        format_func=lambda c: COLUMN_LABELS.get(c, c),
        help=T("Hücum/Yaratıcılık/Savunma gibi alt skorlar rol içinde hesaplanır; roller arası karşılaştırılamadığı "
               "için yalnızca bir rol seçiliyken listelenir."),
    )

view_df = filtered_df[filtered_df["Age"] <= max_age_tab1].copy()
if pos_filter != "ALL":
    view_df = view_df[view_df["Score_Group"] == pos_filter]

if pos_filter in tactical_role.STYLES:
    style_filter = st.multiselect(
        T("Oyun tarzı"), list(tactical_role.STYLES[pos_filter]) + [tactical_role.ALL_ROUND],
        format_func=T,
        placeholder=T("Hepsi"), key=f"disc_style_{pos_filter}",
        help=T("Oyuncunun rolündekilere göre neyi öne çıkardığı; ne kadar iyi olduğu değil. İkinci tarzı uyanlar da "
               "gelir."),
    )
    if style_filter:
        view_df = view_df[view_df["Play_Style"].isin(style_filter) | view_df["Play_Style_2"].isin(style_filter)]
        if view_df.empty:
            st.info(T("Bu tarzda oyuncu yok. Yaş sınırını yükselt ya da başka tarz seç."))
            st.stop()

view_df = view_df.sort_values(by=sort_metric, ascending=False, na_position="last")

role_title = T("Tümü") if pos_filter == "ALL" else ROLE_GROUP_LABELS[pos_filter]
st.subheader(T("🏆 En Yüksek Performanslı Oyuncular ({role_title} | Yaş <= {max_age_tab1})",
               role_title=role_title, max_age_tab1=max_age_tab1))
display_cols = [
    "Player", "Squad", "League", "Score_Group", "TM_Sub_Position", "Play_Style_Label", "Age", "Min",
    "Gls", "Ast", "xG_p90", "xA_p90", "Def_Actions_p90", "OptiScout_Score", "Score_Confidence"
] + (["Market_Value_M"] if has_values else [])
player_table(view_df[[c for c in display_cols if c in view_df.columns]].head(25),
             view_df["Row_Key"].head(25), key="tbl_discover", hide_index=True)
st.caption(T("👤 Oyuncu profilini açmak için satırın solundaki kutuya tıkla."))
st.caption(T("Güven: az dakika oynayan oyuncunun skoru liginin ortalamasına doğru çekilir; ~10 tam maçtan (900 dk) "
             "sonra %100 olur. Örn. 4 maçta parlayan bir forvet, 15 maçtır aynı seviyede oynayanın önüne geçmez."))

st.markdown("---")
st.subheader(T("🎯 Dört Kadran Performans Haritası (Outlier Tespiti)"))
c_x, c_y = st.columns(2)
with c_x:
    x_axis_col = st.selectbox(
        T("X Ekseni"), ["Sh/90", "xG_p90", "Gls_p90", "Ast_p90", "xA_p90", "Chances_p90", "Line_Breaking_p90",
                     "Crs_p90", "TklW_p90", "Recoveries_p90", "Final_Third_Passes_p90"], key="disc_x_axis_col", index=0,
        format_func=lambda c: AXIS_LABELS.get(c, c),
    )
with c_y:
    y_axis_col = st.selectbox(
        T("Y Ekseni"), ["Gls_p90", "xG_p90", "SoT/90", "Box_Touches_p90", "GA_non_pk_p90", "xA_p90",
                     "Int_p90", "Def_Actions_p90", "Poss_Won_Att3rd_p90", "Duels_Won_p90", "Aerials_Won_p90"], key="disc_y_axis_col", index=0,
        format_func=lambda c: AXIS_LABELS.get(c, c),
    )

# Okunabilirlik: yalnızca en yüksek skorlu oyuncuların adı yazılır, diğerleri fareyle görülür
plot_df = view_df.head(150).copy()
plot_df[T("Rol")] = plot_df["Score_Group"].map(lambda g: ROLE_GROUP_LABELS.get(g, g))
x_label, y_label = AXIS_LABELS.get(x_axis_col, x_axis_col), AXIS_LABELS.get(y_axis_col, y_axis_col)

fig_scatter = px.scatter(
    plot_df,
    x=x_axis_col,
    y=y_axis_col,
    color=T("Rol"),
    size="OptiScout_Score",
    hover_name="Player",
    hover_data={"Squad": True, "League": True, "Age": True, "Min": True,
                "OptiScout_Score": True, T("Rol"): False},
    labels={x_axis_col: x_label, y_axis_col: y_label, **COLUMN_LABELS},
    template="plotly_dark",
    height=550,
    title=T("{x_label} vs {y_label} · ilk {n} oyuncu (en iyilerin adı gösteriliyor)",
            x_label=x_label, y_label=y_label, n=len(plot_df)),
)
_add_point_labels(fig_scatter, plot_df.sort_values("OptiScout_Score", ascending=False).dropna(
    subset=[x_axis_col, y_axis_col]), x_axis_col, y_axis_col, "Player")
fig_scatter.add_vline(x=view_df[x_axis_col].median(), line_dash="dash", line_color="gray")
fig_scatter.add_hline(y=view_df[y_axis_col].median(), line_dash="dash", line_color="gray")
st.plotly_chart(fig_scatter)

_hist = cached_history()
_movers = h2h.form_movers(_hist, leagues=selected_leagues)
if not _movers.empty:
    _d0, _d1 = _movers["From"].iloc[0], _movers["To"].iloc[0]
    with st.expander(T("📈 Formu yükselenler ve düşenler ({d0:%d.%m} → {d1:%d.%m})", d0=_d0, d1=_d1)):
        st.caption(
            T("Son iki veri güncellemesi arasında OptiScout skoru en çok değişen oyuncular. Yalnızca bu arada en az "
              "90 dakika oynamış ve toplamda en az 450 dakikası olanlar listelenir. Skorlar form geçmişinden "
              "(`data/history/`) gelir ve sabit ayarlarla hesaplanır; yukarıdaki filtrelerden etkilenmez. Tarihler "
              "kıyaslanabilsin diye yalnızca FBref metrikleri kullanılır; bu yüzden güncel OptiScout skorundan "
              "birkaç puan ya da daha fazla farklı olabilir.")
        )
        _cols = ["Player", "Squad", "League", "Score_Group", "OptiScout_Score_prev", "OptiScout_Score", "Change"]
        _ren = {"OptiScout_Score_prev": T("Önceki"), "OptiScout_Score": T("Şimdi"), "Change": T("Değişim")}
        _cfg = {c: st.column_config.NumberColumn(format="%.1f") for c in [T("Önceki"), T("Şimdi")]}
        _cfg[T("Değişim")] = st.column_config.NumberColumn(format="%+.1f")
        mu, md = st.columns(2)
        with mu:
            st.markdown(T("**🔺 Yükselenler**"))
            show_table(_movers.head(10)[_cols].rename(columns=_ren), column_config=_cfg)
        with md:
            st.markdown(T("**🔻 Düşenler**"))
            show_table(_movers.tail(10).iloc[::-1][_cols].rename(columns=_ren), column_config=_cfg)
