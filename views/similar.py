"""Benzer Oyuncular sayfası (eski 2. sekme)."""
from ui import page_setup

globals().update(page_setup())

st.subheader(T("🔍 Yıldız Oyuncu İkamesi & Genç Yetenek (Wonderkid) Keşfi"))

c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    # İsim benzersiz değil: aynı isimli farklı oyuncular ve iki kulüpte
    # görünen transfer oyuncuları var. Bu yüzden Row_Key ile seçiyoruz.
    key_to_label = dict(zip(df["Row_Key"], df["Label"]))
    key_list = sorted(key_to_label, key=lambda k: key_to_label[k])
    yamal_keys = [k for k in key_list if k.startswith("Lamine Yamal|")]
    default_idx = key_list.index(yamal_keys[0]) if yamal_keys else 0
    target_key = st.selectbox(
        T("Referans Alınacak Yıldız Oyuncu"),
        key_list, key="sim_target_key",
        index=default_idx,
        format_func=lambda k: key_to_label[k],
    )
with c2:
    sim_max_age = st.slider(T("Alternatif Oyuncu Maksimum Yaş"), 17, 38, 23, key="sim_max_age")
with c3:
    top_n_sim = st.slider(T("Listelenecek Oyuncu Sayısı"), 5, 20, 10, key="sim_top_n_sim")

ref_row = df[df["Row_Key"] == target_key].iloc[0]
_side = PlayerSimilarityEngine.SIDES.get(ref_row.get("TM_Sub_Position"))
_foot = ref_row.get("TM_Foot") if ref_row.get("TM_Foot") in ("left", "right") else None
_modes = {"prefer": T("Aynısı öne çıksın"), "only": T("Yalnızca aynısı"), "any": T("Fark etmez")}
side_mode = foot_mode = "any"
f1, f2 = st.columns(2)
if _side:
    with f1:
        side_mode = st.radio(T("Kanat yönü ({v})", v=FOOT_TR[_side].lower()), list(_modes), format_func=_modes.get,
                             horizontal=True, key="sim_side")
if _foot:
    _default = PlayerSimilarityEngine.default_foot_mode(ref_row.get("Score_Group"))
    with f2:
        foot_mode = st.radio(T("Baskın ayak ({v})", v=FOOT_TR[_foot].lower()), list(_modes), format_func=_modes.get,
                             index=list(_modes).index(_default), horizontal=True, key=f"sim_foot_{_default}")

_style = ref_row.get("Play_Style")
same_style = False
if isinstance(_style, str) and _style != tactical_role.ALL_ROUND:
    same_style = st.checkbox(T("Yalnızca aynı oyun tarzı ({style})", style=T(_style)), key="sim_play_style")

similar_df = cached_similar_players(
    data_key, target_key, top_n_sim, sim_max_age, tuple(selected_leagues), team_style_weight, side_mode, foot_mode,
    same_style,
)

st.info(
    T("**Referans Oyuncu:** {player} ({squad} - {league}) | **Rol:** {v} | **Oyun tarzı:** {play_style_label} | "
      "**Yaş:** {v2} | **OptiScout Skoru:** {optiscout_score}",
      player=ref_row['Player'], squad=ref_row['Squad'], league=ref_row['League'],
      v=ROLE_GROUP_LABELS.get(ref_row['Score_Group'], ref_row['Score_Group']),
      play_style_label=T_any(ref_row['Play_Style_Label']), v2=int(ref_row['Age']),
      optiscout_score=ref_row['OptiScout_Score'])
)

col_table, col_radar = st.columns([3, 2])
with col_table:
    sim_cols = [
        "Player", "Squad", "Age", "TM_Sub_Position", "TM_Foot", "Play_Style_Label", "Similarity_Score", "Style_Score", "Level_Score", "OptiScout_Score",
        "Gls_p90", "Ast_p90",
    ] + (["Team_Style_Fit"] if team_style_weight else []) + (["Market_Value_M"] if has_values else [])
    sim_view = similar_df[sim_cols].copy()
    sim_view["TM_Foot"] = sim_view["TM_Foot"].map(FOOT_TR).fillna("—")
    if "Team_Style_Fit" in sim_view:
        sim_view["Team_Style_Fit"] = (sim_view["Team_Style_Fit"] * 100).round(0)
    player_table(sim_view, similar_df["Row_Key"], key="tbl_similar", hide_index=True)
    st.caption(
        T("**Stil:** profilin yönü (kosinüs benzerliği; 100 aynı profil, 0 ilişkisiz, negatif zıt). **Seviye:** "
          "üretim hacminin yakınlığı (aynı yönde ama çok daha üretken bir yıldız düşük alır). **Benzerlik** = Stil × "
          "(0,65 + 0,35 × Seviye).")
        + (T(" Kanat yönü ve ayak benzerlik puanını değiştirmez; \"öne çıksın\" seçiliyken ters olan aday sıralamada "
             "%15 geriler.") if "prefer" in (side_mode, foot_mode) else "")
        + (T(" **Takım stili:** adayın takımının, {squad}'ın oyun stiline uyumu (0-100); sıralama benzerlik × takım "
             "stili çarpanıyla yapılır.",
             squad=ref_row['Squad']) if team_style_weight else "")
    )

with col_radar:
    if not similar_df.empty:
        compare_key = st.selectbox(
            T("Radar Grafiğinde Karşılaştırılacak Aday:"),
            similar_df["Row_Key"].tolist(), key="sim_compare_key",
            format_func=lambda k: key_to_label[k],
        )
        comp_row = similar_df[similar_df["Row_Key"] == compare_key].iloc[0]

        if ref_row["Score_Group"] == "GK":
            # Kaleci: alt metrikler rol içi metrik puanları (yüzdelik + z-skor karışımı)
            radar_cats = ["SavePct_score", "CSPct_score", "GA90_score", "GoalsPrev_score", "Discipline_Score", "OptiScout_Score"]
            radar_labels = [T("Kurtarış %"), T("Gol Yemeden %"), T("Az Gol Yeme"), T("Önlenen Gol"), T("Disiplin"), T("Genel Skor")]
            gk_pool = df[df["Score_Group"] == "GK"].set_index("Row_Key")
            ref_row, comp_row = ref_row.copy(), comp_row.copy()
            for src, dst, asc in [("SavePct_adj", "SavePct_score", True), ("CSPct_adj", "CSPct_score", True),
                                  ("GA90_adj", "GA90_score", False), ("Goals_Prevented_adj", "GoalsPrev_score", True)]:
                pct_rank = (gk_pool[src].rank(pct=True, ascending=asc) * 100).round(1)
                ref_row[dst] = pct_rank.get(ref_row["Row_Key"], 50.0)
                comp_row[dst] = pct_rank.get(comp_row["Row_Key"], 50.0)
            # Önlenen gol verisi olmayan liglerde (ör. Sırbistan) o eksen çizilmez
            keep = [i for i, c in enumerate(radar_cats) if ref_row[c] == ref_row[c] and comp_row[c] == comp_row[c]]
            radar_cats, radar_labels = [radar_cats[i] for i in keep], [radar_labels[i] for i in keep]
        else:
            radar_cats = ["Attacking_Score", "Creativity_Score", "Defensive_Score", "Discipline_Score", "OptiScout_Score"]
            radar_labels = [T("Hücum"), T("Yaratıcılık"), T("Savunma"), T("Disiplin"), T("Genel Skor")]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=[ref_row[c] for c in radar_cats],
            theta=radar_labels,
            fill="toself",
            name=ref_row["Player"]
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=[comp_row[c] for c in radar_cats],
            theta=radar_labels,
            fill="toself",
            name=T("{player} (Benzerlik: {similarity_score})",
                   player=comp_row['Player'], similarity_score=comp_row['Similarity_Score'])
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            template="plotly_dark",
            title=T("Profil Karşılaştırması (rol içi 0-100)"),
            legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5),
            margin=dict(l=60, r=60, t=60, b=40),
        )
        st.plotly_chart(fig_radar)
