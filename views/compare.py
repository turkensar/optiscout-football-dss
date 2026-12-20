"""Karşılaştır sayfası (eski 6. sekme)."""
from ui import page_setup

globals().update(page_setup())

st.subheader("⚔️ Kafa Kafaya: Mevkidaş Eşleşmeler ve Oyuncu Karşılaştırması")
st.markdown(
    "İki takımın kendi kadrolarıyla kurabilecekleri en iyi 11'leri mevki mevki eşleştirin ya da iki "
    "oyuncuyu skor, alt skor ve rolüne uygun istatistiklerle karşılaştırın. Sonucu sosyal medyada "
    "paylaşılabilir bir PNG kartı olarak indirebilirsiniz."
)
_v = load_data_versions()
_sl = _v.get("leagues", {}).get("super_lig")
card_footer = ("Veri: FBref · Big-5 " + _v.get("big5_updated", "—")
               + (f", Süper Lig {_sl}" if _sl else "") + " · OptiScout form skoru: rol içi 0–100")

h2h_mode = st.radio("Karşılaştırma", ["Takım vs takım", "Oyuncu vs oyuncu"], horizontal=True, key="h2h_mode")

if h2h_mode == "Takım vs takım":
    clubs = sorted(filtered_df["Squad"].unique())
    def _idx(name, fallback):
        return clubs.index(name) if name in clubs else min(fallback, len(clubs) - 1)
    t1, t2, t3 = st.columns([2, 2, 1])
    club_a = t1.selectbox("Takım A", clubs, index=_idx("Galatasaray", 0), key="h2h_club_a")
    club_b = t2.selectbox("Takım B", clubs, index=_idx("Fenerbahçe", 1), key="h2h_club_b")
    h2h_formation = t3.selectbox("Diziliş", list(SquadOptimizer.FORMATIONS), key="h2h_formation")
    if club_a == club_b:
        st.info("İki farklı takım seçin.")
    else:
        xa = cached_club_xi(data_key, score_mix, club_a, h2h_formation)
        xb = cached_club_xi(data_key, score_mix, club_b, h2h_formation)
        if xa["status"] != "Optimal" or xb["status"] != "Optimal":
            st.warning("Takımlardan biri için 11 kurulamadı. Kenar çubuğundaki minimum süre filtresini düşürün.")
        else:
            m = h2h.team_matchups(xa["squad"], xb["squad"])
            sm = h2h.matchup_summary(m)
            k1, k2, k3 = st.columns(3)
            k1.metric(f"{club_a} kazandığı eşleşme", sm["a_wins"])
            k2.metric(f"{club_b} kazandığı eşleşme", sm["b_wins"])
            k3.metric("Ortalama skor farkı", f"{sm['b_avg'] - sm['a_avg']:+.1f}",
                      help=f"{club_b} ortalaması − {club_a} ortalaması (rol uyumlu skor).")
            big = sm["biggest"]
            if big is not None:
                winner = big["B_Player"] if big["Diff"] > 0 else big["A_Player"]
                st.caption(f"En büyük fark {big['Role_TR'].lower()} mevkisinde: **{winner}** "
                           f"({abs(big['Diff']):.1f} puan).")
            view = m.rename(columns={"Role_TR": "Mevki", "A_Player": f"{club_a}", "A_Score": "Skor A",
                                     "B_Score": "Skor B", "B_Player": f"{club_b}"})
            view["Üstün"] = np.where(m["Winner"] == "A", club_a, np.where(m["Winner"] == "B", club_b, "Berabere"))
            show_table(view[["Mevki", f"{club_a}", "Skor A", "Skor B", f"{club_b}", "Üstün"]],
                       column_config={"Skor A": st.column_config.NumberColumn(format="%.1f"),
                                      "Skor B": st.column_config.NumberColumn(format="%.1f")})
            st.caption(
                "Her takımın 11'i, kendi kadrosundan karar skoruyla (kenar çubuğundaki form ve hoca tercihi "
                "ağırlıkları) MILP ile kurulur; aynı mevkideki oyuncular en iyiden en iyiye eşlenir. "
                "Skor, rol uyumlu OptiScout/karar skorudur; maçtaki gerçek dizilişler farklı olabilir."
            )
            png = h2h.render_team_card(club_a, club_b, m, card_footer)
            p1, p2 = st.columns([1, 2])
            with p1:
                st.image(png, caption="Kart önizleme")
            with p2:
                st.download_button("📥 Paylaşılabilir kartı indir (PNG, 1080×1350)", png,
                                   file_name=f"optiscout_{club_a}_{club_b}.png".replace(" ", "_"),
                                   mime="image/png")
else:
    dec_df = cached_decision_df(data_key, score_mix)
    pool = dec_df[dec_df["League"].isin(selected_leagues)].sort_values("OptiScout_Score", ascending=False)
    pool = pool.drop_duplicates("Player_ID")
    labels = dict(zip(pool["Player_ID"], pool["Player"] + " (" + pool["Squad"] + ")"))
    ids = list(labels)
    def _pidx(name, fallback):
        hit = pool.index[pool["Player"] == name]
        return ids.index(pool.loc[hit[0], "Player_ID"]) if len(hit) else min(fallback, len(ids) - 1)
    q1, q2 = st.columns(2)
    pa = q1.selectbox("Oyuncu A", ids, index=_pidx("Victor Osimhen", 0), format_func=lambda p: labels[p],
                      key="h2h_player_a")
    pb = q2.selectbox("Oyuncu B", ids, index=_pidx("Kerem Aktürkoğlu", 1), format_func=lambda p: labels[p],
                      key="h2h_player_b")
    if pa == pb:
        st.info("İki farklı oyuncu seçin.")
    else:
        comp = h2h.player_comparison(dec_df, pa, pb)
        ra = pool[pool["Player_ID"] == pa].iloc[0]
        rb = pool[pool["Player_ID"] == pb].iloc[0]
        if ra["Score_Group"] != rb["Score_Group"]:
            st.caption(
                f"Farklı roller ({ROLE_GROUP_LABELS.get(ra['Score_Group'], ra['Score_Group'])} ve "
                f"{ROLE_GROUP_LABELS.get(rb['Score_Group'], rb['Score_Group'])}): skorlar her oyuncunun kendi "
                "rolündeki sırasıdır, bu yüzden 'rolünde ne kadar iyi' sorusunu kıyaslar."
            )
        name_a, name_b = ra["Player"], rb["Player"]
        view = comp.rename(columns={"Group": "Tür", "Label": "Ölçüt", "A_Text": name_a, "B_Text": name_b})
        view["Üstün"] = np.where(comp["Winner"] == "A", name_a, np.where(comp["Winner"] == "B", name_b, "—"))
        st.dataframe(view[["Tür", "Ölçüt", name_a, name_b, "Üstün"]], hide_index=True, width="stretch")

        fs = h2h.form_series(cached_history(), [pa, pb])
        if not fs.empty and fs["Date"].nunique() >= 2:
            fig_form = px.line(fs, x="Date", y="OptiScout_Score", color="Player", markers=True,
                               template="plotly_dark", height=340,
                               labels={"Date": "Veri tarihi", "OptiScout_Score": "OptiScout", "Player": "Oyuncu"},
                               title="Form geçmişi (her veri güncellemesinde OptiScout skoru)")
            st.plotly_chart(fig_form)

        sub_a = f"{ra['Squad']} · {ROLE_GROUP_LABELS.get(ra['Score_Group'], ra['Score_Group'])}"
        sub_b = f"{rb['Squad']} · {ROLE_GROUP_LABELS.get(rb['Score_Group'], rb['Score_Group'])}"
        png = h2h.render_player_card(name_a, sub_a, name_b, sub_b, comp, card_footer)
        p1, p2 = st.columns([1, 2])
        with p1:
            st.image(png, caption="Kart önizleme")
        with p2:
            st.download_button("📥 Paylaşılabilir kartı indir (PNG, 1080×1350)", png,
                               file_name=f"optiscout_{name_a}_{name_b}.png".replace(" ", "_"),
                               mime="image/png")
