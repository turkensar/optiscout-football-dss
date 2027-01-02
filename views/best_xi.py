"""En İyi 11 sayfası (eski 3. sekme)."""
from ui import page_setup

globals().update(page_setup())

st.subheader(T("🧠 Doğrusal Programlama (MILP) ile Kısıtlı Optimum İlk 11"))

o1, o2, o3 = st.columns(3)
with o1:
    formation = st.selectbox(T("Taktik Diziliş"), ["4-3-3", "4-2-3-1", "3-5-2", "3-4-3", "4-4-2"], key="xi_formation")
with o2:
    max_club = st.slider(T("Kulüp Başına Maksimum Oyuncu"), 1, 5, 2, key="xi_max_club")
with o3:
    max_avg_age = st.slider(T("Kadro Maksimum Yaş Ortalaması"), 20.0, 32.0, 26.5, 0.5, key="xi_max_avg_age")
o4, o5 = st.columns(2)
with o4:
    exclude_giants = st.checkbox(T("Dev Kulüpleri Dışla (Fırsat 11'i)"), key="xi_exclude_giants", value=False)
with o5:
    allow_oop = st.checkbox(
        T("Mevki dışı oyunculara izin ver"), key="xi_allow_oop",
        value=True,
        help=T("Açıkken bir oyuncu doğal rolüne yakın bir rolde de oynatılabilir (ör. sol bek sol kanat bekinde, 10 "
               "numara kanatta). Skoru rol uygunluk katsayısıyla (0.80–0.95) çarpılır."),
    )
st.caption(
    T("Roller Transfermarkt alt mevkilerinden gelir (stoper, sol bek, ön libero, sağ kanat...). Alt mevkisi "
      "bilinmeyen oyuncular FBref ana mevkisine göre, skoru %10 indirimli olarak değerlendirilir.")
)

budget_eur = None
if has_values:
    b1, b2 = st.columns([1, 3])
    with b1:
        use_budget = st.checkbox(T("💶 Bütçe kısıtı"), key="xi_use_budget", value=True)
    with b2:
        budget_m = st.slider(
            T("Toplam Transfer Bütçesi (milyon €, {v})", v=cost_label.lower()), key="xi_budget_m",
            min_value=10, max_value=1500, value=250, step=10,
            disabled=not use_budget,
        )
    if use_budget:
        budget_eur = budget_m * 1e6
else:
    st.info(
        T("Bütçe kısıtı için `data/market_values.csv` gerekli. Oluşturmak için: `python "
          "scripts/build_market_values.py`")
    )

giant_clubs = [
    "Barcelona", "Real Madrid", "Atlético Madrid", "Manchester City",
    "Arsenal", "Liverpool", "Chelsea", "Paris SG", "Bayern Munich", "Inter", "Juventus"
] if exclude_giants else []

# Kullanıcı tercihleri: kesin oynasın / kullanma
pick_pool = df[df["League"].isin(selected_leagues)].sort_values("OptiScout_Score", ascending=False)
pick_pool = pick_pool.drop_duplicates("Player_ID")
pid_to_label = dict(zip(pick_pool["Player_ID"], pick_pool["Player"] + " (" + pick_pool["Squad"] + ")"))
l1, l2 = st.columns(2)
with l1:
    locked_ids = st.multiselect(
        T("🔒 Kesin oynasın"), options=list(pid_to_label), format_func=lambda p: pid_to_label[p],
        max_selections=11, key="xi_locked",
        help=T("Seçilen oyuncular ilk 11'de mutlaka yer alır (kulüp ve yaş filtrelerinden bağımsız). Model kalan "
               "yerleri ve rolleri bu oyunculara göre en iyi şekilde doldurur."),
        placeholder=T("Oyuncu seçin"),
    )
with l2:
    banned_ids = st.multiselect(
        T("🚫 Kullanma"), options=[p for p in pid_to_label if p not in locked_ids],
        format_func=lambda p: pid_to_label[p], key="xi_banned",
        help=T("Seçilen oyuncular havuzdan çıkarılır (ör. sakat, cezalı ya da transferi gerçekçi değil)."),
        placeholder=T("Oyuncu seçin"),
    )

result = cached_optimize(
    data_key,
    score_mix,
    tuple(selected_leagues),
    tuple(giant_clubs),
    formation=formation,
    max_players_per_club=max_club,
    max_avg_age=max_avg_age,
    allow_out_of_position=allow_oop,
    budget_eur=budget_eur,
    cost_column=cost_col,
    locked_ids=tuple(locked_ids),
    banned_ids=tuple(banned_ids),
)

if result["status"] == "Optimal":
    xi_df = result["squad"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(T("Çözüm Durumu (HiGHS MILP Solver)"), T("OPTİMAL (MILP)"))
    m2.metric(
        T("İlk 11 Rol Uyumlu Ortalama Skor"),
        f"{result['avg_effective_score']} / 100",
        help=T("OptiScout skoru × rol uygunluk katsayısı. Modelin maksimize ettiği değer. Ham ortalama: {avg_score}",
               avg_score=result['avg_score']),
    )
    m3.metric(T("İlk 11 Yaş Ortalaması"), T("{avg_age} Yaş", avg_age=result['avg_age']))
    spent_eur = result.get("total_cost_eur") if budget_eur else result.get("total_value_eur")
    if spent_eur is not None:
        spent_m = spent_eur / 1e6
        m4.metric(
            T("İlk 11 Toplam {v}", v=cost_label if budget_eur else T("Piyasa Değeri")),
            fmt_value(spent_m),
            delta=T("{amount} bütçe kaldı", amount=fmt_value(budget_eur / 1e6 - spent_m)) if budget_eur else None,
            delta_color="off",
        )
    if budget_eur and result.get("excluded_no_value"):
        st.caption(
            T("Piyasa değeri bulunamayan {excluded_no_value} oyuncu, maliyeti bilinmediği için bütçeli çözümde havuz "
              "dışı bırakıldı.",
              excluded_no_value=result['excluded_no_value'])
        )

    col_pitch, col_xi_table = st.columns([11, 9])
    with col_pitch:
        st.plotly_chart(draw_tactical_pitch(xi_df, has_values))
        if xi_df["Out_Of_Position"].any():
            st.caption(T("* Doğal rolü dışında oynatılan oyuncu (skoru uygunluk katsayısıyla indirimli). Mevkisi "
                         "yanlış görünen oyuncuyu `data/position_overrides.csv` ile düzeltebilirsin."))
    with col_xi_table:
        player_table(
            xi_df[["Assigned_Role", "Player", "Squad", "OptiScout_Score"]
                  + ([cost_m_col] + (["Contract_Label", "Contract_Source"] if use_contracts else [])
                     if has_values else [])],
            xi_df["Row_Key"], key="tbl_best_xi",
            hide_index=True,
            height=(len(xi_df) + 1) * 35 + 3,
        )
elif result.get("lock_issue") and not result.get("diagnosis", {}).get("reason") == "budget":
    st.error(T("Uygun bir 11 bulunamadı: {lock_issue}. Kilitleri azaltın ya da kısıtları esnetin.",
               lock_issue=result['lock_issue']))
else:
    st.error(T("Seçilen kısıtlarla uygun bir 11 bulunamadı. ")
             + result.get("diagnosis", {}).get("message", T("Bütçe, yaş veya kulüp sınırını esnetin.")))
    if budget_eur and result.get("excluded_no_value"):
        st.caption(T("Piyasa değeri bulunamayan {excluded_no_value} oyuncu bütçeli çözüme dahil edilemedi.",
                     excluded_no_value=result['excluded_no_value']))

if has_values:
    st.markdown("---")
    st.subheader(T("📈 Bütçe - Performans Eğrisi"))
    st.caption(
        T("Aynı kısıtlarla model farklı bütçeler için yeniden çözülür. Eğrinin düzleştiği nokta, ek harcamanın "
          "kadroyu artık anlamlı iyileştirmediği bütçedir.")
    )
    if st.button(T("Eğriyi hesapla")):
        budgets = [b * 1e6 for b in (10, 25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1000, 1500)]
        common = dict(formation=formation, max_players_per_club=max_club,
                      max_avg_age=max_avg_age, allow_out_of_position=allow_oop,
                      locked_ids=tuple(locked_ids), banned_ids=tuple(banned_ids))
        curves = [(T("Piyasa değeri ile"), "Market_Value_EUR")]
        if use_contracts:
            curves.append((T("Sözleşme durumu dahil"), "Est_Fee_EUR"))
        parts = []
        for name, col in curves:
            fr = cached_frontier(data_key, score_mix, tuple(selected_leagues), tuple(giant_clubs), tuple(budgets),
                                 cost_column=col, **common)
            parts.append(fr.assign(**{T("Maliyet"): name}))
        frontier = pd.concat(parts, ignore_index=True)
        ok = frontier[frontier["Status"] == "Optimal"]
        if ok.empty:
            st.warning(T("Bu kısıtlarla hiçbir bütçe seviyesinde çözüm bulunamadı."))
        else:
            fig_frontier = px.line(
                ok, x="Budget_M", y="Avg_Score", color=T("Maliyet"), markers=True,
                hover_data={"Spent_M": ":.0f", T("Maliyet"): False},
                labels={"Budget_M": T("Bütçe (milyon €)"), "Avg_Score": T("Rol Uyumlu Ortalama Skor"),
                        "Spent_M": T("Harcanan (milyon €)"), T("Maliyet"): T("Maliyet hesabı")},
                color_discrete_map={T("Piyasa değeri ile"): "#64748b", T("Sözleşme durumu dahil"): "#facc15"},
                template="plotly_dark", height=420, log_x=True,
            )
            fig_frontier.update_layout(legend=dict(orientation="h", y=1.08, x=0))
            st.plotly_chart(fig_frontier)
            if use_contracts:
                st.caption(
                    T("Sözleşmesi biten oyuncuları hesaba katmak en çok küçük bütçelerde fark yaratır: aynı parayla "
                      "belirgin şekilde daha iyi bir kadro kurulabilir.")
                )
