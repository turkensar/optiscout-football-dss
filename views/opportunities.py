"""Piyasa Fırsatları sayfası (eski 5. sekme)."""
from ui import page_setup

globals().update(page_setup())

_list = st.radio("Liste", ["💎 Ucuz kalanlar", "📈 Değeri artacaklar"], horizontal=True, key="opp_list",
                 help="Ucuz kalanlar: bugünkü performansına göre değeri düşük. Değeri artacaklar: benzer "
                      "oyuncuların geçmişte bir yıl içinde değer kazanma oranına göre.")

if _list == "📈 Değeri artacaklar":
    st.subheader("📈 Değeri Artacaklar: Bir Yıl İçinde Değeri Yükselebilecekler")
    st.markdown(
        "Model, 2014'ten bu yana her ocak ayında **benzer durumdaki** oyuncuların (yaş, piyasa değeri, mevki, "
        "oynama payı, gol+asist, takımının averajı, kadrosunun değeri) bir yıl sonraki Transfermarkt değerinden "
        "öğrendi. Aşağıdaki oran, değerin **en az %25 artma** olasılığıdır."
    )
    gr = cached_growth(data_key)
    rep = load_growth_report()
    wf, latest = rep.get("walk_forward"), rep.get("latest")
    if wf:
        b1, b2, b3 = st.columns(3)
        b1.metric("En umutlu %10'da gerçekten artan", f"%{wf['top10']['up'] * 100:.0f}",
                  delta=f"genel oran %{wf['all_up'] * 100:.0f}", delta_color="off",
                  help=f"{rep['years'][0]}-{rep['years'][1]} (salgın yılı 2020 hariç). Her yıl yalnızca önceki yıllarla eğitilip sınandı.")
        b2.metric("Sadece en gençleri seçseydik", f"%{wf['youngest10_up'] * 100:.0f}",
                  help="Modelin yaştan fazlasını gördüğünü gösteren kıyas.")
        if latest:
            b3.metric("Son sınav: Ocak → Aralık 2026", f"%{latest['top10']['up'] * 100:.0f}",
                      delta=f"genel oran %{latest['all_up'] * 100:.0f}", delta_color="off",
                      help="Güncel değeri bulunabilen oyuncularla; ligden ayrılanlar sayılmadığı için biraz iyimserdir.")
    g1, g2, g3, g4 = st.columns([3, 2, 3, 2])
    with g1:
        g_roles = st.multiselect("Rol", [g for g in ROLE_GROUP_LABELS if g in set(gr["Score_Group"])],
                                 format_func=lambda g: ROLE_GROUP_LABELS[g], placeholder="Tüm roller", key="grow_roles")
    with g2:
        g_age = st.slider("Maksimum Yaş", 17, 35, 25, key="grow_age")
    with g3:
        g_val = st.slider("Piyasa Değeri (milyon €)", 0.5, 50.0, (1.0, 50.0), 0.5, key="grow_value",
                          help="Üst sınır 50'de bırakılırsa daha pahalı oyuncular da gelir.")
    with g4:
        g_score = st.slider("Minimum OptiScout", 0, 80, 0, 5, key="grow_score",
                            help="Yalnızca şu an belli bir seviyede oynayanları görmek için.")
    q = gr[gr["League"].isin(selected_leagues) & (gr["Age"] <= g_age) & (gr["OptiScout_Score"] >= g_score)
           & (gr["Market_Value_EUR"] >= g_val[0] * 1e6)]
    if g_val[1] < 50:
        q = q[q["Market_Value_EUR"] <= g_val[1] * 1e6]
    if g_roles:
        q = q[q["Score_Group"].isin(g_roles)]
    q = q.sort_values(["P_Up", "OptiScout_Score"], ascending=False)
    st.markdown(f"**{len(q)} oyuncu**" + (" · ilk 30" if len(q) > 30 else "") + " · en az 450 dakika, değeri en az €500 bin")
    if q.empty:
        st.info("Bu filtrelerle oyuncu yok.")
    else:
        top = q.head(30).assign(Market_Value_M=q["Market_Value_EUR"] / 1e6)
        player_table(top[["Player", "Squad", "Score_Group", "Play_Style_Label", "Age", "League", "OptiScout_Score",
                          "Market_Value_M", "P_Up", "P_Down"]], top["Row_Key"], key="tbl_growth", hide_index=True)
    st.caption(
        "**Nasıl okunmalı:** %65 yazan 100 oyuncudan yaklaşık 65'inin değeri artar, 35'inin artmaz; tek oyuncu için "
        "kesinlik değildir. Ölçülen Transfermarkt değeridir, bonservis ya da sahadaki başarı değil. Ucuz ve genç "
        "oyuncuda %25 artış daha kolaydır; **€30 milyonun üstünde model iyimserdir**"
        + (f" (geçmişte ortalama %{rep['expensive']['predicted'] * 100:.0f} dedi, %{rep['expensive']['up'] * 100:.0f} oldu)"
           if rep.get("expensive") else "")
        + ". Model yetenek raporlarını, sakatlığı ve sözleşmeyi görmez. Güncel piyasa değeri çekilmemiş liglerin "
          "(MLS, Yunanistan, İsviçre) oyuncuları listede yoktur."
    )
    st.stop()

st.subheader("💎 Fırsat Oyuncular: Performansına Göre Ucuz Kalanlar")
st.markdown(
    "Bir regresyon modeli, oyuncunun **performansından, yaşından, ligi ve rolünden** "
    "piyasa değerinin ne olması gerektiğini tahmin eder. Rolünde üst dilimde oynayan ama "
    "gerçek piyasa değeri tahminin çok altında kalan oyuncular **fırsat** olarak listelenir. "
    "Her oyuncunun tahmini, o oyuncuyu eğitimde hiç görmemiş bir modelden gelir "
    "(oyuncuya göre gruplu 5 katlı çapraz doğrulama: sezon içinde kulüp değiştiren oyuncunun iki "
    "kaydı da aynı gruptadır); böylece model ezberlediği değeri geri vermez."
)

if not has_values:
    st.info("Değer modeli için piyasa değerleri gerekli (`data/market_values.csv`).")
else:
    vm = cached_value_model(data_key)
    mt = vm.metrics
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Açıklanan Varyans (R², çapraz doğrulama)", f"{mt['r2']:.2f}",
              help="R² piyasa değerinin logaritması üzerinden hesaplanır (değerler €0.5M-€200M arası çok "
                   "çarpık olduğundan). Euro cinsinden doğruluğu değil, sıralamayı ne kadar yakaladığını gösterir.")
    v2.metric("Medyan Tahmin Hatası", f"%{mt['median_pct_error'] * 100:.0f}",
              delta=(f"doğrusal model %{mt['median_pct_error_linear'] * 100:.0f}"
                     if "median_pct_error_linear" in mt else None), delta_color="off",
              help="Tahminlerin yarısı gerçek değerden en fazla bu kadar sapar, diğer yarısı daha fazla. "
                   "Bir güven aralığı değildir: tek bir oyuncunun tahmini bundan çok daha fazla şaşabilir. "
                   "Bu yüzden fırsat katsayısı tek başına transfer kararı için yeterli değildir. "
                   + (f"€500K altındaki (kaba yuvarlanan) değerler hariç: %{mt['median_pct_error_500k'] * 100:.0f}. "
                      if "median_pct_error_500k" in mt else "")
                   + "Tahmin modeli gradient boosting; sözleşme süresi ve FotMob/Sofascore metriklerini de kullanır.")
    v3.metric("Eğitim Örneği", f"{mt['n_train']} oyuncu")
    v4.metric("Kulüp Gücü Eklenince R²", f"{mt['r2_with_club']:.2f}",
              help="Takım arkadaşlarının ortalama değeri eklendiğinde (oyuncunun kendisi hariç).")

    st.info(
        f"**Bulgu:** Yalnızca yaş, lig ve rol bilgisi değerin R² = {mt['r2_context_only']:.2f} kadarını "
        f"açıklıyor; bu sezonun ve geçmiş sezonların performansı eklenince {mt['r2']:.2f}, kulüp gücü de "
        f"eklenince {mt['r2_with_club']:.2f} oluyor. Kalan boşluk kulüp, itibar ve modelin göremediği "
        "etkenlerdir; fırsatlar bu boşlukta aranır. Kulüp gücü fırsat modeline bilerek konmadı: "
        "konsaydı model \"küçük kulüpteki iyi oyuncu ucuzdur\" diye öğrenip aranan oyuncuları ıskalardı."
    )

    # Geriye dönük testin özeti (scripts/backtest.py); ayrıntı Metodoloji sayfasında
    bt = backtest_summary()
    if bt:
        st.caption(
            f"🧪 **Sınandı:** Yaz değerleriyle bu listeye giren {bt['opportunities']['n']} oyuncu arasında, "
            f"Transfermarkt'ın bir sonraki güncellemesinde en az %25 değerlenenlerin oranı "
            f"%{bt['opportunities']['up'] * 100:.0f}; aynı derecede iyi oynayıp ucuz görünmeyenlerde "
            f"%{bt['opportunity_good_peers']['up'] * 100:.0f}. "
            "Bir yıl sonrası için etki çok daha küçüktür. Ayrıntı ve sınırlar: Metodoloji sayfası."
        )

    f1, f2, f3, f4, f5 = st.columns([3, 2, 2, 2, 2])
    with f1:
        role_codes = [g for g in ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]
                      if g in set(vm.predictions["Score_Group"])]
        opp_roles = st.multiselect("Rol", role_codes, format_func=lambda g: ROLE_GROUP_LABELS[g],
                                   placeholder="Tüm roller")
    with f2:
        opp_max_age = st.slider("Maksimum Yaş", 17, 36, 27, key="opp_age")
    with f3:
        opp_min_value = st.slider("Min. Piyasa Değeri (milyon €)", 0.5, 20.0, 1.0, 0.5,
                                  help="Çok düşük değerler (€0.2M gibi) çoğu zaman eski veya güvenilmez kayıttır.")
    with f4:
        perf_label = st.selectbox("Performans Eşiği", ["Rolünde en iyi %10", "Rolünde en iyi %25",
                                                       "Rolünde en iyi %50"], index=1)
    with f5:
        only_expiring = st.checkbox(
            "Sözleşmesi 2028'e kadar bitenler",
            help="Yalnızca önümüzdeki yaz bedelsiz olacak ya da son yılına girecek oyuncular: "
                 "bunlar tahminen çok daha ucuza alınabilir.",
        )
    quantile = {"Rolünde en iyi %10": 0.9, "Rolünde en iyi %25": 0.75, "Rolünde en iyi %50": 0.5}[perf_label]

    _filters = dict(
        min_value_eur=opp_min_value * 1e6,
        min_minutes=450,
        performance_quantile=quantile,
        max_age=opp_max_age,
        roles=opp_roles or None,
        leagues=list(selected_leagues),
        contract_statuses=["free", "last_year"] if only_expiring else None,
    )
    opp = vm.opportunities(top_n=25, **_filters)
    _all = vm.opportunities(top_n=10 ** 6, min_ratio=0, **_filters)
    _n_all = len(vm.opportunities(top_n=10 ** 6, **_filters))
    _other = len(_all) - _n_all

    st.markdown(f"**{len(opp)} fırsat oyuncu**" + (f" (toplam {_n_all} içinden ilk 25)" if _n_all > len(opp) else "")
                + " · en az 450 dakika, fırsat katsayısı (tahmini değer / gerçek değer) en az 1,5")
    if _other:
        st.caption(f"Bu filtrelere uyan {_other} oyuncu da iyi oynuyor ama değerine yakın ya da pahalı "
                   "(katsayı 1,5'in altında), bu yüzden listede yok.")
    if opp.empty:
        st.write("Bu filtrelerle fırsat oyuncu bulunamadı.")
    else:
        player_table(opp[["Player", "Squad", "Score_Group", "Age", "OptiScout_Score",
                          "Market_Value_M", "Pred_Value_M", "Value_Ratio", "Contract_Label",
                          "Contract_Source", "Est_Fee_M"]], opp["Row_Key"], key="tbl_opps")

    ch1, ch2 = st.columns([3, 2])
    with ch1:
        pr = vm.predictions.copy()
        pr["Durum"] = np.where(pr["Row_Key"].isin(opp["Row_Key"]), "Fırsat", "Diğer")
        pr["Rol"] = pr["Score_Group"].map(lambda g: ROLE_GROUP_LABELS.get(g, g))
        fig_val = px.scatter(
            pr.sort_values("Durum", ascending=False),
            x="Market_Value_M", y="Pred_Value_M", color="Durum",
            color_discrete_map={"Fırsat": "#facc15", "Diğer": "#475569"},
            hover_name="Player",
            hover_data={"Squad": True, "Rol": True, "Age": True, "OptiScout_Score": True,
                        "Market_Value_M": ":.1f", "Pred_Value_M": ":.1f", "Durum": False},
            log_x=True, log_y=True, template="plotly_dark", height=460,
            labels={**COLUMN_LABELS,
                    "Market_Value_M": "Gerçek piyasa değeri (milyon €, log)",
                    "Pred_Value_M": "Tahmini değer (milyon €, log)"},
            title="Gerçek vs Tahmini Değer (çizginin üstü: performansına göre ucuz)",
        )
        lo = float(min(pr["Market_Value_M"].min(), pr["Pred_Value_M"].min()))
        hi = float(max(pr["Market_Value_M"].max(), pr["Pred_Value_M"].max()))
        fig_val.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Tahmin = Gerçek",
                                     line=dict(color="gray", dash="dash")))
        st.plotly_chart(fig_val)
    with ch2:
        eff = vm.effects.copy().sort_values("Etki_%")
        eff["Yön"] = np.where(eff["Etki_%"] >= 0, "Artırır", "Azaltır")
        eff["Etiket"] = eff["Etki_%"].map(lambda v: f"{v:+.0f}%")
        fig_eff = px.bar(
            eff, x="Etki_%", y="Etken", orientation="h", color="Yön", text="Etiket",
            color_discrete_map={"Artırır": "#10b981", "Azaltır": "#ef4444"},
            template="plotly_dark", height=460, title="Değeri Ne Belirliyor? (diğer her şey sabitken)",
            labels={"Etki_%": "Piyasa değerine etkisi (%)", "Etken": ""},
        )
        fig_eff.update_traces(textposition="outside", cliponaxis=False)
        fig_eff.update_layout(showlegend=False, margin=dict(r=40))
        # Dış etiketler için iki yanda boşluk: negatif etiketler eksen yazılarıyla çakışmasın
        fig_eff.update_xaxes(range=[min(eff["Etki_%"].min(), 0) - 30, max(eff["Etki_%"].max(), 0) + 30])
        st.plotly_chart(fig_eff)

    max_mp = int(pd.to_numeric(df.get("MP"), errors="coerce").max()) if "MP" in df.columns else None
    st.caption(
        "Sınırlamalar: Değer modeli bu sezonun şu ana kadarki performansını görür"
        + (f" (en çok {max_mp} maç)" if max_mp else "")
        + ". Sözleşme bitiş tarihi ve güncel piyasa değeri tablolarda gösterilir ama model bunları "
        "girdi olarak kullanmaz; sakatlık geçmişi, potansiyel ve itibar ise hiç yoktur. Bu yüzden liste "
        "bir karar değil, scout'ların daha yakından izlemesi gereken oyuncular için bir ön elemedir."
    )
