"""Piyasa Fırsatları sayfası (eski 5. sekme)."""
from ui import page_setup

globals().update(page_setup())

_list = st.radio(T("Liste"), ["cheap", "growth"], horizontal=True, key="opp_list",
                 format_func={"cheap": T("💎 Ucuz kalanlar"), "growth": T("📈 Değeri artacaklar")}.get,
                 help=T("Ucuz kalanlar: bugünkü performansına göre değeri düşük. Değeri artacaklar: benzer "
                        "oyuncuların geçmişte bir yıl içinde değer kazanma oranına göre."))


def _effect_label(text: str) -> str:
    """Değer modelinin etken adları (value_model._effects) -> ekrandaki metin."""
    if text.startswith("Lig: "):
        return T("Lig: {v}", v=text[5:])
    if text.endswith(" yaş (26 yaşa göre)"):
        return T("{v} yaş (26 yaşa göre)", v=text.split()[0])
    return T(text)


if _list == "growth":
    st.subheader(T("📈 Değeri Artacaklar: Bir Yıl İçinde Değeri Yükselebilecekler"))
    st.markdown(
        T("Model, 2014'ten bu yana her ocak ayında **benzer durumdaki** oyuncuların (yaş, piyasa değeri, mevki, "
          "oynama payı, gol+asist, takımının averajı, kadrosunun değeri) bir yıl sonraki Transfermarkt değerinden "
          "öğrendi. Aşağıdaki oran, değerin **en az %25 artma** olasılığıdır.")
    )
    gr = cached_growth(data_key)
    rep = load_growth_report()
    wf, latest = rep.get("walk_forward"), rep.get("latest")
    if wf:
        b1, b2, b3 = st.columns(3)
        b1.metric(T("En umutlu %10'da gerçekten artan"), T("%{v:.0f}", v=wf['top10']['up'] * 100),
                  delta=T("genel oran %{v:.0f}", v=wf['all_up'] * 100), delta_color="off",
                  help=T("{v}-{v2} (salgın yılı 2020 hariç). Her yıl yalnızca önceki yıllarla eğitilip sınandı.",
                         v=rep['years'][0], v2=rep['years'][1]))
        b2.metric(T("Sadece en gençleri seçseydik"), T("%{v:.0f}", v=wf['youngest10_up'] * 100),
                  help=T("Modelin yaştan fazlasını gördüğünü gösteren kıyas."))
        if latest:
            b3.metric(T("Son sınav: Ocak → Aralık 2026"), T("%{v:.0f}", v=latest['top10']['up'] * 100),
                      delta=T("genel oran %{v:.0f}", v=latest['all_up'] * 100), delta_color="off",
                      help=T("Güncel değeri bulunabilen oyuncularla; ligden ayrılanlar sayılmadığı için biraz "
                             "iyimserdir."))
    g1, g2, g3, g4 = st.columns([3, 2, 3, 2])
    with g1:
        g_roles = st.multiselect(T("Rol"), [g for g in ROLE_GROUP_LABELS if g in set(gr["Score_Group"])],
                                 format_func=lambda g: ROLE_GROUP_LABELS[g], placeholder=T("Tüm roller"), key="grow_roles")
    with g2:
        g_age = st.slider(T("Maksimum Yaş"), 17, 35, 25, key="grow_age")
    with g3:
        g_val = st.slider(T("Piyasa Değeri (milyon €)"), 0.5, 50.0, (1.0, 50.0), 0.5, key="grow_value",
                          help=T("Üst sınır 50'de bırakılırsa daha pahalı oyuncular da gelir."))
    with g4:
        g_score = st.slider(T("Minimum OptiScout"), 0, 80, 0, 5, key="grow_score",
                            help=T("Yalnızca şu an belli bir seviyede oynayanları görmek için."))
    q = gr[gr["League"].isin(selected_leagues) & (gr["Age"] <= g_age) & (gr["OptiScout_Score"] >= g_score)
           & (gr["Market_Value_EUR"] >= g_val[0] * 1e6)]
    if g_val[1] < 50:
        q = q[q["Market_Value_EUR"] <= g_val[1] * 1e6]
    if g_roles:
        q = q[q["Score_Group"].isin(g_roles)]
    q = q.sort_values(["P_Up", "OptiScout_Score"], ascending=False)
    st.markdown(T("**{n} oyuncu**", n=len(q)) + (T(" · ilk 30") if len(q) > 30 else "") + T(
        " · en az 450 dakika, değeri en az €500 bin"))
    if q.empty:
        st.info(T("Bu filtrelerle oyuncu yok."))
    else:
        top = q.head(30).assign(Market_Value_M=q["Market_Value_EUR"] / 1e6)
        player_table(top[["Player", "Squad", "Score_Group", "Play_Style_Label", "Age", "League", "OptiScout_Score",
                          "Market_Value_M", "P_Up", "P_Down"]], top["Row_Key"], key="tbl_growth", hide_index=True)
    st.caption(
        T("**Nasıl okunmalı:** %65 yazan 100 oyuncudan yaklaşık 65'inin değeri artar, 35'inin artmaz; tek oyuncu "
          "için kesinlik değildir. Ölçülen Transfermarkt değeridir, bonservis ya da sahadaki başarı değil. Ucuz ve "
          "genç oyuncuda %25 artış daha kolaydır; **€30 milyonun üstünde model iyimserdir**")
        + (T(" (geçmişte ortalama %{v:.0f} dedi, %{v2:.0f} oldu)",
             v=rep['expensive']['predicted'] * 100, v2=rep['expensive']['up'] * 100)
           if rep.get("expensive") else "")
        + T(". Model yetenek raporlarını, sakatlığı ve sözleşmeyi görmez. Güncel piyasa değeri bulunamayan oyuncular "
            "listede yoktur.")
    )
    st.stop()

st.subheader(T("💎 Fırsat Oyuncular: Performansına Göre Ucuz Kalanlar"))
st.markdown(
    T("Bir regresyon modeli, oyuncunun **performansından, yaşından, ligi ve rolünden** piyasa değerinin ne olması "
      "gerektiğini tahmin eder. Rolünde üst dilimde oynayan ama gerçek piyasa değeri tahminin çok altında kalan "
      "oyuncular **fırsat** olarak listelenir. Her oyuncunun tahmini, o oyuncuyu eğitimde hiç görmemiş bir modelden "
      "gelir (oyuncuya göre gruplu 5 katlı çapraz doğrulama: sezon içinde kulüp değiştiren oyuncunun iki kaydı da "
      "aynı gruptadır); böylece model ezberlediği değeri geri vermez.")
)

if not has_values:
    st.info(T("Değer modeli için piyasa değerleri gerekli (`data/market_values.csv`)."))
else:
    vm = cached_value_model(data_key)
    mt = vm.metrics
    v1, v2, v3, v4 = st.columns(4)
    v1.metric(T("Açıklanan Varyans (R², çapraz doğrulama)"), f"{mt['r2']:.2f}",
              help=T("R² piyasa değerinin logaritması üzerinden hesaplanır (değerler €0.5M-€200M arası çok çarpık "
                     "olduğundan). Euro cinsinden doğruluğu değil, sıralamayı ne kadar yakaladığını gösterir."))
    v2.metric(T("Medyan Tahmin Hatası"), T("%{v:.0f}", v=mt['median_pct_error'] * 100),
              delta=(T("doğrusal model %{v:.0f}", v=mt['median_pct_error_linear'] * 100)
                     if "median_pct_error_linear" in mt else None), delta_color="off",
              help=T("Tahminlerin yarısı gerçek değerden en fazla bu kadar sapar, diğer yarısı daha fazla. Bir güven "
                     "aralığı değildir: tek bir oyuncunun tahmini bundan çok daha fazla şaşabilir. Bu yüzden fırsat "
                     "katsayısı tek başına transfer kararı için yeterli değildir. ")
                   + (T("€500K altındaki (kaba yuvarlanan) değerler hariç: %{v:.0f}. ",
                        v=mt['median_pct_error_500k'] * 100)
                      if "median_pct_error_500k" in mt else "")
                   + T("Tahmin modeli gradient boosting; sözleşme süresi ve FotMob/Sofascore metriklerini de "
                       "kullanır."))
    v3.metric(T("Eğitim Örneği"), T("{n_train} oyuncu", n_train=mt['n_train']))
    v4.metric(T("Kulüp Gücü Eklenince R²"), f"{mt['r2_with_club']:.2f}",
              help=T("Takım arkadaşlarının ortalama değeri eklendiğinde (oyuncunun kendisi hariç)."))

    st.info(
        T("**Bulgu:** Yalnızca yaş, lig ve rol bilgisi değerin R² = {r2_context_only:.2f} kadarını açıklıyor; bu "
          "sezonun ve geçmiş sezonların performansı eklenince {r2:.2f}, kulüp gücü de eklenince {r2_with_club:.2f} "
          "oluyor. Kalan boşluk kulüp, itibar ve modelin göremediği etkenlerdir; fırsatlar bu boşlukta aranır. Kulüp "
          "gücü fırsat modeline bilerek konmadı: konsaydı model \"küçük kulüpteki iyi oyuncu ucuzdur\" diye öğrenip "
          "aranan oyuncuları ıskalardı.",
          r2_context_only=mt['r2_context_only'], r2=mt['r2'], r2_with_club=mt['r2_with_club'])
    )

    # Geriye dönük testin özeti (scripts/backtest.py); ayrıntı Metodoloji sayfasında
    bt = backtest_summary()
    if bt:
        st.caption(
            T("🧪 **Sınandı:** Yaz değerleriyle bu listeye giren {n} oyuncu arasında, Transfermarkt'ın bir sonraki "
              "güncellemesinde en az %25 değerlenenlerin oranı %{v:.0f}; aynı derecede iyi oynayıp ucuz "
              "görünmeyenlerde %{v2:.0f}. Bir yıl sonrası için etki çok daha küçüktür. Ayrıntı ve sınırlar: "
              "Metodoloji sayfası.",
              n=bt['opportunities']['n'], v=bt['opportunities']['up'] * 100,
              v2=bt['opportunity_good_peers']['up'] * 100)
        )

    f1, f2, f3, f4, f5 = st.columns([3, 2, 2, 2, 2])
    with f1:
        role_codes = [g for g in ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]
                      if g in set(vm.predictions["Score_Group"])]
        opp_roles = st.multiselect(T("Rol"), role_codes, key="opp_roles", format_func=lambda g: ROLE_GROUP_LABELS[g],
                                   placeholder=T("Tüm roller"))
    with f2:
        opp_max_age = st.slider(T("Maksimum Yaş"), 17, 36, 27, key="opp_age")
    with f3:
        opp_min_value = st.slider(T("Min. Piyasa Değeri (milyon €)"), 0.5, 20.0, 1.0, 0.5, key="opp_min_value",
                                  help=T("Çok düşük değerler (€0.2M gibi) çoğu zaman eski veya güvenilmez kayıttır."))
    with f4:
        quantile = st.selectbox(T("Performans Eşiği"), [0.9, 0.75, 0.5], key="opp_quantile", index=1,
                                format_func=lambda q: T("Rolünde en iyi %{v:.0f}", v=100 - q * 100))
    with f5:
        only_expiring = st.checkbox(
            T("Sözleşmesi 2028'e kadar bitenler"), key="opp_only_expiring",
            help=T("Yalnızca önümüzdeki yaz bedelsiz olacak ya da son yılına girecek oyuncular: bunlar tahminen çok "
                   "daha ucuza alınabilir."),
        )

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

    st.markdown(T("**{n} fırsat oyuncu**", n=len(opp)) + (T(" (toplam {n_all} içinden ilk 25)", n_all=_n_all) if _n_all > len(opp) else "")
                + T(" · en az 450 dakika, fırsat katsayısı (tahmini değer / gerçek değer) en az 1,5"))
    if _other:
        st.caption(T("Bu filtrelere uyan {other} oyuncu da iyi oynuyor ama değerine yakın ya da pahalı (katsayı "
                     "1,5'in altında), bu yüzden listede yok.",
                     other=_other))
    if opp.empty:
        st.write(T("Bu filtrelerle fırsat oyuncu bulunamadı."))
    else:
        player_table(opp[["Player", "Squad", "Score_Group", "Age", "OptiScout_Score",
                          "Market_Value_M", "Pred_Value_M", "Value_Ratio", "Contract_Label",
                          "Contract_Source", "Est_Fee_M"]], opp["Row_Key"], key="tbl_opps")

    ch1, ch2 = st.columns([3, 2])
    with ch1:
        pr = vm.predictions.copy()
        pr[T("Durum")] = np.where(pr["Row_Key"].isin(opp["Row_Key"]), T("Fırsat"), T("Diğer"))
        pr[T("Rol")] = pr["Score_Group"].map(lambda g: ROLE_GROUP_LABELS.get(g, g))
        fig_val = px.scatter(
            pr.sort_values(T("Durum"), ascending=False),
            x="Market_Value_M", y="Pred_Value_M", color=T("Durum"),
            color_discrete_map={T("Fırsat"): "#facc15", T("Diğer"): "#475569"},
            hover_name="Player",
            hover_data={"Squad": True, T("Rol"): True, "Age": True, "OptiScout_Score": True,
                        "Market_Value_M": ":.1f", "Pred_Value_M": ":.1f", T("Durum"): False},
            log_x=True, log_y=True, template="plotly_dark", height=460,
            labels={**COLUMN_LABELS,
                    "Market_Value_M": T("Gerçek piyasa değeri (milyon €, log)"),
                    "Pred_Value_M": T("Tahmini değer (milyon €, log)")},
            title=T("Gerçek vs Tahmini Değer (çizginin üstü: performansına göre ucuz)"),
        )
        lo = float(min(pr["Market_Value_M"].min(), pr["Pred_Value_M"].min()))
        hi = float(max(pr["Market_Value_M"].max(), pr["Pred_Value_M"].max()))
        fig_val.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name=T("Tahmin = Gerçek"),
                                     line=dict(color="gray", dash="dash")))
        st.plotly_chart(fig_val)
    with ch2:
        eff = vm.effects.copy().sort_values("Etki_%")
        eff[T("Yön")] = np.where(eff["Etki_%"] >= 0, T("Artırır"), T("Azaltır"))
        eff["Etken"] = eff["Etken"].map(_effect_label)
        eff["Etiket"] = eff["Etki_%"].map(lambda v: f"{v:+.0f}%")
        fig_eff = px.bar(
            eff, x="Etki_%", y="Etken", orientation="h", color=T("Yön"), text="Etiket",
            color_discrete_map={T("Artırır"): "#10b981", T("Azaltır"): "#ef4444"},
            template="plotly_dark", height=460, title=T("Değeri Ne Belirliyor? (diğer her şey sabitken)"),
            labels={"Etki_%": T("Piyasa değerine etkisi (%)"), "Etken": ""},
        )
        fig_eff.update_traces(textposition="outside", cliponaxis=False)
        fig_eff.update_layout(showlegend=False, margin=dict(r=40))
        # Dış etiketler için iki yanda boşluk: negatif etiketler eksen yazılarıyla çakışmasın
        fig_eff.update_xaxes(range=[min(eff["Etki_%"].min(), 0) - 30, max(eff["Etki_%"].max(), 0) + 30])
        st.plotly_chart(fig_eff)

    max_mp = int(pd.to_numeric(df.get("MP"), errors="coerce").max()) if "MP" in df.columns else None
    st.caption(
        T("Sınırlamalar: Değer modeli bu sezonun şu ana kadarki performansını görür")
        + (T(" (en çok {max_mp} maç)", max_mp=max_mp) if max_mp else "")
        + T(". Oyuncunun güncel piyasa değeri tabloda gösterilir ama tahmine girdi olarak verilmez; sakatlık geçmişi, "
            "potansiyel ve itibar ise hiç yoktur. Bu yüzden liste bir karar değil, "
            "scout'ların daha yakından izlemesi gereken oyuncular için bir ön elemedir.")
    )
