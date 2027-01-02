"""Transfer Planlayıcı sayfası (eski 4. sekme)."""
from ui import page_setup

globals().update(page_setup())

st.subheader(T("🏟️ Kulüp Boşluk Analizi & Transfer Planı"))
st.markdown(
    T("Seçilen kulübün **mevcut oyuncularıyla kurabileceği en iyi 11** bulunur, en zayıf mevkiler (boşluklar) "
      "belirlenir ve bütçe içinde **hangi transferlerin takımı en çok iyileştireceği** MILP ile hesaplanır. Kulübün "
      "kendi oyuncuları maliyetsiz, dış oyuncular tahmini transfer bedelleriyle modele girer; kimin alınacağına ve "
      "kimin yedeğe düşeceğine model karar verir. Kararlar kenar çubuğundaki form ağırlığına göre güncel form ile "
      "oyuncunun kalıcı kalitesini birlikte dikkate alır.")
)

if not has_values:
    st.info(
        T("Transfer planı için piyasa değerleri gerekli (`data/market_values.csv`). Oluşturmak için: `python "
          "scripts/build_market_values.py`")
    )
else:
    clubs = sorted(df["Squad"].unique().tolist())
    p1, p2, p3 = st.columns([2, 1, 1])
    with p1:
        club = st.selectbox(
            T("Kulüp"), clubs, key="plan_club",
            index=clubs.index("Tottenham") if "Tottenham" in clubs else 0,
        )
    with p2:
        plan_formation = st.selectbox(
            T("Diziliş"), list(SquadOptimizer.FORMATIONS), key="plan_formation"
        )
    with p3:
        max_signings = st.slider(T("Maksimum Transfer Sayısı"), 1, 5, 2, key="plan_max_signings")
    q1, q2 = st.columns([3, 1])
    with q1:
        plan_budget_m = st.slider(T("Transfer Bütçesi (milyon €)"), 0, 300, 50, 5, key="plan_budget_m")
    with q2:
        max_signing_age = st.slider(T("Transferlerde Maks. Yaş"), 18, 36, 28, key="plan_max_signing_age")
    _roles = list(SquadOptimizer.FORMATIONS[plan_formation])
    priority_roles = st.multiselect(
        T("🎯 Mutlaka takviye edilecek mevkiler"), key="plan_priority_roles",
        options=_roles,
        format_func=lambda r: f"{h2h.ROLE_TR.get(r, r)} ({r})",
        help=T("Seçtiğin her mevkiye model mutlaka dışarıdan bir oyuncu alır (ör. taraftarın 'sol kanat, sağ bek, "
               "forvet ve 8 numara şart' dediği durum). Transfer sayısı en az seçilen mevki sayısı kadar olur; bütçe "
               "yetmezse plan bulunamaz, bütçeyi artır ya da mevki azalt. 8 numara için Merkez orta saha (CM) seç."),
        placeholder=T("Mevki seçin (ör. Sol kanat, Sağ bek)"),
    )
    if len(priority_roles) > max_signings:
        st.caption(T("Transfer sayısı {n}'e çıkarıldı (seçilen mevki sayısı).", n=len(priority_roles)))
    _own = cached_own_squad(data_key, score_mix, club)
    _own_names = dict(zip(_own["Player_ID"], _own["Player"] + " (" + _own["Min"].astype(int).astype(str) + " dk)"))
    unavailable_ids = st.multiselect(
        T("🚑 Kadroda sayılmayacak oyuncular (sakat / ayrıldı)"), key=f"plan_unavailable_{club}",
        options=list(_own_names),
        format_func=lambda pid: _own_names[pid],
        help=T("Veri, sakatlıkları ve sezon ortasında ayrılan oyuncuları her zaman bilemez. Burada seçtiğin "
               "oyuncular mevcut 11'e ve transfer sonrası 11'e alınmaz; o mevki transfer ihtiyacı olarak görünür. "
               "Süre filtresinin altında kalıp yine de kadroda sayılan oyuncular, kulübün en çok oynayanının "
               "dakikasının en az %{v}'i kadar oynamış olanlardır.",
               v=int(SquadOptimizer.OWN_SQUAD_MIN_SHARE * 100)),
        placeholder=T("Oyuncu seçin"),
    )
    r1, r2, r3 = st.columns([1, 2, 2])
    with r1:
        realistic = st.checkbox(
            T("🧭 Gerçekçi hedefler"), key="plan_realistic",
            value=True,
            help=T("Kulüp katsayısı = kadronun toplam piyasa değeri. Bir oyuncu, kulübünün değerinin belirlenen "
                   "oranından daha düşük değerli bir kulübe aday gösterilmez (31 yaş ve üstü için eşik en fazla "
                   "%{v}). Oyuncunun değeri ve bonservisi kulübün kadro değerinin sağdaki oranını geçemez. Kadro "
                   "değeri alıcının {star_gap:g} katı olan bir kulübün kilit oyuncusu (31 yaş altı) da aday olmaz.",
                   v=int(SquadOptimizer.VETERAN_STEP_DOWN * 100), star_gap=SquadOptimizer.STAR_GAP),
        )
    with r2:
        step_down_pct = st.slider(
            T("Kulüp seviyesi toleransı (%)"), 10, 100, int(SquadOptimizer.STEP_DOWN * 100), 5, key="plan_step_down_pct",
            disabled=not realistic,
            help=T("%50: bir oyuncu, en az mevcut kulübünün yarısı kadar değerli bir kulübe gider. Düşürdükçe daha "
                   "büyük kulüplerden oyuncu almak mümkün olur."),
        )
    with r3:
        max_share_pct = st.slider(
            T("En pahalı transfer (kadro değerinin %)"), 5, 30, int(SquadOptimizer.MAX_VALUE_SHARE * 100), 1, key="plan_max_share_pct",
            disabled=not realistic,
            help=T("Bir oyuncunun piyasa değeri ve tahmini bonservisi kulübün toplam kadro değerinin bu oranını "
                   "geçemez. Kulüplerin rekor transferleri genelde kadro değerinin %8-12'si civarındadır (~€260M "
                   "kadro için en fazla ~€30M)."),
        )
    s1, s2 = st.columns([1, 3])
    with s1:
        allow_sales = st.checkbox(
            T("💸 Oyuncu satışına izin ver"), key="plan_allow_sales",
            value=False,
            help=T("Model kulübün oyuncularını satıp gelirini bütçeye ekleyebilir. Bir oyuncu yalnızca satışı daha "
                   "iyi bir transferi finanse ediyorsa satılır."),
        )
    with s2:
        max_sales = st.slider(T("Maksimum Satış"), 1, 4, 2, key="plan_max_sales", disabled=not allow_sales)

    protected_ids = None
    if allow_sales:
        own = df[df["Squad"] == club].sort_values("Min%", ascending=False)
        id_to_name = dict(zip(own["Player_ID"], own["Player"] + " (%" + own["Min%"].round(0).astype(int).astype(str) + " dk)"))
        protected_ids = st.multiselect(
            T("🔒 Satışa kapalı oyuncular"), key=f"plan_protected_{club}",
            options=list(id_to_name),
            default=own.loc[own["Key_Player"], "Player_ID"].tolist(),
            format_func=lambda pid: id_to_name[pid],
            help=T("Varsayılan olarak kulübün kilit oyuncuları (takım dakikalarının ≥ %65'ini oynayanlar) korunur. "
                   "Satmak istemediğiniz başka oyuncuları ekleyin ya da satılabilir olanları çıkarın: model öneri "
                   "yapar, karar sizindir."),
            placeholder=T("Oyuncu seçin"),
        )

    # "Bu oyuncuyu istemiyorum": reddedilen adaylar oturumda tutulur, kulüp değişince sıfırlanır
    if st.session_state.get("plan_rejected_club") != club:
        st.session_state["plan_rejected_club"] = club
        st.session_state["plan_rejected"] = []
    rejected_ids = list(st.session_state.get("plan_rejected", []))

    plan_args = dict(
        protected_ids=tuple(protected_ids) if protected_ids is not None else None,
        formation=plan_formation,
        budget_eur=plan_budget_m * 1e6,
        cost_column=cost_col,
        max_signings=max_signings,
        max_signing_age=max_signing_age,
        allow_sales=allow_sales,
        max_sales=max_sales,
        realistic=realistic,
        step_down=step_down_pct / 100.0,
        max_value_share=max_share_pct / 100.0,
        style_weight=team_style_weight,
        priority_roles=tuple(priority_roles),
        unavailable_ids=tuple(unavailable_ids),
    )
    plan = cached_transfer_plan(data_key, score_mix, tuple(selected_leagues), club,
                                excluded_ids=tuple(rejected_ids), **plan_args)
    _low = plan.get("own_low_minutes", 0)
    st.caption(
        T("{club} kadrosu **{own_players} oyuncudan** oluşur", club=club, own_players=plan['own_players'])
        + (T("; bunların {low}'i süre filtresinin (≥ {min_mins} dk) altında ama kadroda sayılır (kulübün en çok "
             "oynayanının dakikasının en az %{v}'i kadar oynamış olmak şartıyla; az veriyle skorları ortalamaya "
             "yakındır)",
             low=_low, min_mins=min_mins, v=int(SquadOptimizer.OWN_SQUAD_MIN_SHARE * 100))
           if _low else "")
        + T(". Transfer hedefleri seçili liglerden ve süre filtresini geçen oyunculardan aranır; aynı kulüpten en "
            "fazla 1 oyuncu alınır.")
    )
    if plan.get("excluded_no_value"):
        st.caption(T("ℹ️ Seçili liglerde piyasa değeri bilinmeyen {excluded_no_value} oyuncu, maliyeti "
                     "hesaplanamadığı için transfer adayı yapılamadı.",
                     excluded_no_value=plan['excluded_no_value']))
    if realistic and plan.get("excluded_unrealistic", 0) > 0 and np.isfinite(plan.get("club_value_eur", np.nan)):
        st.caption(
            T("🧭 {club} kadro değeri: **{amount}**. Kulübün seviyesine göre gelmesi beklenmeyen "
              "**{excluded_unrealistic} oyuncu** aday listesinden çıkarıldı.",
              club=club, amount=fmt_value(plan['club_value_eur'] / 1e6),
              excluded_unrealistic=plan['excluded_unrealistic'])
        )

    base, after = plan["baseline"], plan["plan"]
    if base["status"] != "Optimal":
        st.error(
            T("{club} için bu dizilişte 11 kurulamadı (ör. süre filtresini geçen kaleci yok). Süre filtresini "
              "düşürmeyi deneyin.",
              club=club)
        )
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(T("Mevcut 11 (rol uyumlu skor)"), f"{base['avg_effective_score']}")
        if after["status"] == "Optimal":
            k2.metric(
                T("Transfer Sonrası 11"),
                f"{after['avg_effective_score']}",
                delta=f"{after['avg_effective_score'] - base['avg_effective_score']:+.1f}",
            )
            revenue_m = plan["sale_revenue_eur"] / 1e6
            net_m = plan["spent_eur"] / 1e6 - revenue_m
            k3.metric(
                T("Kasaya kalan") if net_m < 0 else T("Harcanan") + (" (net)" if revenue_m > 0 else ""),
                fmt_value(abs(net_m) if revenue_m > 0 else plan["spent_eur"] / 1e6),
                delta=(T("alım {amount} − satış {amount2}",
                         amount=fmt_value(plan['spent_eur'] / 1e6), amount2=fmt_value(revenue_m))
                       if revenue_m > 0 else T("{amount} kaldı",
                                               amount=fmt_value(plan_budget_m - plan['spent_eur'] / 1e6))),
                delta_color="off",
            )
            k4.metric(T("Transfer"), f"{len(plan['signings'])} / {max(max_signings, len(priority_roles))}")
        else:
            k2.metric(T("Transfer Sonrası 11"), "—")
            st.warning(T("Transfer planı bulunamadı. ")
                       + after.get("diagnosis", {}).get("message", T("Bütçeyi ya da kısıtları gevşetin.")))

        pc1, pc2 = st.columns(2)
        with pc1:
            st.plotly_chart(draw_tactical_pitch(base["squad"], True, T("Mevcut 11 · {club}", club=club), home_club=club, narrow=True))
        with pc2:
            if after["status"] == "Optimal":
                st.plotly_chart(draw_tactical_pitch(after["squad"], True, T("Transfer Sonrası 11 (★ = yeni)"), home_club=club,
                                                    narrow=True))

        deltas = plan.get("deltas", pd.DataFrame())
        if after["status"] == "Optimal" and not deltas.empty and deltas["Changed"].any():
            st.markdown(T("**📊 İyileşme nereden geliyor?**"))
            changed = deltas[deltas["Changed"]]
            step_labels = [
                f"{r.Role}: {'★ ' if r.New_Signing else ''}{r.After_Player}" for r in changed.itertuples()
            ]
            start = base["avg_effective_score"]
            end = after["avg_effective_score"]
            steps = (changed["Delta"] / 11.0).tolist()
            fig_delta = go.Figure(go.Waterfall(
                x=[T("Mevcut 11")] + step_labels + [T("Transfer Sonrası 11")],
                measure=["absolute"] + ["relative"] * len(steps) + ["total"],
                y=[start] + steps + [0],
                text=[f"{start:.1f}"] + [f"{v:+.1f}" for v in steps] + [f"{end:.1f}"],
                textposition="outside",
                customdata=[""] + [
                    T("{before_player} ({before_score:.1f}) → {after_player} ({after_score:.1f})<br>Mevkide "
                      "{delta:+.1f} puan → ortalamaya {v:+.1f}",
                      before_player=r.Before_Player, before_score=r.Before_Score, after_player=r.After_Player,
                      after_score=r.After_Score, delta=r.Delta, v=r.Delta / 11)
                    for r in changed.itertuples()
                ] + [""],
                hovertemplate="%{x}<br>%{customdata}<extra></extra>",
                increasing={"marker": {"color": "#22c55e"}},
                decreasing={"marker": {"color": "#ef4444"}},
                totals={"marker": {"color": "#3b82f6"}},
                connector={"line": {"color": "#64748b"}},
            ))
            lo = min(start, end, start + min(0.0, float(np.cumsum(steps).min())))
            hi = max(start, end, start + float(np.cumsum(steps).max()))
            fig_delta.update_layout(
                template="plotly_dark", height=380, showlegend=False,
                yaxis=dict(title=T("İlk 11 rol uyumlu ortalama skor"), range=[lo - 4, hi + 4]),
                margin=dict(l=40, r=20, t=20, b=40),
            )
            st.plotly_chart(fig_delta)
            st.caption(
                T("Her çubuk bir mevkideki değişimin ilk 11 ortalamasına katkısıdır (mevkideki fark ÷ 11). ★ yeni "
                  "transfer; yıldızsız çubuklar kadro içi yer değişikliğidir (ör. bir oyuncunun başka bir role "
                  "kayması). Kırmızı çubuk, o mevkide oyuncunun başka bir role kaydırılması nedeniyle yaşanan küçük "
                  "kayıptır; toplamda plan yine daha iyidir.")
            )

        if base["squad"]["Role_Fit"].le(0.5).any():
            st.caption(
                T("Mevcut 11'de skoru yarıya indirilmiş oyuncular, kadroda o rol için doğal oyuncu olmadığı için "
                  "zorunlu olarak yerleştirilmiştir (rol uygunluğu 0.5).")
            )

        g1, g2 = st.columns(2)
        with g1:
            st.markdown(T("**🔻 En zayıf mevkiler (boşluklar)**"))
            show_table(
                plan["gaps"][["Assigned_Role", "Player", "TM_Sub_Position", "Role_Fit",
                              "Effective_Score"]],
                hide_index=True,
            )
        with g2:
            st.markdown(T("**✍️ Önerilen transferler**"))
            if plan["signings"].empty:
                st.write(T("Bu bütçeyle mevcut 11'i iyileştiren bir transfer bulunamadı."))
            else:
                sg = plan["signings"].assign(Team_Style_Fit=(plan["signings"].get("Team_Style_Fit") * 100).round(0))
                player_table(
                    sg[["Assigned_Role", "Player", "Squad"]
                       + (["Importance_Label", "Contract_Label", "Contract_Source", "Est_Fee_M"] if use_contracts else ["Market_Value_M"])
                       + ["Effective_Score"] + (["Team_Style_Fit"] if team_style_weight else [])],
                    sg["Row_Key"], key="tbl_signings",
                    hide_index=True,
                )
            _cur = df[df["Is_Current_Club"]] if "Is_Current_Club" in df.columns else df
            _names = dict(zip(_cur["Player_ID"], _cur["Player"] + " (" + _cur["Squad"] + ")"))
            _opts = list(dict.fromkeys(rejected_ids + plan["signings"].get("Player_ID", pd.Series(dtype=str)).tolist()))
            if _opts:
                st.multiselect(
                    T("🚫 İstemediğim oyuncular"),
                    options=_opts, key="plan_rejected",
                    format_func=lambda pid: _names.get(pid, str(pid)),
                    help=T("Önerilen bir transferi beğenmediysen (gelmez, kulübü satmaz, tarzına uymaz) buraya ekle: "
                           "o oyuncu aday dışı kalır ve plan kalan adaylarla yeniden hesaplanır. Çıkarırsan geri "
                           "gelir. Liste kulüp değişince sıfırlanır."),
                    placeholder=T("Önerilen transferlerden seç"),
                )
            if not plan["sold"].empty:
                st.markdown(T("**💸 Satılanlar** (gelir bütçeye eklendi)"))
                sold = plan["sold"].assign(Sale_Value_M=(plan["sold"]["Sale_Value_EUR"] / 1e6).round(1))
                show_table(sold[["Player", "TM_Sub_Position", "Importance_Label", "Age", "Sale_Value_M"]], hide_index=True)
            if not plan["dropped"].empty:
                st.markdown(T("**↘️ İlk 11'den çıkanlar**"))
                show_table(
                    plan["dropped"][["Assigned_Role", "Player", "Effective_Score"]],
                    hide_index=True,
                )

        if after["status"] == "Optimal" and not plan["signings"].empty:
            st.markdown(T("**🔀 Alternatif planlar**"))
            if st.toggle(T("Plan B ve Plan C'yi hesapla"), key="plan_alts",
                         help=T("Aynı bütçe ve kısıtlarla, Plan A'daki isimler hiç kullanılmadan yeni bir plan (B), "
                                "sonra A ve B'deki isimler olmadan bir plan daha (C) kurulur. İlk tercih olmazsa "
                                "yedek seçenekler hazır olur. Hesap birkaç saniye sürer.")):
                alts = cached_alternative_plans(
                    data_key, score_mix, tuple(selected_leagues), club,
                    skip_ids=tuple(rejected_ids + plan["signings"]["Player_ID"].tolist()), **plan_args)
                all_plans = [("A", plan)] + [(chr(ord("B") + i), p) for i, p in enumerate(alts)]
                fee_col = "Est_Fee_M" if use_contracts else "Market_Value_M"
                rows = []
                for label, p in all_plans:
                    sg = p["signings"]
                    rows.append({
                        "Plan": f"Plan {label}",
                        T("Transferler"): ", ".join(f"{r.Player} ({r.Assigned_Role})" for r in sg.itertuples()),
                        T("Harcanan"): fmt_value(p["spent_eur"] / 1e6),
                        T("Skor"): p["plan"]["avg_effective_score"],
                        T("Fark"): round(p["plan"]["avg_effective_score"] - base["avg_effective_score"], 1),
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                    T("Transferler"): st.column_config.TextColumn(width="large"),
                    T("Skor"): st.column_config.NumberColumn(T("Transfer sonrası 11"), format="%.1f"),
                    T("Fark"): st.column_config.NumberColumn(T("Mevcut 11'e göre"), format="%+.1f")})
                if team_style_weight and any(p["plan"]["avg_effective_score"] > plan["plan"]["avg_effective_score"]
                                             for p in alts):
                    st.caption(T("Plan A seçilirken kenar çubuğundaki takım stili uyumu da hesaba katılır; tablodaki "
                                 "skor yalnızca oyuncu skorudur. Bu yüzden bir alternatif, skorda A'yı biraz "
                                 "geçebilir ama stil uyumu daha düşüktür."))
                if len(alts) < 2:
                    st.caption(T("Bu kısıtlarla daha fazla farklı plan kurulamadı (bütçe ya da aday sayısı yetmiyor)."))
                for label, p in all_plans[1:]:
                    with st.expander(T("Plan {label}: transferler ve 11", label=label)):
                        a1, a2 = st.columns([3, 2])
                        with a1:
                            sg = p["signings"]
                            player_table(
                                sg[["Assigned_Role", "Player", "Squad", "League", "Age", fee_col, "Effective_Score"]],
                                sg["Row_Key"], key=f"tbl_alt_{label}", hide_index=True)
                            if not p["sold"].empty:
                                st.caption(T("Satılanlar: ") + ", ".join(p["sold"]["Player"]))
                        with a2:
                            st.plotly_chart(draw_tactical_pitch(p["plan"]["squad"], True, T(
                                "Plan {label} (★ = yeni)",
                                label=label),
                                                                home_club=club, narrow=True), key=f"pitch_alt_{label}")
                st.caption(T("Planlar birbirinden tamamen farklı isimler kullanır; skor farkı küçükse ikinci tercih "
                             "neredeyse aynı iyileşmeyi sağlar demektir."))

        st.markdown(T("**📈 Bütçe–iyileşme eğrisi ve strateji karşılaştırması**"))
        strategies = {T("Mevcut ayarlar"): {}}
        if priority_roles:
            strategies[T("Zorunlu mevki olmadan (model seçsin)")] = {"priority_roles": ()}
        strategies[T("Sadece 23 yaş ve altı")] = {"max_signing_age": min(23, max_signing_age)}
        if not allow_sales:
            strategies[T("Satışa izin vererek")] = {"allow_sales": True}
        f1, f2 = st.columns([3, 1])
        with f1:
            chosen = st.multiselect(
                T("Karşılaştırılacak stratejiler"), list(strategies), default=[T("Mevcut ayarlar")], key="plan_strategies",
                help=T("Her strateji için transfer planı birkaç farklı bütçeyle yeniden çözülür. Örneğin taraftarın "
                       "istediği mevkileri zorunlu tutmanın skora maliyetini ya da gençlere yönelmenin bedelini "
                       "görürsün."),
                placeholder=T("Strateji seçin"))
        with f2:
            show_frontier = st.toggle(T("Eğriyi hesapla"), key="plan_frontier",
                                      help=T("Her strateji ve bütçe için plan yeniden çözülür; strateji başına "
                                             "yaklaşık 20-60 sn sürer."))
        if show_frontier and chosen:
            _b = plan_budget_m if plan_budget_m > 0 else 20
            budgets = tuple(sorted({0.0} | {round(_b * k) * 1e6 for k in (0.25, 0.5, 1.0, 1.5, 2.0)}))
            fig_f = go.Figure()
            fig_f.add_hline(y=base["avg_effective_score"], line_dash="dot", line_color="#64748b",
                            annotation_text=T("Mevcut 11"), annotation_position="bottom right")
            tables = []
            for i, name in enumerate(chosen):
                args = {**plan_args, **strategies[name]}
                fr = cached_transfer_frontier(data_key, score_mix, tuple(selected_leagues), club, budgets,
                                              excluded_ids=tuple(rejected_ids), **args)
                ok = fr[fr["Score"].notna()]
                color = ["#3b82f6", "#f59e0b", "#22c55e", "#ec4899"][i % 4]
                fig_f.add_trace(go.Scatter(
                    x=ok["Spent_M"], y=ok["Score"], mode="lines+markers", name=name,
                    line=dict(color=color),
                    marker=dict(size=11, color=[color if e else "rgba(0,0,0,0)" for e in ok["Efficient"]],
                                line=dict(color=color, width=2)),
                    customdata=np.c_[ok["Budget_M"], ok["Delta"], ok["Signings"].replace("", T("transfer yok"))],
                    hovertemplate=(T("Bütçe €%{customdata[0]:.0f}M · harcanan €%{x:.1f}M<br>Skor %{y:.1f} "
                                     "(%{customdata[1]:+.1f})<br>%{customdata[2]}<extra>") + name + "</extra>"),
                ))
                tables.append(fr.assign(**{T("Strateji"): name}))
            fig_f.update_layout(
                template="plotly_dark", height=420, legend=dict(orientation="h", y=-0.2),
                xaxis=dict(title=T("Harcanan (milyon €, satış geliri düşülmüş)")),
                yaxis=dict(title=T("Transfer sonrası 11 (rol uyumlu skor)")),
                margin=dict(l=40, r=20, t=20, b=40),
            )
            st.plotly_chart(fig_f, key="plan_frontier_chart")
            ft = pd.concat(tables, ignore_index=True)
            st.dataframe(
                ft[[T("Strateji"), "Budget_M", "Spent_M", "Score", "Delta", "Signings", "Efficient"]].rename(columns={
                    "Budget_M": T("Bütçe"), "Spent_M": T("Harcanan"), "Score": T("Skor"), "Delta": T("Fark"),
                    "Signings": T("Transferler"), "Efficient": T("Verimli")}),
                hide_index=True, width="stretch", column_config={
                    T("Bütçe"): st.column_config.NumberColumn(format="€%.0fM"),
                    T("Harcanan"): st.column_config.NumberColumn(format="€%.1fM"),
                    T("Skor"): st.column_config.NumberColumn(format="%.1f"),
                    T("Fark"): st.column_config.NumberColumn(T("Mevcut 11'e göre"), format="%+.1f"),
                    T("Transferler"): st.column_config.TextColumn(width="large")})
            st.caption(
                T("Dolu nokta verimli plandır: daha az harcayıp aynı ya da daha iyi skora ulaşan başka bir plan "
                  "yoktur. İçi boş nokta verimsizdir (daha ucuz bir plan en az onun kadar iyi). Eğri düzleştiği "
                  "yerde fazla bütçe kadroyu pek iyileştirmiyor demektir. Boş satır: o bütçeyle kısıtlar sağlanamadı.")
            )

        if team_style().available and team_style().profile(club).size:
            with st.expander(T("🎨 {club} oyun stili ve stile en yakın takımlar", club=club)):
                ts = team_style()
                prof = ts.profile(club)
                labels = {f: T(lab) for f, (lab, _) in TEAM_STYLE_FEATURES.items()}
                zrow = pd.DataFrame({
                    T("Özellik"): [labels[f] for f in labels],
                    T("Değer"): [prof[f] for f in labels],
                    T("Lig içi z"): [prof[f"z_{f}"] for f in labels],
                })
                s1, s2 = st.columns([2, 3])
                with s1:
                    st.dataframe(zrow, hide_index=True, width="stretch", column_config={
                        T("Değer"): st.column_config.NumberColumn(format="%.2f"),
                        T("Lig içi z"): st.column_config.NumberColumn(format="%+.1f")})
                with s2:
                    tw = ts.twins(club, 12)
                    tw = tw.assign(**{T("Uyum"): (tw["Style_Fit"] * 100).round(0),
                                      T("Lig"): tw["League_Folder"].map(lambda f: LEAGUE_FOLDER_NAMES.get(f, f))})
                    st.dataframe(tw[["Squad", T("Lig"), "Poss", "xG_Share", T("Uyum")]].rename(
                        columns={"Squad": T("Takım"), "Poss": T("Topa sahip olma %"), "xG_Share": T("xG payı")}),
                        hide_index=True, width="stretch", column_config={
                            T("xG payı"): st.column_config.NumberColumn(format="%.2f")})
                st.caption(
                    T("Profil, takımın kendi ligine göre konumudur (z: lig ortalamasından kaç standart sapma). "
                      "Böylece ligindeki rakipleri kapanıp savunma yapan, topa sahip olan takımlar ligin "
                      "seviyesinden bağımsız olarak eşleşir. Uyum 0-100; kaynak FotMob takım istatistikleri.")
                    + (T(" Kenar çubuğundaki takım stili ağırlığı açıkken bu takımlardan gelen adaylar transfer "
                         "planında hafifçe öne çıkar.") if team_style_weight else "")
                )

        st.markdown(T("**🔎 Boşluk başına alternatif adaylar** (bütçeye sığan, mevcut oyuncudan daha iyi)"))
        for key, cand in plan["candidates"].items():
            role, row_key = key.split("|", 1)
            current = plan["gaps"][plan["gaps"]["Row_Key"] == row_key].iloc[0]
            with st.expander(
                T("{role} · şu an: {player} ({effective_score})",
                  role=role, player=current['Player'], effective_score=current['Effective_Score'])
            ):
                if cand.empty:
                    st.write(T("Bütçeye sığan daha iyi bir aday yok."))
                else:
                    cv = cand.assign(Team_Style_Fit=(cand.get("Team_Style_Fit") * 100).round(0))
                    player_table(
                        cv[["Player", "Squad", "League", "Age", "TM_Sub_Position", "Market_Value_M"]
                           + (["Contract_Label", "Contract_Source", "Est_Fee_M"] if use_contracts else [])
                           + ["Effective_Score", "Improvement"] + (["Team_Style_Fit"] if team_style_weight else [])],
                        cv["Row_Key"], key=f"tbl_cand_{role}_{current['Row_Key']}",
                        hide_index=True,
                    )

        st.caption(
            T("Varsayımlar: Maaşlar modele dahil değildir. ")
            + (T("Satış kararlarında model yalnızca ilk 11'in gücüne bakar; kadro derinliği ve oyuncunun varlık "
                 "değeri hesaba katılmaz, bu yüzden satış sayısını sınırlı tutun. ") if allow_sales else "")
            + T("Maliyet olarak ")
            + (T("sözleşme durumuna göre tahmini bedel (2027 yazında bedelsiz: değerin %15'i, son yılı: %60'ı, veri "
                 "tarihinden sonra kulüp değiştiren: en az ×1.2) ")
               if use_contracts else T("Transfermarkt piyasa değeri "))
            + T("kullanılır; gerçek bonservis bedeli farklı olabilir.")
        )
