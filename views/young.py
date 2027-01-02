"""Genç Yetenekler sayfası: yaşıtlarına göre sıralama, form eğilimi, forma payı, değer."""
from ui import page_setup

globals().update(page_setup())

import talent  # noqa: E402

st.subheader(T("🌱 Genç Yetenekler"))
st.markdown(
    T("Genç oyuncular **kendi yaşıtlarıyla** kıyaslanır: 19 yaşındaki bir stoper, 30 yaşındaki stoperlerle değil "
      "aynı roldeki gençlerle sıralanır. **Genç Yetenek Göstergesi** = 0,6 × yaş grubu sıralaması + 0,2 × form "
      "eğilimi (son haftalardaki skor değişimi) + 0,2 × forma payı (hocanın verdiği süre).")
)
st.caption(T("Tek sezonluk veriyle gelecekteki gelişim tahmin edilemez; gösterge bugünkü durumun özetidir, "
             "potansiyel tahmini değildir."))

f1, f2, f3, f4 = st.columns([1, 1, 1, 2])
with f1:
    max_age_y = st.slider(T("Maksimum yaş"), 17, 23, 21, key="young_age")
with f2:
    min_min_y = st.slider(T("Minimum dakika"), int(min_mins), 1500, max(600, int(min_mins)), 30, key="young_min",
                          help=T("Kenar çubuğundaki süre filtresinin altına inemez."))
with f3:
    max_val_y = st.slider(T("Maks. piyasa değeri (milyon €)"), 1, 100, 100, 1, key="young_value",
                          help=T("100: sınır yok. Değeri bilinmeyen oyuncular her zaman listede kalır."))
with f4:
    role_codes = [g for g in ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"] if g in set(df["Score_Group"])]
    roles_y = st.multiselect(T("Rol"), role_codes, format_func=lambda g: ROLE_GROUP_LABELS.get(g, g),
                             placeholder=T("Tüm roller"), key="young_roles")

_preds = cached_value_model(data_key).predictions if has_values else None
young = talent.young_talents(
    df, cached_history(), max_age=max_age_y, min_minutes=min_min_y,
    max_value_eur=None if max_val_y >= 100 else max_val_y * 1e6, roles=roles_y or None,
    leagues=list(selected_leagues), predictions=_preds,
)

if young.empty:
    st.info(T("Bu filtrelerle genç oyuncu bulunamadı."))
    st.stop()

st.markdown(T("**{n} genç oyuncu** · göstergeye göre sıralı", n=len(young)))
yv = young.head(40).copy()
yv["Min_Share"] = pd.to_numeric(yv.get("Min%"), errors="coerce").round(0)
show_cols = ["Player", "Squad", "League", "Score_Group", "Age", "Min", "OptiScout_Score", "Age_Group_Pct",
             "Form_Trend", "Min_Share", "Talent_Index"] + (["Market_Value_M", "Pred_Value_M"] if has_values else [])
player_table(
    yv[[c for c in show_cols if c in yv.columns]], yv["Row_Key"], key="tbl_young", hide_index=True,
    column_config={
        "Talent_Index": st.column_config.ProgressColumn(T("Gösterge"), min_value=0, max_value=100, format="%.0f"),
        "Age_Group_Pct": st.column_config.NumberColumn(T("Yaş grubu %"), format="%.0f",
                                                       help=T(
                                                           "Aynı rol ve yaş grubundaki oyuncular arasında yüzdelik")),
        "Form_Trend": st.column_config.NumberColumn(T("Form eğilimi"), format="%+.1f",
                                                    help=T("Veri geçmişindeki ilk ve son anlık görüntü arasındaki "
                                                           "OptiScout değişimi. Arada en az 90 yeni dakika "
                                                           "oynamayanda boştur.")),
        "Min_Share": st.column_config.NumberColumn(T("Forma payı %"), format="%.0f"),
    },
)
st.caption(T("👤 Profil için satırın solundaki kutuya tıkla; profilden ⭐ ile izleme listesine ekleyebilirsin."))

# Yaş - skor haritası
fig = px.scatter(
    young.head(150), x="Age", y="OptiScout_Score", color="Score_Group", size="Min",
    hover_name="Player", hover_data={"Squad": True, "Talent_Index": True, "Score_Group": False},
    template="plotly_dark", height=480,
    labels={"Age": T("Yaş"), "OptiScout_Score": "OptiScout", "Score_Group": T("Rol"), "Talent_Index": T("Gösterge"),
            "Squad": T("Kulüp")},
    title=T("Yaş - OptiScout (nokta büyüklüğü: dakika)"),
)
fig.for_each_trace(lambda t: t.update(name=ROLE_GROUP_LABELS.get(t.name, t.name)))
_add_point_labels(fig, young.head(150).sort_values("Talent_Index", ascending=False), "Age", "OptiScout_Score",
                  "Player", max_labels=12)
st.plotly_chart(fig, key="young_scatter")
