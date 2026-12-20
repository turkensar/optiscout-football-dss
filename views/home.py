"""Ana Sayfa: özet kartlar, hızlı oyuncu arama, formda oyuncular, fırsatlar ve gençler."""
from ui import page_setup

globals().update(page_setup())

st.title("⚽ OptiScout")
st.markdown(
    "Oyuncu izleme (scouting) ve kadro optimizasyonu için karar destek sistemi: rol bazlı yüzdelik "
    "skorlar, stil + seviye benzerliği, piyasa değeri modeli ve doğrusal programlama (MILP) ile "
    "en iyi 11 ve transfer planı."
)

# ---- Özet kartlar
_v = load_data_versions()
cur = filtered_df[filtered_df["Is_Current_Club"]] if "Is_Current_Club" in filtered_df.columns else filtered_df
k1, k2, k3, k4 = st.columns(4)
k1.metric("Lig", f"{filtered_df['League'].nunique()}")
k2.metric("Oyuncu", f"{cur['Player_ID'].nunique():,}".replace(",", "."),
          help=f"Süre filtresini (≥ {min_mins} dk) geçen, seçili liglerdeki oyuncular.")
k3.metric("Piyasa değeri kapsamı", f"%{cur['Market_Value_EUR'].notna().mean() * 100:.0f}" if has_values else "—")
_live = _v.get("transfermarkt_live", {})
k4.metric("Son veri güncellemesi", _v.get("big5_updated", "—"),
          delta=f"güncel TM değeri: {len(_live)} lig" if _live else None, delta_color="off")

# ---- Hızlı arama
_pool = cur.sort_values("OptiScout_Score", ascending=False)
_labels = dict(zip(_pool["Row_Key"], _pool["Player"] + " · " + _pool["Squad"]))


def _search_changed():
    # Seçim kutusu temizlenir (geri dönünce yeniden yönlendirmesin), profil açılır
    key = st.session_state.get("home_search")
    st.session_state["home_search"] = None
    if key:
        st.session_state["profile_key"] = key
        st.session_state["_goto_profile"] = True


st.selectbox("🔎 Oyuncu ara", [None] + list(_labels), index=0, on_change=_search_changed,
             format_func=lambda k: "Bir oyuncu yazın…" if k is None else _labels.get(k, k), key="home_search")
if st.session_state.pop("_goto_profile", False):
    st.switch_page(PROFILE_PAGE)

st.markdown("---")
c1, c2, c3 = st.columns(3)
cols = ["Player", "Squad", "Age", "OptiScout_Score"]

with c1:
    st.markdown("**🔥 Formda oyuncular**")
    st.caption("En yüksek OptiScout; en az ~10 tam maç (güven %100).")
    conf = cur["Score_Confidence"] if "Score_Confidence" in cur.columns else 100
    hot = cur[conf >= 100].nlargest(8, "OptiScout_Score")
    player_table(hot[cols], hot["Row_Key"], key="tbl_home_hot", hide_index=True)

with c2:
    st.markdown("**💎 Öne çıkan fırsatlar**")
    st.caption("Rolünde ilk %25, piyasa değeri performansına göre tahminin en altında kalanlar.")
    if has_values:
        vm = cached_value_model(data_key)
        opp = vm.opportunities(min_value_eur=1e6, max_age=27, leagues=list(selected_leagues), top_n=8)
        if opp.empty:
            st.caption("Bu filtrelerle fırsat bulunamadı.")
        else:
            player_table(opp[["Player", "Market_Value_M", "Pred_Value_M", "OptiScout_Score"]],
                         opp["Row_Key"], key="tbl_home_opps", hide_index=True)
    else:
        st.caption("Piyasa değeri verisi yok.")

with c3:
    st.markdown("**🌱 Genç yetenekler**")
    st.caption("21 yaş ve altı, en az 600 dakika, en yüksek OptiScout.")
    young = cur[(cur["Age"] <= 21) & (cur["Min"] >= 600)].nlargest(8, "OptiScout_Score")
    player_table(young[cols], young["Row_Key"], key="tbl_home_young", hide_index=True)

st.caption("👤 Bir oyuncunun profilini açmak için satırın solundaki kutuya tıkla. Ayrıntılı arama ve "
           "filtreler: Oyuncu Keşfi; kadro kurma: En İyi 11 ve Transfer Planlayıcı.")
