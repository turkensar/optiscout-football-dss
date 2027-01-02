"""İzleme Listesi sayfası: takip edilen oyuncular, notlar, etiketler, dışa / içe aktarma."""
from ui import page_setup

globals().update(page_setup())

import watchlist as wlm  # noqa: E402

st.subheader(T("⭐ İzleme Listem"))
st.caption(
    T("Oyuncuları profil sayfasındaki ⭐ düğmesiyle eklersin. Liste bu tarayıcı oturumunda tutulur: sayfayı "
      "yenilemeden önce **JSON olarak indir**, sonra buradan geri yükle (uygulama sunucusunda kalıcı bir kayıt alanı "
      "yok).")
)

wl = st.session_state.setdefault("watchlist", {})

up_col, down_col = st.columns([2, 3])
with up_col:
    uploaded = st.file_uploader(T("İzleme listesi yükle (JSON)"), type=["json"], key="wl_upload")
    if uploaded is not None and st.session_state.get("wl_upload_done") != uploaded.file_id:
        try:
            st.session_state["watchlist"] = wl = wlm.merge(wl, wlm.from_json(uploaded.getvalue().decode("utf-8")))
            st.session_state["wl_upload_done"] = uploaded.file_id
            st.success(T("Liste yüklendi ve mevcut listeyle birleştirildi."))
        except ValueError as exc:
            st.error(T(str(exc)))

if not wl:
    st.info(T("Liste boş. Bir oyuncunun profilini aç ve ⭐ İzleme listesine ekle düğmesine bas."))
    st.stop()

table = wlm.resolve(wl, df)
missing = table[table["Missing"]] if "Missing" in table else table.iloc[0:0]
found = table[~table["Missing"]].copy() if "Missing" in table else table

with down_col:
    st.download_button(T("⬇️ Listeyi indir (JSON)"), wlm.to_json(wl), file_name="optiscout_izleme_listesi.json",
                       mime="application/json", key="wl_dl_json")
    if not found.empty:
        csv_cols = [c for c in ["Player", "Squad", "League", "Age", "Score_Group", "Min", "OptiScout_Score",
                                "Market_Value_M", "Contract_Label", "Note", "Tags", "Added"] if c in found.columns]
        st.download_button(T("⬇️ Tablo olarak indir (CSV)"), found[csv_cols].to_csv(index=False).encode("utf-8-sig"),
                           file_name="optiscout_izleme_listesi.csv", mime="text/csv", key="wl_dl_csv")

if not found.empty:
    st.markdown(T("**{n} oyuncu** · notları ve etiketleri tabloda düzenleyip **Kaydet**'e bas", n=len(found)))
    ed = found[["WL_Key", "Player", "Squad", "League", "Age", "Score_Group", "Min", "OptiScout_Score"]
               + (["Market_Value_M"] if "Market_Value_M" in found.columns else [])
               + ["Note", "Tags", "Added"]].copy()
    ed["Score_Group"] = ed["Score_Group"].map(lambda g: ROLE_GROUP_LABELS.get(g, g))
    ed.insert(0, "Remove", False)
    edited = st.data_editor(
        ed, hide_index=True, width="stretch", key="wl_editor",
        disabled=[c for c in ed.columns if c not in ("Remove", "Note", "Tags")],
        column_order=[c for c in ed.columns if c != "WL_Key"],
        column_config={
            "Remove": st.column_config.CheckboxColumn(T("Çıkar"), width="small"),
            "Player": T("Oyuncu"), "Squad": T("Kulüp"), "League": T("Lig"), "Age": st.column_config.NumberColumn(T("Yaş"), format="%d"),
            "Score_Group": T("Rol"), "Min": T("Dakika"), "OptiScout_Score": st.column_config.NumberColumn("OptiScout", format="%.1f"),
            "Market_Value_M": st.column_config.NumberColumn(T("Piyasa Değeri"), format="€%.1fM"),
            "Note": st.column_config.TextColumn(T("Not"), width="large"),
            "Tags": st.column_config.TextColumn(T("Etiketler"), help=T("Virgülle ayır: ör. sol bek, genç, ucuz")),
            "Added": T("Eklenme"),
        },
    )
    b1, b2 = st.columns([1, 4])
    if b1.button(T("💾 Kaydet"), key="wl_save"):
        new = dict(wl)
        for _, r in edited.iterrows():
            key = r["WL_Key"]
            if r["Remove"]:
                new = wlm.remove(new, key)
            else:
                tags = [t.strip() for t in str(r["Tags"] or "").split(",") if t.strip()]
                new = wlm.add(new, key, note=str(r["Note"] or ""), tags=tags)
                new[key]["note"] = str(r["Note"] or "")  # boş not da kaydedilsin
        st.session_state["watchlist"] = new
        st.rerun()

    _key_to_row = dict(zip(found["WL_Key"], found["Row_Key"]))

    def _open_changed():
        k = st.session_state.get("wl_open")
        st.session_state["wl_open"] = None  # geri dönünce yeniden yönlendirmesin
        if k:
            st.session_state["profile_key"] = _key_to_row.get(k, k)
            st.session_state["_goto_profile"] = True

    st.selectbox(T("👤 Profilini aç"), [None] + found["WL_Key"].tolist(), key="wl_open", on_change=_open_changed,
                 format_func=lambda k: T("Oyuncu seç…") if k is None else
                 f"{wl.get(k, {}).get('player', k)} · {wl.get(k, {}).get('squad', '')}")
    if st.session_state.pop("_goto_profile", False):
        st.switch_page(PROFILE_PAGE)

if not missing.empty:
    st.warning(T("Güncel veride bulunamayan oyuncular (süre filtresinin altında kalmış, ligi seçili değil ya da "
                 "kulübünden ayrılmış olabilir): ") + ", ".join(missing["Player"].astype(str)))
