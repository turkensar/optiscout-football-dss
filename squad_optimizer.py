import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.optimize import Bounds, LinearConstraint, milp

from i18n import T


# Transfermarkt alt mevkileri (sub_position) -> taktik rol uygunluk katsayısı.
# 1.0 = doğal rolü, < 1.0 = oynayabilir ama skoru o oranda indirimli sayılır.
ROLE_FIT = {
    "GK":  {"Goalkeeper": 1.0},
    "CB":  {"Centre-Back": 1.0, "Defensive Midfield": 0.85},
    "LB":  {"Left-Back": 1.0, "Right-Back": 0.85, "Left Midfield": 0.85},
    "RB":  {"Right-Back": 1.0, "Left-Back": 0.85, "Right Midfield": 0.85},
    "LWB": {"Left-Back": 1.0, "Left Midfield": 1.0, "Left Winger": 0.9, "Right-Back": 0.8},
    "RWB": {"Right-Back": 1.0, "Right Midfield": 1.0, "Right Winger": 0.9, "Left-Back": 0.8},
    "DM":  {"Defensive Midfield": 1.0, "Central Midfield": 0.9, "Centre-Back": 0.8},
    "CM":  {"Central Midfield": 1.0, "Defensive Midfield": 0.9, "Attacking Midfield": 0.9},
    "AM":  {"Attacking Midfield": 1.0, "Second Striker": 0.9, "Central Midfield": 0.85,
            "Left Winger": 0.85, "Right Winger": 0.85},
    "LM":  {"Left Midfield": 1.0, "Left Winger": 1.0, "Right Midfield": 0.9, "Right Winger": 0.85,
            "Left-Back": 0.8},
    "RM":  {"Right Midfield": 1.0, "Right Winger": 1.0, "Left Midfield": 0.9, "Left Winger": 0.85,
            "Right-Back": 0.8},
    "LW":  {"Left Winger": 1.0, "Left Midfield": 0.95, "Right Winger": 0.9,
            "Attacking Midfield": 0.8, "Second Striker": 0.8},
    "RW":  {"Right Winger": 1.0, "Right Midfield": 0.95, "Left Winger": 0.9,
            "Attacking Midfield": 0.8, "Second Striker": 0.8},
    "ST":  {"Centre-Forward": 1.0, "Second Striker": 0.95, "Left Winger": 0.8, "Right Winger": 0.8},
}

# Alt mevkisi bilinmeyen oyuncular (Transfermarkt eşleşmesi yok) için FBref ana
# mevkisinden türetilen roller. Rolü kesin bilinmediği için katsayı 0.9.
FALLBACK_ROLES = {
    "GK": {"GK": 1.0},
    "DF": {"CB": 0.9, "LB": 0.9, "RB": 0.9, "LWB": 0.9, "RWB": 0.9},
    "MF": {"DM": 0.9, "CM": 0.9, "AM": 0.9, "LM": 0.9, "RM": 0.9},
    "FW": {"ST": 0.9, "LW": 0.9, "RW": 0.9},
}
SECONDARY_FALLBACK_FACTOR = 0.85

# Bekin ters kanatta oynaması: kanat oyuncularının aksine (ters ayaklı kanat yaygındır)
# bekler nadiren taraf değiştirir. Oyuncunun kullandığı ayak hedef tarafla uyumluysa
# (sağ ayaklı sol bek -> sağ bek) ROLE_FIT'teki değer kalır, değilse bu cezaya iner.
CROSS_SIDE_FULLBACK_FIT = 0.6
FULLBACK_SIDE = {"Left-Back": "left", "Right-Back": "right"}
ROLE_SIDE = {"LB": "left", "LWB": "left", "RB": "right", "RWB": "right"}

ROLE_GROUP = {
    "GK": "GK", "CB": "DF", "LB": "DF", "RB": "DF", "LWB": "DF", "RWB": "DF",
    "DM": "MF", "CM": "MF", "AM": "MF", "LM": "MF", "RM": "MF",
    "LW": "FW", "RW": "FW", "ST": "FW",
}
ROLE_ORDER = ["GK", "RB", "RWB", "CB", "LB", "LWB", "DM", "CM", "RM", "AM", "LM", "RW", "ST", "LW"]


def _fmt_eur(v: float) -> str:
    """€21.9M / €28K biçiminde kısa tutar."""
    return f"€{v / 1e6:,.1f}M" if abs(v) >= 1e6 else f"€{v / 1e3:,.0f}K"


class SquadOptimizer:
    # Her formasyon, Transfermarkt alt mevkilerine dayanan rol kotalarıyla tanımlanır.
    FORMATIONS = {
        "4-3-3":   {"GK": 1, "LB": 1, "CB": 2, "RB": 1, "DM": 1, "CM": 2, "LW": 1, "RW": 1, "ST": 1},
        "4-2-3-1": {"GK": 1, "LB": 1, "CB": 2, "RB": 1, "DM": 2, "AM": 1, "LW": 1, "RW": 1, "ST": 1},
        "4-4-2":   {"GK": 1, "LB": 1, "CB": 2, "RB": 1, "CM": 2, "LM": 1, "RM": 1, "ST": 2},
        "3-5-2":   {"GK": 1, "CB": 3, "LWB": 1, "RWB": 1, "DM": 1, "CM": 2, "ST": 2},
        "3-4-3":   {"GK": 1, "CB": 3, "LWB": 1, "RWB": 1, "CM": 2, "LW": 1, "RW": 1, "ST": 1},
    }

    # Transfer gerçekçiliği (kulüp ve oyuncu katsayıları):
    # 1) Oyuncu, kulübünün kadro değerinin en az STEP_DOWN katı değerindeki bir kulübe gider
    #    (Rennes'in sol beki Alanyaspor'a gitmez). Kariyerinin sonundaki oyuncular daha kolay
    #    alt seviyeye iner: VETERAN_AGE ve üstü için eşik VETERAN_STEP_DOWN.
    # 2) Oyuncunun değeri, alıcı kulübün toplam kadro değerinin MAX_VALUE_SHARE katını, tahmini
    #    bonservisi de aynı oranı geçemez. Kulüplerin rekor transferleri kadro değerlerinin
    #    ~%8-12'si civarındadır (ör. ~€260M kadro -> en fazla ~€32M'lık oyuncu / bonservis).
    # 3) Çok daha zengin bir kulübün (kadro değeri alıcının STAR_GAP katı ve üstü) kilit oyuncusu,
    #    kariyerinin sonunda değilse alt seviyedeki kulübe gelmez (Roma'nın golcüsü Fenerbahçe'ye).
    # Değeri bilinmeyen kulüp veya oyuncu için kural uygulanmaz.
    STEP_DOWN = 0.5
    VETERAN_AGE = 31
    VETERAN_STEP_DOWN = 0.35
    MAX_VALUE_SHARE = 0.12
    STAR_GAP = 1.5

    def __init__(self, df: pd.DataFrame, score_column: str = "OptiScout_Score",
                 own_pool: pd.DataFrame = None):
        """score_column: modelin maksimize ettiği skor (OptiScout ya da form + kalıcı kalite
        karışımı olan Decision_Score).

        own_pool: süre filtresi uygulanmamış (ya da daha düşük eşikli) oyuncu havuzu. Verilirse
        kulübün mevcut kadrosu bu havuzdan tamamlanır: süre filtresine takılan kendi oyuncuları
        da mevcut 11'e aday olur (`Low_Minutes` = True). Transfer adayları yine yalnızca `df`'ten
        (süre filtresini geçen oyunculardan) gelir.
        """
        self.df = df.copy()
        self.score_column = score_column if score_column in df.columns else "OptiScout_Score"
        self.own_pool = own_pool

    @staticmethod
    def _current(frame: pd.DataFrame) -> pd.DataFrame:
        """Sezon içinde ayrıldığı kulübün satırlarını atar (Is_Current_Club yoksa hepsi kalır)."""
        if "Is_Current_Club" in frame.columns:
            return frame[frame["Is_Current_Club"].fillna(True).astype(bool)]
        return frame

    # Süre filtresinin altındaki kendi oyuncusu, kulübün en çok oynayan oyuncusunun dakikasının en az
    # bu oranı kadar oynamışsa kadroda sayılır (~2 tam maç). Sezonun çoğunu sakat geçiren ya da
    # sezon başında 1 maç oynayıp ayrılan oyuncu mevcut 11'i olduğundan güçlü göstermesin.
    OWN_SQUAD_MIN_SHARE = 0.15

    def own_squad(self, club: str, unavailable_ids: list = None) -> pd.DataFrame:
        """Kulübün güncel kadrosu: süre filtresini geçenler + (own_pool verilmişse) az oynayanlar.
        unavailable_ids: kullanıcının "sakat / ayrıldı" diye çıkardığı oyuncular."""
        own = self._current(self.df[self.df["Squad"] == club]).assign(Low_Minutes=False)
        if self.own_pool is not None and not self.own_pool.empty:
            extra = self._current(self.own_pool[self.own_pool["Squad"] == club])
            floor = self.OWN_SQUAD_MIN_SHARE * float(extra["Min"].max() if not extra.empty else 0)
            extra = extra[(~extra["Row_Key"].isin(own["Row_Key"])) & (extra["Min"] >= floor)]
            if not extra.empty:
                extra = extra.reindex(columns=own.columns.drop("Low_Minutes")).assign(Low_Minutes=True)
                own = pd.concat([own, extra], ignore_index=True)
        if unavailable_ids:
            own = own[~own["Player_ID"].isin(list(unavailable_ids))]
        return own.reset_index(drop=True)

    def club_value(self, club: str) -> float:
        rows = self.df.loc[self.df["Squad"] == club]
        if "Club_Value_EUR" in rows.columns and rows["Club_Value_EUR"].notna().any():
            return float(rows["Club_Value_EUR"].dropna().iloc[0])
        if "Market_Value_EUR" in rows.columns and rows["Market_Value_EUR"].notna().any():
            return float(rows.drop_duplicates("Player_ID")["Market_Value_EUR"].sum())
        return float("nan")

    def realistic_target_mask(self, ext: pd.DataFrame, buyer_value: float,
                              step_down: float = None, max_value_share: float = None,
                              cost_column: str = None) -> pd.Series:
        """Alıcı kulübe gerçekçi olarak gelebilecek dış oyuncular (True)."""
        step_down = self.STEP_DOWN if step_down is None else step_down
        max_value_share = self.MAX_VALUE_SHARE if max_value_share is None else max_value_share
        ok = pd.Series(True, index=ext.index)
        if not np.isfinite(buyer_value) or buyer_value <= 0:
            return ok
        if "Club_Value_EUR" in ext.columns:
            seller = ext["Club_Value_EUR"]
        else:
            totals = self.df.drop_duplicates("Player_ID").groupby("Squad")["Market_Value_EUR"].sum()
            seller = ext["Squad"].map(totals)
        veteran = ext["Age"] >= self.VETERAN_AGE
        threshold = np.where(veteran, min(step_down, self.VETERAN_STEP_DOWN), step_down)
        ok &= ~(seller.notna() & (buyer_value < threshold * seller))
        if "Market_Value_EUR" in ext.columns:
            value = ext["Market_Value_EUR"]
            ok &= ~(value.notna() & (value > max_value_share * buyer_value))
        if cost_column and cost_column != "Market_Value_EUR" and cost_column in ext.columns:
            fee = ext[cost_column]
            ok &= ~(fee.notna() & (fee > max_value_share * buyer_value))
        if "Key_Player" in ext.columns:
            key = ext["Key_Player"].fillna(False).astype(bool)
            ok &= ~(key & ~veteran & seller.notna() & (seller >= self.STAR_GAP * buyer_value))
        return ok

    @staticmethod
    def eligible_roles(row) -> dict:
        """Bir oyuncunun oynayabileceği roller ve uygunluk katsayıları."""
        sub = row.get("TM_Sub_Position")
        if isinstance(sub, str) and sub:
            roles = {role: fits[sub] for role, fits in ROLE_FIT.items() if sub in fits}
            natural_side = FULLBACK_SIDE.get(sub)
            if natural_side:
                foot = str(row.get("TM_Foot") or "").lower()
                for role, side in ROLE_SIDE.items():
                    if role in roles and side != natural_side and foot not in (side, "both"):
                        roles[role] = min(roles[role], CROSS_SIDE_FULLBACK_FIT)
            return roles
        roles = dict(FALLBACK_ROLES.get(row.get("Primary_Pos"), {}))
        sec = row.get("Secondary_Pos")
        if isinstance(sec, str) and sec in FALLBACK_ROLES:
            for role, fit in FALLBACK_ROLES[sec].items():
                roles.setdefault(role, SECONDARY_FALLBACK_FACTOR)
        return roles

    def optimize_starting_xi(
        self,
        formation: str = "4-3-3",
        max_players_per_club: int = 2,
        max_avg_age: float = 28.0,
        max_individual_age: float = 40.0,
        selected_leagues: list = None,
        excluded_squads: list = None,
        allow_out_of_position: bool = True,
        budget_eur: float = None,
        cost_column: str = "Market_Value_EUR",
        locked_ids: list = None,
        banned_ids: list = None,
    ) -> dict:
        """
        Karar değişkeni x[i, r] = 1 -> i. oyuncu r rolünde (ör. LB, DM, RW) oynar.
        Oyuncunun rol uygunluğu Transfermarkt alt mevkisinden gelir (ROLE_FIT);
        doğal rolü dışındaki bir rolde skoru uygunluk katsayısıyla çarpılır.
        `allow_out_of_position=False` ise yalnızca katsayısı 1.0 olan roller kullanılır.

        `budget_eur` verilirse toplam maliyet (`cost_column`: piyasa değeri ya da
        sözleşme durumuna göre tahmini transfer bedeli `Est_Fee_EUR`) bütçeyi
        aşamaz. Maliyeti bilinmeyen oyuncular bu durumda havuzdan çıkarılır
        (bütçeye "bedava" girmesinler diye).

        Kullanıcı tercihleri (`Player_ID` listeleri):
        - `locked_ids`: bu oyuncular ilk 11'de MUTLAKA yer alır (Σ x[i, r] = 1). Lig, kulüp
          ve yaş filtrelerinden etkilenmezler; model kalan yerleri onlara göre doldurur.
        - `banned_ids`: bu oyuncular havuzdan çıkarılır.
        Kilitli bir oyuncu dizilişte oynayabileceği bir role sahip değilse ya da kilitler
        diğer kısıtlarla (bütçe, yaş ortalaması, kulüp kotası) çelişiyorsa sonuç
        "Infeasible" olur ve `lock_issue` nedeni açıklar.
        """
        if formation not in self.FORMATIONS:
            raise ValueError(f"Gecersiz formasyon: {formation}")
        locked = list(dict.fromkeys(locked_ids or []))
        banned = set(banned_ids or [])
        if set(locked) & banned:
            raise ValueError("Ayni oyuncu hem kilitli hem yasakli olamaz")
        if len(locked) > 11:
            raise ValueError("En fazla 11 oyuncu kilitlenebilir")

        pool = self.df.copy()
        pool = pool[pool["Age"] <= max_individual_age]

        if selected_leagues is not None:
            pool = pool[pool["League"].isin(selected_leagues)]

        if excluded_squads:
            pool = pool[~pool["Squad"].isin(excluded_squads)]

        if banned:
            pool = pool[~pool["Player_ID"].isin(banned)]
        if locked:
            # Kilitli oyuncular filtrelerden bagimsiz olarak havuza geri eklenir
            extra = self.df[self.df["Player_ID"].isin(locked) & ~self.df.index.isin(pool.index)]
            pool = pd.concat([pool, extra])

        excluded_no_value = 0
        cost = None
        if budget_eur is not None:
            has_value = pool[cost_column].notna() if cost_column in pool.columns else pd.Series(False, index=pool.index)
            excluded_no_value = int((~has_value).sum())
            pool = pool[has_value]
            cost = pool[cost_column].to_numpy(dtype=float)

        pool = pool.reset_index(drop=True)
        lock_issue = None
        if locked:
            names = self.df.drop_duplicates("Player_ID").set_index("Player_ID")["Player"]
            missing = [pid for pid in locked if pid not in set(pool["Player_ID"])]
            if missing:
                lock_issue = (T("Kilitli oyuncunun maliyeti bilinmiyor (bütçeli çözümde kullanılamaz): ")
                              + ", ".join(str(names.get(m, m)) for m in missing))
            else:
                req = self.FORMATIONS[formation]
                for pid in locked:
                    rows = pool[pool["Player_ID"] == pid].to_dict("records")
                    ok = any(r in req and (allow_out_of_position or f >= 1.0)
                             for row in rows for r, f in self.eligible_roles(row).items())
                    if not ok:
                        lock_issue = T("{player} bu dizilişte oynayabileceği bir role sahip değil",
                                       player=names.get(pid, pid))
                        break
        if lock_issue:
            return {"status": "Infeasible", "squad": pd.DataFrame(), "lock_issue": lock_issue,
                    "excluded_no_value": excluded_no_value}

        solve_kwargs = dict(
            allow_out_of_position=allow_out_of_position,
            max_players_per_club=max_players_per_club,
            max_avg_age=max_avg_age,
            cost=cost,
            budget_eur=budget_eur,
            required_mask=pool["Player_ID"].isin(locked).to_numpy() if locked else None,
        )
        res = self._solve(pool, formation, **solve_kwargs)
        res["excluded_no_value"] = excluded_no_value
        if res["status"] != "Optimal":
            res["diagnosis"] = self.explain_infeasible(pool, formation, solve_kwargs, res)
        if locked and res["status"] != "Optimal":
            res["lock_issue"] = T("Kilitli oyuncular diğer kısıtlarla (bütçe, yaş ortalaması, kulüp başına "
                                 "oyuncu sınırı, diziliş) birlikte sağlanamıyor")
        if res["status"] == "Optimal":
            res["squad"]["Locked"] = res["squad"]["Player_ID"].isin(locked)
        return res

    def _solve(
        self,
        pool: pd.DataFrame,
        formation: str,
        allow_out_of_position: bool = True,
        max_players_per_club: int = None,
        club_cap_exempt: str = None,
        max_avg_age: float = None,
        cost: np.ndarray = None,
        budget_eur: float = None,
        external_mask: np.ndarray = None,
        max_external: int = None,
        emergency_mask: np.ndarray = None,
        emergency_fit: float = 0.5,
        sale_mask: np.ndarray = None,
        sale_value: np.ndarray = None,
        max_sales: int = None,
        required_mask: np.ndarray = None,
        score_multiplier: np.ndarray = None,
        required_external_roles: list = None,
        minimize_cost: bool = False,
    ) -> dict:
        """
        Ortak MILP çekirdeği. `pool` indeksi 0..n-1 olmalıdır.

        score_multiplier   : yalnızca amaç fonksiyonunda skoru çarpar (ör. takım stili uyumu);
                             raporlanan skorlar değişmez

        required_mask      : bu satırların kişileri ilk 11'de mutlaka yer alır (kilitli oyuncu)

        cost / budget_eur  : oyuncu başı maliyet ve toplam bütçe (cost None ise bütçe yok)
        club_cap_exempt    : kulüp kotasından muaf kulüp (transfer planında kendi kulübü)
        external_mask      : "dışarıdan transfer" sayılan oyuncular; max_external ile sınırlanır
        sale_mask/value    : satılabilir oyuncular ve satış gelirleri. Her biri için ek bir
                             s[i] ∈ {0,1} değişkeni eklenir; satılan oyuncu oynayamaz ve
                             geliri bütçeye eklenir: Σ maliyet·x ≤ bütçe + Σ gelir·s
        emergency_mask     : bu oyuncular, uygun oldukları roller dışındaki saha rollerinde de
                             `emergency_fit` katsayısıyla oynatılabilir (kadroda doğal oyuncusu
                             olmayan bir rol için son çare; kaleci rolü hariç)
        """
        infeasible = {"status": "Infeasible", "squad": pd.DataFrame()}
        if len(pool) < 11:
            return infeasible

        req_roles = self.FORMATIONS[formation]
        scores = pool[self.score_column].to_numpy(dtype=float)

        var_player, var_role, var_fit = [], [], []
        for i, row in enumerate(pool.to_dict("records")):
            roles = {r: f for r, f in self.eligible_roles(row).items() if r in req_roles}
            if not allow_out_of_position:
                roles = {r: f for r, f in roles.items() if f >= 1.0}
            if emergency_mask is not None and emergency_mask[i] and row.get("Primary_Pos") != "GK":
                for r in req_roles:
                    if r != "GK":
                        roles.setdefault(r, emergency_fit)
            for role, fit in roles.items():
                var_player.append(i)
                var_role.append(role)
                var_fit.append(fit)

        if not var_player:
            return infeasible

        var_player = np.array(var_player)
        var_role = np.array(var_role)
        var_fit = np.array(var_fit)
        n_vars = len(var_player)
        obj_scores = scores * score_multiplier if score_multiplier is not None else scores
        c = -1.0 * obj_scores[var_player] * var_fit

        # Esitlik bozucu: skor neredeyse ayniysa ucuz kadroyu sec. 1e-12/€ ile
        # €1 milyarlik kadronun cezasi 0.001 puan; skor siralamasini degistirmez.
        if cost is not None:
            c = c + 1e-12 * cost[var_player]

        # Kısıt matrisi seyrek (sparse) kurulur: satır sayısı ~ oyuncu sayısı, sütun sayısı ~ oyuncu x
        # rol; yoğun (dense) matris tüm havuzda ~1 GB yer tutup Streamlit Cloud'un bellek sınırını
        # aşıyordu (uygulama kendi kendine kapanıyordu). Satırların sırası ve değerleri eskisiyle aynı.
        all_vars = np.arange(n_vars)
        coo_r, coo_c, coo_v = [], [], []
        lb_list, ub_list = [], []

        def add_row(cols, vals, lb, ub) -> int:
            row = len(lb_list)
            cols = np.asarray(cols, dtype=np.int64)
            coo_r.append(np.full(len(cols), row, dtype=np.int64))
            coo_c.append(cols)
            coo_v.append(np.broadcast_to(np.asarray(vals, dtype=float), cols.shape).copy())
            lb_list.append(float(lb))
            ub_list.append(float(ub))
            return row

        def player_cols(mask_per_player) -> np.ndarray:
            """Oyuncu bazlı 0/1 maskesindeki oyuncuların değişken (sütun) numaraları."""
            return all_vars[np.asarray(mask_per_player, dtype=bool)[var_player]]

        # Kisit 1: Formasyon Rol Kisitlari (toplam 11'i de garanti eder)
        for role, count in req_roles.items():
            add_row(all_vars[var_role == role], 1.0, count, count)

        # Kisit 2: Ayni kisi en fazla bir kez secilir (birden fazla rol degiskeni
        # veya sezon icinde transfer nedeniyle iki kulup satiri olsa bile)
        # Kilitli kişide alt sınır 1: kişi (hangi kulüp satırıyla olursa olsun) mutlaka oynar
        person_rows = {}  # oyuncu satırı -> kişi kısıtı satır numarası (satış değişkeni için)
        required_arr = np.asarray(required_mask, dtype=bool) if required_mask is not None else None
        player_person_row = np.full(len(pool), -1, dtype=np.int64)
        for _, idx in pool.groupby("Player_ID").groups.items():
            idx = [int(i) for i in idx]
            required = required_arr is not None and bool(required_arr[idx].any())
            row = len(lb_list)
            lb_list.append(1.0 if required else 0.0)
            ub_list.append(1.0)
            for i in idx:
                person_rows[i] = row
                player_person_row[i] = row
        coo_r.append(player_person_row[var_player])
        coo_c.append(all_vars.astype(np.int64))
        coo_v.append(np.ones(n_vars))

        # Kisit 3: Ayni Kulupten Maksimum Oyuncu Kisiti
        if max_players_per_club is not None:
            squads = pool["Squad"].to_numpy()
            for squad_name in pool["Squad"].unique():
                if squad_name == club_cap_exempt:
                    continue
                add_row(player_cols(squads == squad_name), 1.0, 0.0, max_players_per_club)

        # Kisit 4: Kadro Maksimum Yas Ortalamasi Kisiti
        if max_avg_age is not None:
            add_row(all_vars, pool["Age"].to_numpy(dtype=float)[var_player], 0.0, 11.0 * float(max_avg_age))

        # Kisit 5: Butce (toplam piyasa degeri)
        budget_row = None
        if cost is not None and budget_eur is not None:
            # Alt sınır yok: satış geliri alımı aşabilir (net harcama eksi olur, para kasada kalır)
            budget_row = add_row(all_vars, cost[var_player], -np.inf, budget_eur)

        # Kisit 6: Dis transfer sayisi
        if external_mask is not None and max_external is not None:
            add_row(player_cols(external_mask), 1.0, 0.0, max_external)

        # Kisit 6b: Oncelikli roller: her birine en az bir dis transfer (rolde dogal oynayan)
        if external_mask is not None and required_external_roles:
            ext_var = np.asarray(external_mask, dtype=bool)[var_player]
            for role in required_external_roles:
                cols = all_vars[ext_var & (var_role == role) & (var_fit >= 1.0)]
                add_row(cols, 1.0, 1.0, float(req_roles.get(role, 1)))

        # Satış değişkenleri s[i]: x değişkenlerinin sağına eklenir
        sale_idx = np.where(np.asarray(sale_mask))[0] if sale_mask is not None else np.array([], dtype=int)
        n_s = len(sale_idx)
        if n_s:
            if budget_row is None:
                raise ValueError("Satış için bütçe ve maliyet gerekli")
            sale_value = np.asarray(sale_value, dtype=float)
            sale_cols = n_vars + np.arange(n_s)
            # Kisit 7a: satılan oyuncu sahada olamaz (kişi kısıtına s[i] eklenir)
            coo_r.append(np.array([person_rows[int(i)] for i in sale_idx], dtype=np.int64))
            coo_c.append(sale_cols)
            coo_v.append(np.ones(n_s))
            # Kisit 7b: satış geliri bütçeye eklenir
            coo_r.append(np.full(n_s, budget_row, dtype=np.int64))
            coo_c.append(sale_cols)
            coo_v.append(-sale_value[sale_idx])
            if max_sales is not None:
                add_row(sale_cols, 1.0, 0.0, max_sales)
            # Gereksiz satışı önlemek için çok küçük ceza (yalnızca transferi finanse ediyorsa satılır)
            c = np.concatenate([c, 1e-10 * sale_value[sale_idx]])

        A = coo_array((np.concatenate(coo_v), (np.concatenate(coo_r), np.concatenate(coo_c))),
                      shape=(len(lb_list), n_vars + n_s)).tocsr()

        constraints = LinearConstraint(A, np.array(lb_list), np.array(ub_list))

        if minimize_cost and cost is not None:
            # Teşhis için: aynı kısıtlarla en ucuz 11 (eşitlikte yüksek skor; skor etkisi < €1)
            c = np.concatenate([cost[var_player] - 1e-3 * obj_scores[var_player] * var_fit, c[n_vars:]])

        res = milp(
            c=c,
            integrality=np.ones(n_vars + n_s),
            bounds=Bounds(0, 1),
            constraints=constraints,
        )

        if not res.success or res.x is None:
            # status 2 = kısıtlar sağlanamıyor, 1 = süre/iterasyon sınırı, diğerleri sayısal sorun
            return {**infeasible, "solver_status": int(getattr(res, "status", -1)),
                    "solver_message": str(getattr(res, "message", ""))}

        sold_idx = sale_idx[res.x[n_vars:] > 0.5] if n_s else np.array([], dtype=int)
        chosen = np.where(res.x[:n_vars] > 0.5)[0]
        selected_df = pool.iloc[var_player[chosen]].copy()
        selected_df["Assigned_Role"] = var_role[chosen]
        selected_df["Assigned_Pos"] = selected_df["Assigned_Role"].map(ROLE_GROUP)
        selected_df["Role_Fit"] = var_fit[chosen]
        selected_df["Out_Of_Position"] = selected_df["Role_Fit"] < 1.0
        selected_df["Effective_Score"] = (selected_df[self.score_column] * selected_df["Role_Fit"]).round(1)
        if external_mask is not None:
            selected_df["New_Signing"] = np.asarray(external_mask)[var_player[chosen]]

        role_order = {r: i for i, r in enumerate(ROLE_ORDER)}
        selected_df["Role_Order"] = selected_df["Assigned_Role"].map(role_order)
        selected_df = selected_df.sort_values(
            by=["Role_Order", "OptiScout_Score"], ascending=[True, False]
        ).drop(columns=["Role_Order"])

        total_value = (
            float(selected_df["Market_Value_EUR"].sum())
            if "Market_Value_EUR" in selected_df.columns and selected_df["Market_Value_EUR"].notna().any()
            else None
        )

        total_cost = float(cost[var_player[chosen]].sum()) if cost is not None else None

        sold_df = pool.iloc[sold_idx].copy()
        if n_s:
            sold_df["Sale_Value_EUR"] = sale_value[sold_idx]

        return {
            "status": "Optimal",
            "squad": selected_df,
            "sold": sold_df,
            "sale_revenue_eur": float(sale_value[sold_idx].sum()) if n_s else 0.0,
            "total_cost_eur": total_cost,
            "avg_score": round(selected_df["OptiScout_Score"].mean(), 1),
            # Modelin maksimize ettigi deger: rol uygunlugu ile duzeltilmis ortalama skor
            "avg_effective_score": round(selected_df["Effective_Score"].mean(), 1),
            "avg_age": round(selected_df["Age"].mean(), 1),
            "total_value_eur": total_value,
        }

    def club_xi(self, club: str, formation: str = "4-3-3", allow_out_of_position: bool = True,
                emergency_fit: float = 0.5, unavailable_ids: list = None) -> dict:
        """Kulübün kendi kadrosundan kurulabilecek en iyi 11 (transfersiz).

        Kadroda bir rol için doğal oyuncu yoksa en uygun saha oyuncusu `emergency_fit`
        katsayısıyla o role yerleştirilir (kaleci hariç), böylece 11 her zaman kurulabilir.
        """
        if formation not in self.FORMATIONS:
            raise ValueError(f"Gecersiz formasyon: {formation}")
        own = self.own_squad(club, unavailable_ids)
        if own.empty:
            raise ValueError(f"Kulup bulunamadi: {club}")
        return self._solve(
            own, formation,
            allow_out_of_position=allow_out_of_position,
            emergency_mask=np.ones(len(own), dtype=bool),
            emergency_fit=emergency_fit,
        )

    def explain_infeasible(self, pool: pd.DataFrame, formation: str, solve_kwargs: dict,
                           result: dict = None) -> dict:
        """Çözüm bulunamadığında nedenini ayrıştırır.

        Döndürür: {"reason": kod, "message": kullanıcıya metin, ...}
          roles       : dizilişteki bir rol için havuzda yeterli oyuncu yok ("missing_roles")
          budget      : bütçe yetmiyor; aynı kısıtlarla en ucuz 11 "min_budget_eur"
          constraints : bütçe dışındaki kısıtlar (kulüp kotası, yaş ortalaması, öncelikli mevki,
                        kilitli oyuncu) birlikte sağlanamıyor
          solver      : çözücü süre sınırına ya da sayısal bir soruna takıldı
        """
        result = result or {}
        status = result.get("solver_status")
        if status is not None and status not in (2,):
            return {"reason": "solver", "message": T("Çözücü bir sonuca ulaşamadı (süre sınırı ya da sayısal sorun): ")
                    + result.get("solver_message", "")}
        req = self.FORMATIONS[formation]
        allow = solve_kwargs.get("allow_out_of_position", True)
        emergency = solve_kwargs.get("emergency_mask")
        if len(pool) < 11:
            return {"reason": "roles", "missing_roles": list(req),
                    "message": T("Havuzda yalnızca {n} oyuncu var; 11 kurulamaz. Lig/yaş filtrelerini genişletin.",
                                 n=len(pool))}
        if emergency is None:
            people = {r: set() for r in req}
            for rec in pool.to_dict("records"):
                for r, f in self.eligible_roles(rec).items():
                    if r in people and (allow or f >= 1.0):
                        people[r].add(rec.get("Player_ID"))
            missing = [r for r, n in req.items() if len(people[r]) < n]
            if missing:
                return {"reason": "roles", "missing_roles": missing,
                        "message": T("Şu roller için havuzda yeterli oyuncu yok: {roles}. Lig, yaş ya da süre "
                                     "filtrelerini gevşetin.", roles=", ".join(missing))}
        cost, budget = solve_kwargs.get("cost"), solve_kwargs.get("budget_eur")
        if cost is not None and budget is not None:
            relaxed = dict(solve_kwargs, budget_eur=None, sale_mask=None, sale_value=None, max_sales=None)
            if self._solve(pool, formation, **relaxed)["status"] == "Optimal":
                cheapest = self._solve(pool, formation, **dict(relaxed, minimize_cost=True))
                need = cheapest.get("total_cost_eur")
                if need is not None:
                    return {"reason": "budget", "min_budget_eur": need,
                            "message": T("Bütçe yetmiyor: bu kısıtlarla en ucuz kadro {need} tutuyor (bütçe {budget}). "
                                         "Bütçeyi en az {gap} artırın ya da kısıtları (kulüp kotası, öncelikli "
                                         "mevkiler, gerçekçilik) gevşetin.", need=_fmt_eur(need),
                                         budget=_fmt_eur(budget), gap=_fmt_eur(max(need - budget, 0)))}
        return {"reason": "constraints",
                "message": T("Kısıtlar birlikte sağlanamıyor (kulüp başına oyuncu sınırı, yaş ortalaması, öncelikli "
                           "mevkiler ya da kilitli oyuncular). Bunlardan birini gevşetin.")}

    def plan_transfers(
        self,
        club: str,
        formation: str = "4-3-3",
        budget_eur: float = 50e6,
        max_signings: int = 2,
        max_signing_age: float = 40.0,
        target_leagues: list = None,
        max_players_per_selling_club: int = 1,
        allow_out_of_position: bool = True,
        emergency_fit: float = 0.5,
        n_candidates: int = 5,
        n_gaps: int = 3,
        cost_column: str = "Market_Value_EUR",
        allow_sales: bool = False,
        max_sales: int = 2,
        protected_ids: list = None,
        realistic: bool = True,
        step_down: float = None,
        max_value_share: float = None,
        style_fit: dict = None,
        style_weight: float = 0.0,
        priority_roles: list = None,
        unavailable_ids: list = None,
        excluded_ids: list = None,
    ) -> dict:
        """
        Kulüp boşluk analizi ve transfer planı.

        1) Mevcut 11: kulübün kendi oyuncularıyla kurulabilen en iyi 11 (MILP).
           Kadroda doğal oyuncusu olmayan bir rol varsa, saha oyuncuları o role
           `emergency_fit` katsayısıyla yerleştirilebilir.
        2) Boşluklar: mevcut 11'de rol uyumlu skoru en düşük `n_gaps` mevki.
        3) Transfer planı: kendi oyuncuları (maliyet 0) + dış oyuncular (maliyet =
           piyasa değeri) aynı MILP'e girer; bütçe ve `max_signings` kısıtı altında en
           iyi 11 kurulur. Kimin alınacağına ve kimin yedeğe düşeceğine model karar verir.
        4) Alternatif adaylar: her boşluk rolü için, bütçeye sığan ve mevcut oyuncudan
           daha iyi olan en iyi `n_candidates` aday (tek tek değerlendirme).

        `allow_sales=True` ise kulübün oyuncuları (en fazla `max_sales` tanesi) satılıp
        geliri bütçeye eklenebilir; satış geliri de `cost_column` ile hesaplanır
        (sözleşmesi biten oyuncu az gelir getirir). Kimin satılacağına model karar verir;
        bir oyuncu yalnızca satışı daha iyi bir transferi finanse ediyorsa satılır.

        `style_fit` (kulüp -> 0-1 takım stili uyumu, team_style.TeamStyle.fit_map) ve
        `style_weight` verilirse, dış adayların skoru seçimde 1 + ağırlık·(uyum − 0.5) ile
        çarpılır: kulübe benzer oynayan takımlardan gelen oyuncular hafifçe öne çıkar.
        Raporlanan skorlar değişmez; adaylara "Team_Style_Fit" sütunu eklenir.

        `priority_roles` (ör. ["LW", "RB"]): bu rollerin her birine mutlaka dışarıdan bir oyuncu
        alınır (taraftarın / teknik heyetin "şu mevki alınmalı" kararı). Dizilişte olmayan roller
        yok sayılır; transfer sayısı en az bu rollerin sayısı kadar olur. Bu roller boşluk ve aday
        listelerinde de en başta gösterilir.

        `excluded_ids`: aday olmayacak dış oyuncular (Player_ID). Kullanıcının "bu oyuncuyu istemiyorum"
        dediği isimler ya da alternatif planlarda önceki planların transferleri.
        """
        if formation not in self.FORMATIONS:
            raise ValueError(f"Gecersiz formasyon: {formation}")
        req = self.FORMATIONS[formation]
        priority_roles = [r for r in dict.fromkeys(priority_roles or []) if r in req]
        max_signings = max(max_signings, len(priority_roles))

        own = self.own_squad(club, unavailable_ids)
        if own.empty:
            raise ValueError(f"Kulup bulunamadi: {club}")

        # Adaylar: süre filtresini geçen, güncel kulübündeki oyuncular (sezon içinde ayrıldığı
        # kulübün satırından "transfer edilebilir" görünmesin)
        ext = self._current(self.df)
        ext = ext[(ext["Squad"] != club) & (ext["Age"] <= max_signing_age)]
        if target_leagues is not None:
            ext = ext[ext["League"].isin(target_leagues)]
        n_no_value = int(ext[cost_column].isna().sum()) if cost_column in ext.columns else len(ext)
        ext = ext[ext[cost_column].notna()] if cost_column in ext.columns else ext.iloc[0:0]
        # Kulübün kendi oyuncusu başka bir kulüp satırıyla da görünüyorsa (sezon içi transfer) dışla
        ext = ext[~ext["Player_ID"].isin(own["Player_ID"])]
        n_user_excluded = int(ext["Player_ID"].isin(excluded_ids or []).sum())
        if excluded_ids:
            ext = ext[~ext["Player_ID"].isin(excluded_ids)]
        # Gerçekçilik: kulübün seviyesine göre gelmesi beklenmeyen oyuncular aday değildir
        n_before = len(ext)
        if realistic:
            ext = ext[self.realistic_target_mask(ext, self.club_value(club), step_down, max_value_share,
                                                 cost_column=cost_column)]
        n_unrealistic = n_before - len(ext)

        # Takım stili uyumu (yalnızca dış adaylar; verisi olmayan kulüp nötr)
        style_fit = style_fit or {}
        # float'a zorla: bos sozlukle map, pandas 3'te metin (str) sutunu dondurebilir
        ext = ext.assign(Team_Style_Fit=pd.to_numeric(ext["Squad"].map(style_fit), errors="coerce"))
        style_mult_ext = (1.0 + style_weight * (ext["Team_Style_Fit"].fillna(0.5) - 0.5)).to_numpy(dtype=float)

        # 1) Mevcut 11
        baseline = self.club_xi(club, formation, allow_out_of_position, emergency_fit, unavailable_ids)

        # 3) Transfer planı
        pool = pd.concat([own, ext], ignore_index=True)
        is_external = np.r_[np.zeros(len(own), dtype=bool), np.ones(len(ext), dtype=bool)]
        multiplier = np.r_[np.ones(len(own)), style_mult_ext] if style_weight else None
        cost = np.where(is_external, pool[cost_column].fillna(0.0).to_numpy(dtype=float), 0.0)
        sale_kwargs = {}
        if allow_sales:
            own_value = pool[cost_column].to_numpy(dtype=float)
            # Satışa kapalı oyuncular: verilmezse kulübün kilit oyuncuları korunur
            if protected_ids is None:
                key = pool["Key_Player"] if "Key_Player" in pool.columns else pd.Series(False, index=pool.index)
                protected_ids = pool.loc[(~is_external) & key.to_numpy(), "Player_ID"].tolist()
            protected = pool["Player_ID"].isin(protected_ids).to_numpy()
            sale_kwargs = dict(
                sale_mask=(~is_external) & ~np.isnan(own_value) & ~protected,
                sale_value=np.nan_to_num(own_value),
                max_sales=max_sales,
            )
        plan_kwargs = dict(
            allow_out_of_position=allow_out_of_position,
            max_players_per_club=max_players_per_selling_club,
            club_cap_exempt=club,
            cost=cost,
            budget_eur=budget_eur,
            external_mask=is_external,
            max_external=max_signings,
            emergency_mask=~is_external,
            emergency_fit=emergency_fit,
            score_multiplier=multiplier,
            required_external_roles=priority_roles,
            **sale_kwargs,
        )
        plan = self._solve(pool, formation, **plan_kwargs)
        if plan["status"] != "Optimal":
            plan["diagnosis"] = self.explain_infeasible(pool, formation, plan_kwargs, plan)

        result = {
            "club": club,
            "own_players": len(own),
            "own_low_minutes": int(own["Low_Minutes"].sum()) if "Low_Minutes" in own.columns else 0,
            "baseline": baseline,
            "plan": plan,
            "gaps": pd.DataFrame(),
            "candidates": {},
            "signings": pd.DataFrame(),
            "dropped": pd.DataFrame(),
            "sold": pd.DataFrame(),
            "spent_eur": 0.0,
            "sale_revenue_eur": 0.0,
            "club_value_eur": self.club_value(club),
            "excluded_unrealistic": n_unrealistic,
            "excluded_no_value": n_no_value,
            "excluded_by_user": n_user_excluded,
            "deltas": pd.DataFrame(),
            "priority_roles": priority_roles,
        }

        if baseline["status"] == "Optimal":
            base_xi = baseline["squad"]
            # Öncelikli rollerin mevcut sahibi (rolde birden çok oyuncu varsa en zayıfı) başa,
            # kalan boşluklar en düşük rol skoruna göre
            pri = [base_xi[base_xi["Assigned_Role"] == r].nsmallest(1, "Effective_Score") for r in priority_roles]
            pri = pd.concat(pri) if pri else base_xi.iloc[0:0]
            rest = base_xi[~base_xi["Row_Key"].isin(pri["Row_Key"])].nsmallest(
                max(0, n_gaps - len(pri)), "Effective_Score")
            gaps = pd.concat([pri, rest])
            result["gaps"] = gaps

            # 4) Boşluk başına alternatif adaylar
            ext_records = ext.to_dict("records")
            for _, gap in (gaps.iterrows() if n_candidates > 0 else iter(())):
                role = gap["Assigned_Role"]
                rows = []
                for rec in ext_records:
                    fit = self.eligible_roles(rec).get(role)
                    if fit is None or (not allow_out_of_position and fit < 1.0):
                        continue
                    if rec[cost_column] > budget_eur:
                        continue
                    eff = rec[self.score_column] * fit
                    if eff <= gap["Effective_Score"] and role not in priority_roles:
                        continue
                    sf = rec.get("Team_Style_Fit")
                    mult = 1.0 + style_weight * ((0.5 if sf is None or pd.isna(sf) else sf) - 0.5)
                    rows.append({**rec, "Role_Fit": fit, "Effective_Score": round(eff, 1),
                                 "Improvement": round(eff - gap["Effective_Score"], 1),
                                 "_rank": (eff * mult) - gap["Effective_Score"]})
                cand = pd.DataFrame(rows)
                if not cand.empty:
                    cand = (cand.sort_values(["_rank", cost_column], ascending=[False, True])
                            .head(n_candidates).drop(columns="_rank"))
                result["candidates"][f"{role}|{gap['Row_Key']}"] = cand

        if plan["status"] == "Optimal":
            plan_xi = plan["squad"]
            result["signings"] = plan_xi[plan_xi["New_Signing"]]
            if baseline["status"] == "Optimal":
                result["deltas"] = self.position_deltas(baseline["squad"], plan_xi)
                kept = set(plan_xi["Player_ID"])
                result["dropped"] = baseline["squad"][~baseline["squad"]["Player_ID"].isin(kept)]
            result["spent_eur"] = float(result["signings"][cost_column].sum())
            result["sold"] = plan.get("sold", pd.DataFrame())
            result["sale_revenue_eur"] = plan.get("sale_revenue_eur", 0.0)
            if not result["dropped"].empty and not result["sold"].empty:
                # Satılan oyuncu "ilk 11'den çıkanlar" listesinde ayrıca gösterilmez
                result["dropped"] = result["dropped"][
                    ~result["dropped"]["Player_ID"].isin(result["sold"]["Player_ID"])]

        return result

    def alternative_plans(self, club: str, n_plans: int = 2, skip_ids: list = None, **kwargs) -> list:
        """
        Birbirinden tamamen farklı isimlerle transfer planları (Plan B, Plan C, ...).

        Her plan, `skip_ids` (ör. Plan A'nın transferleri ve kullanıcının istemediği oyuncular) ile önceki
        alternatiflerin transferleri aday dışı bırakılarak aynı kısıtlarla yeniden çözülür. Böylece ilk
        tercih olmazsa (kulüp satmaz, oyuncu gelmek istemez) ikinci ve üçüncü seçenek hazır olur.
        Plan bulunamazsa ya da artık transfer yapılamıyorsa liste kısalır.
        """
        skip = list(skip_ids or [])
        kwargs = {**kwargs, "n_candidates": 0}
        kwargs.pop("excluded_ids", None)
        plans = []
        for _ in range(n_plans):
            res = self.plan_transfers(club, excluded_ids=skip, **kwargs)
            if res["plan"]["status"] != "Optimal" or res["signings"].empty:
                break
            plans.append(res)
            skip += res["signings"]["Player_ID"].tolist()
        return plans

    def transfer_frontier(self, club: str, budgets_eur: list, **kwargs) -> pd.DataFrame:
        """
        Transfer planını farklı bütçelerle yeniden çözer: "€20M ile ne olur, €40M ile ne olur?"

        Her bütçe için harcanan para, transfer sonrası 11'in skoru ve transferler döner. `Efficient`:
        daha az (ya da aynı) harcayıp en az onun kadar iyi skor veren başka bir nokta yoksa True
        (Pareto sınırı). Bütçe arttığı hâlde skor artmıyorsa fazla para işe yaramıyor demektir.
        """
        kwargs = {**kwargs, "n_candidates": 0}
        kwargs.pop("budget_eur", None)
        rows = []
        for budget in sorted(set(float(b) for b in budgets_eur)):
            res = self.plan_transfers(club, budget_eur=budget, **kwargs)
            base, plan = res["baseline"], res["plan"]
            ok = plan["status"] == "Optimal" and base["status"] == "Optimal"
            sg = res["signings"]
            rows.append({
                "Budget_M": budget / 1e6,
                "Status": plan["status"],
                "Spent_M": (res["spent_eur"] - res["sale_revenue_eur"]) / 1e6 if ok else np.nan,
                "Score": plan["avg_effective_score"] if ok else np.nan,
                "Delta": round(plan["avg_effective_score"] - base["avg_effective_score"], 1) if ok else np.nan,
                "Signings": ", ".join(f"{r.Player} ({r.Assigned_Role})" for r in sg.itertuples()) if ok else "",
                "N_Signings": len(sg) if ok else 0,
            })
        out = pd.DataFrame(rows)
        ok = out["Score"].notna()
        eff = []
        for i, r in out.iterrows():
            if not ok[i]:
                eff.append(False)
                continue
            other = out[ok & (out.index != i)]
            dominated = ((other["Spent_M"] <= r["Spent_M"] + 1e-9) & (other["Score"] >= r["Score"] - 1e-9)
                         & ((other["Spent_M"] < r["Spent_M"] - 1e-9) | (other["Score"] > r["Score"] + 1e-9))).any()
            eff.append(not dominated)
        out["Efficient"] = eff
        return out

    @staticmethod
    def position_deltas(base_xi: pd.DataFrame, plan_xi: pd.DataFrame) -> pd.DataFrame:
        """
        Mevcut 11 ile transfer sonrası 11'i mevki mevki eşleştirir.

        Bir rolde iki 11'de de yer alan oyuncu kendisiyle eşlenir (değişim yok). O roldeki
        kalan oyuncular (ör. iki stoperden yalnızca biri değiştiyse) rol uyumlu skora göre
        sıralanıp sırayla eşlenir: "giden -> gelen". Her satır bir mevkideki
        değişimdir; `Delta` toplamının 11'e bölümü, iki 11'in ortalama skor farkına TAM eşittir.
        Böylece toplam iyileşme, yeni transferlerin ve kadro içi yer değişikliklerinin
        katkılarına ayrıştırılır.
        """
        cols = ["Role", "Before_Player", "Before_Score", "After_Player", "After_Score", "Delta",
                "New_Signing", "Changed"]
        if base_xi is None or plan_xi is None or base_xi.empty or plan_xi.empty:
            return pd.DataFrame(columns=cols)
        rows = []
        order = {r: i for i, r in enumerate(ROLE_ORDER)}
        for role in sorted(set(base_xi["Assigned_Role"]) | set(plan_xi["Assigned_Role"]), key=lambda r: order.get(r, 99)):
            b = base_xi[base_xi["Assigned_Role"] == role].sort_values("Effective_Score", ascending=False)
            a = plan_xi[plan_xi["Assigned_Role"] == role].sort_values("Effective_Score", ascending=False)
            stayed = set(b["Player_ID"]) & set(a["Player_ID"])
            pairs = [(b[b["Player_ID"] == pid].iloc[0], a[a["Player_ID"] == pid].iloc[0]) for pid in stayed]
            b_rest = b[~b["Player_ID"].isin(stayed)]
            a_rest = a[~a["Player_ID"].isin(stayed)]
            for k in range(max(len(a_rest), len(b_rest))):
                pairs.append((b_rest.iloc[k] if k < len(b_rest) else None,
                              a_rest.iloc[k] if k < len(a_rest) else None))
            for br, ar in pairs:
                before = float(br["Effective_Score"]) if br is not None else 0.0
                after = float(ar["Effective_Score"]) if ar is not None else 0.0
                rows.append({
                    "Role": role,
                    "Before_Player": br["Player"] if br is not None else "—",
                    "Before_Score": before,
                    "After_Player": ar["Player"] if ar is not None else "—",
                    "After_Score": after,
                    "Delta": round(after - before, 1),
                    "New_Signing": bool(ar.get("New_Signing", False)) if ar is not None else False,
                    "Changed": (br is None or ar is None or br["Player_ID"] != ar["Player_ID"]),
                })
        return pd.DataFrame(rows, columns=cols)

    def budget_frontier(self, budgets_eur: list, **kwargs) -> pd.DataFrame:
        """
        Farklı bütçe seviyeleri için modeli tekrar çözer ve
        bütçe -> ulaşılabilen en yüksek ortalama skor eğrisini döndürür.
        "Bütçeyi X artırırsam kadro ne kadar iyileşir?" sorusunun cevabı.
        """
        rows = []
        for budget in budgets_eur:
            res = self.optimize_starting_xi(budget_eur=budget, **kwargs)
            rows.append({
                "Budget_M": budget / 1e6,
                "Status": res["status"],
                "Avg_Score": res.get("avg_effective_score"),
                "Spent_M": (res["total_cost_eur"] / 1e6) if res.get("total_cost_eur") is not None else None,
            })
        return pd.DataFrame(rows)
