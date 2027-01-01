import json
import os
import re
import unicodedata
import numpy as np
import pandas as pd


SEASON_START_YEAR = 2026

# Bayesian shrinkage (kucuk orneklem duzeltmesi) icin "sanal" on bilgi miktarlari.
# Ornek: 450 dk -> az oynamis oyuncunun per-90 degeri, mevki ortalamasina dogru
# 5 maclik sanal veriyle cekilir. Cok oynayan oyuncu neredeyse hic etkilenmez.
SHRINK_MINUTES = 450.0
SHRINK_SHOTS = 10.0        # G/Sh icin
# Save% icin. 22 ligin 2021-2026 kaleci sezonlarinda gercek fark cok kucuktur (~1,8 puan), gerisi sans;
# 150 isabetli sutluk on bilgi bir sonraki sezonu 20'den daha iyi ongoruyor.
SHRINK_SHOTS_FACED = 150.0
SHRINK_MATCHES = 5.0       # CS% icin
MIN_LEAGUE_PLAYERS = 30     # guven duzeltmesinde lig ortalamasi icin en az oyuncu; azsa 50 kullanilir
CONFIDENCE_MINUTES = 900.0  # bu dakikadan sonra skor tam guvenle verilir (bkz. _apply_confidence)

VALID_POSITIONS = ["GK", "DF", "MF", "FW"]

# Sözleşme durumu -> tahmini transfer maliyeti. Hesap anı bir sonraki yaz transfer dönemi.
# Sözleşmesi o tarihte biten oyuncu bedelsiz gelir (yalnızca imza ücreti/menajer payı gibi
# masraflar: piyasa değerinin %15'i); son yılına giren oyuncuyu kulüp bedelsiz kaybetmemek
# için indirimli satar (%60); diğerleri tam piyasa değeri. Oranlar varsayımdır.
TRANSFER_WINDOW = pd.Timestamp("2027-07-01")
DATA_VERSIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "data_versions.json")


def load_data_versions() -> dict:
    """scripts/update_data.py'nin yazdigi veri tarihleri (yoksa bos)."""
    try:
        with open(DATA_VERSIONS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


# Transfermarkt verisinin tarihi: otomatik guncelleme bunu data_versions.json'a yazar
TM_SNAPSHOT_DATE = pd.Timestamp(load_data_versions().get("transfermarkt_snapshot", "2026-07-06"))
FEE_FACTOR_FREE = 0.15
FEE_FACTOR_LAST_YEAR = 0.60
# Veri tarihinden sonra kulüp değiştiren oyuncu yeni kulübüne yeni imza atmıştır: eski
# sözleşme tarihi geçersizdir ve kulüp oyuncuyu piyasa değerinin altında bırakmaz.
# Rol primiyle çarpılmaz; ikisinden büyük olanı uygulanır (kilit oyuncu ×1.4).
FEE_FACTOR_RECENT_MOVE = 1.2
# Takımdaki rol -> bedel çarpanı. Kulüp kilit oyuncusunu piyasa değerine bırakmaz (prim
# ister), kenarda kalan oyuncuyu ise indirimli verir. Rol, oyuncunun takımının toplam
# dakikalarından aldığı paydan (Min%) belirlenir. Sözleşmesi biten oyuncuya prim uygulanmaz.
KEY_PLAYER_MIN_SHARE = 65.0
FRINGE_PLAYER_MIN_SHARE = 40.0
IMPORTANCE_FACTORS = {"key": 1.40, "regular": 1.00, "fringe": 0.75}
VETERAN_NO_PREMIUM_AGE = 32

CALENDAR_YEAR_LEAGUES = {"Liga Profesional Argentina", "Brasileirão", "MLS"}
# Transfermarkt lig kodu -> FBref lig adı (güncel kadro verisinin hangi ligleri kapsadığı)
TM_CODE_TO_LEAGUE = {
    "GB1": "Premier League", "ES1": "La Liga", "L1": "Bundesliga", "IT1": "Serie A", "FR1": "Ligue 1",
    "TR1": "Süper Lig", "PO1": "Primeira Liga", "NL1": "Eredivisie", "BE1": "Belgian Pro League",
    "GB2": "Championship", "BRA1": "Brasileirão", "ARG1": "Liga Profesional Argentina", "AR1N": "Liga Profesional Argentina",
    "MLS1": "MLS", "A1": "Austrian Bundesliga", "C1": "Swiss Super League", "DK1": "Danish Superliga",
    "SC1": "Scottish Premiership", "TS1": "Czech First League", "KR1": "Croatian Football League",
    "PL1": "Ekstraklasa", "GR1": "Super League Greece", "SER1": "Serbian SuperLiga",
}
IMPORTANCE_LABELS = {"key": "Kilit", "regular": "Rotasyon", "fringe": "Kenarda"}

CONTRACT_STATUS_LABELS = {
    "free": "Bedelsiz 2027",
    "last_year": "Son yılı",
    "long": "Uzun",
    "unknown": "—",
    "moved": "Yaz transferi – sözleşme bilgisi güncel değil",
}

# Kulüp adı karşılaştırması (FBref `Squad` <-> Transfermarkt `TM_Club`).
# NFKD'nin ayrıştırmadığı harfler:
_CLUB_CHARS = str.maketrans({"ø": "o", "ß": "ss", "æ": "ae", "ł": "l", "đ": "d", "ı": "i", "œ": "oe"})
# Kulübü ayırt etmeyen ekler. "united" / "city" bilerek yok: Dundee ile Dundee United ayrı kulüp.
CLUB_NAME_NOISE = {"fc", "afc", "ac", "sc", "cf", "rcd", "aj", "ss", "ssc", "as", "rc", "ud", "cd",
                   "ca", "fk", "nk", "sk", "sv", "1", "calcio", "club"}
# Adın sonuna eklenen şehir: yalnızca başka kelime kalıyorsa atılır ("FC Barcelona" korunur).
CLUB_CITY_SUFFIXES = {"barcelona"}
# Normalize edilmiş ad -> ortak ad. Yalnızca kurallarla ve çoğunluk eşleşmesiyle bulunamayanlar.
CLUB_ALIASES = {
    "paris sg": "paris saint germain",
    "inter milan": "inter",
    "qpr": "queens park rangers",
    "erzurum bb": "erzurumspor",
    "estac troyes": "troyes",
    "willem ii tilburg": "willem ii",
}
# Bir kadronun en sık görülen TM_Club'ı, adı hiç benzemese de o kulüp sayılır
# (ör. "AEK Athens" <-> "Athlitiki Enosi Konstantinoupoleos"), en az bu kadar oyuncu ve pay ile.
CLUB_MAJORITY_MIN_PLAYERS = 5
CLUB_MAJORITY_MIN_SHARE = 0.3


def normalize_club(name: str) -> str:
    """Kulüp adını karşılaştırma için sadeleştirir: küçük harf, aksansız, eksiz."""
    text = unicodedata.normalize("NFKD", str(name).lower().translate(_CLUB_CHARS))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    words = [w for w in words if w not in CLUB_NAME_NOISE] or words
    words = [w for w in words if w not in CLUB_CITY_SUFFIXES] or words
    key = " ".join(words)
    return CLUB_ALIASES.get(key, key)


def moved_since_snapshot(df: pd.DataFrame) -> pd.Series:
    """FBref kulübü ile Transfermarkt kulübü farklı olan satırlar (TM_Club bilinmiyorsa False).

    Aynı kulüp sayılma koşulu: normalize adlar eşit, ya da TM_Club o kadronun oyuncularının
    çoğunda görülen ad.
    """
    known = df["TM_Club"].notna()
    counts = df[known].groupby(["Squad", "TM_Club"]).size()
    majority = set()
    for squad, grp in counts.groupby(level="Squad"):
        top, n = grp.idxmax()[1], grp.max()
        if n >= CLUB_MAJORITY_MIN_PLAYERS and n >= CLUB_MAJORITY_MIN_SHARE * grp.sum():
            majority.add((squad, top))
    moved = [
        bool(k) and (squad, tm) not in majority and normalize_club(squad) != normalize_club(tm)
        for squad, tm, k in zip(df["Squad"], df["TM_Club"], known)
    ]
    return pd.Series(moved, index=df.index, dtype=bool)


# Transfermarkt alt mevkisi -> skorlama rol grubu
SUB_POSITION_TO_ROLE_GROUP = {
    "Goalkeeper": "GK",
    "Centre-Back": "CB",
    "Left-Back": "FB", "Right-Back": "FB",
    "Defensive Midfield": "DM",
    "Central Midfield": "CM",
    "Attacking Midfield": "AM", "Second Striker": "AM",
    "Left Winger": "W", "Right Winger": "W", "Left Midfield": "W", "Right Midfield": "W",
    "Centre-Forward": "ST",
}
ROLE_GROUP_LABELS = {
    "GK": "Kaleci", "CB": "Stoper", "FB": "Bek", "DM": "Ön Libero", "CM": "Merkez Orta Saha",
    "AM": "10 Numara", "W": "Kanat", "ST": "Santrfor",
    "DF": "Defans (rol bilinmiyor)", "MF": "Orta Saha (rol bilinmiyor)", "FW": "Forvet (rol bilinmiyor)",
}
# Topa sahip olma düzeltmesi katsayısının sınırları (uç değerleri yumuşatmak için)
PADJ_MIN, PADJ_MAX = 0.7, 1.4

# Lig gücü katsayısı: skorlar bütün liglerin oyuncuları birlikte sıralanarak hesaplanır.
# Daha zayıf bir ligde aynı üretim (gol, şut, top kapma, artı/eksi) daha az şey ifade
# eder; bu ligin üretim metrikleri katsayıyla çarpılır (daha düşük olması iyi olanlar
# bölünür). Big-5 ortalaması referanstır (1.0). Katsayılar lig değiştiren oyunculardan ve
# Avrupa kupası sonuçlarından ÖLÇÜLÜR (scripts/calibrate_leagues.py -> data/league_strength.json).
# Aşağıdaki eski varsayımlar yalnızca ölçümü olmayan ligde kullanılır ve ölçümde zayıf bir
# ön bilgi görevi görür. Uygulamada kenar çubuğundan değiştirilebilir.
ASSUMED_LEAGUE_STRENGTH = {
    "Süper Lig": 0.75,
    "Primeira Liga": 0.80,       # Opta kulüp ortalaması ~80
    "Belgian Pro League": 0.80,  # son Opta sıralamasında Süper Lig'in üstünde
    "Eredivisie": 0.75,          # Opta kulüp ortalaması ~79
    # update_leagues.py ile eklenebilecek diğer ligler (adlar FBref URL'sinden gelir).
    # Kaba VARSAYIMLAR: Opta kulüp ortalamaları ve UEFA ülke sıralaması esas alındı.
    "Championship": 0.75,
    "Brasileirão": 0.75,
    "Liga Profesional Argentina": 0.70,
    "MLS": 0.70,
    "Liga MX": 0.70,
    "Austrian Bundesliga": 0.72,
    "Swiss Super League": 0.70,
    "Super League Greece": 0.70,
    "Danish Superliga": 0.68,
    "Czech First League": 0.68,
    "Croatian Football League": 0.68,
    "Serbian SuperLiga": 0.65,
    "Scottish Premiership": 0.65,
    "Ekstraklasa": 0.65,
    "Saudi Professional League": 0.65,
    "2 Bundesliga": 0.72,
    "Serie B": 0.68,
    "Ligue 2": 0.68,
    "Segunda Division": 0.70,
}
LEAGUE_STRENGTH_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "league_strength.json")


def load_league_strength(path: str = LEAGUE_STRENGTH_PATH) -> dict:
    """Ölçülen lig katsayıları (lig adı -> katsayı); dosya yoksa boş sözlük."""
    try:
        with open(path, encoding="utf-8") as fh:
            leagues = json.load(fh)["leagues"]
        return {name: float(x["strength"]) for name, x in leagues.items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


DEFAULT_LEAGUE_STRENGTH = {**ASSUMED_LEAGUE_STRENGTH, **load_league_strength()}
# Listede olmayan EK bir lig (Big-5 dışı) için temkinli varsayılan
UNKNOWN_LEAGUE_STRENGTH = 0.75
# Big-5 içi farklar (Premier League = 1.00). Bilinçli olarak YUMUŞAK tutulur: lig katsayısı
# ligin ortalama rakip gücünü ölçer, takımın kendi gücünü değil (ör. PSG ile Ligue 1'in son
# sırasındaki takım aynı indirimi alır); kulüplerin Avrupa kupası başarısı ise veride yoktur.
# Bu yüzden fark %2-3 ile sınırlı tutulur; piyasa değerine dayanan "kalıcı kalite" bileşeni
# elit oyuncuları zaten ayrıca yansıtır. Hepsi 1.00 yapılırsa Big-5 eşit kabul edilir.
# Ek liglerin katsayıları (DEFAULT_LEAGUE_STRENGTH) "Big-5 ortalamasına göre" tanımlıdır;
# uygulanırken Big-5 katsayılarının ortalamasıyla çarpılır, böylece anlamları değişmez.
BIG5_LEAGUE_STRENGTH = {
    "Premier League": 1.00,
    "La Liga": 0.98,
    "Bundesliga": 0.98,
    "Serie A": 0.97,
    "Ligue 1": 0.97,
}
# Katsayının uygulandığı "yüksek olması iyi" metrikler
LEAGUE_SCALED_METRICS = [
    "Gls_adj", "NPG_adj", "Ast_adj", "GA_non_pk_adj", "Sh_adj", "SoT_adj", "Crs_adj", "TklW_adj",
    "Int_adj", "Def_Actions_adj", "Fld_adj", "G_Sh_adj", "PlusMinus_adj",
    # FotMob gelişmiş metrikleri (data/fotmob_players.csv)
    "xG_adj", "npxG_adj", "xA_adj", "Chances_adj", "Box_Touches_adj", "Line_Breaking_adj",
    "Recoveries_adj", "Poss_Won_Att3rd_adj",
    # Sofascore metrikleri (data/sofascore_players.csv)
    "Duels_Won_adj", "Aerials_Won_adj", "Final_Third_Passes_adj",
]

# FotMob toplamları -> (_adj adı, _p90 görüntü adı). Kaynak: scripts/update_fotmob_players.py
FOTMOB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fotmob_players.csv")
TM_LIVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tm_live_values.csv")
FOTMOB_METRICS = {
    "FM_xG": ("xG_adj", "xG_p90"),
    "FM_npxG": ("npxG_adj", "npxG_p90"),  # hesaplanır: bkz. _non_penalty_xg
    "FM_xA": ("xA_adj", "xA_p90"),
    "FM_Chances": ("Chances_adj", "Chances_p90"),
    "FM_Box_Touches": ("Box_Touches_adj", "Box_Touches_p90"),
    "FM_Line_Breaking": ("Line_Breaking_adj", "Line_Breaking_p90"),
    "FM_Recoveries": ("Recoveries_adj", "Recoveries_p90"),
    "FM_Poss_Won_Att3rd": ("Poss_Won_Att3rd_adj", "Poss_Won_Att3rd_p90"),
    "FM_Goals_Prevented": ("Goals_Prevented_adj", "Goals_Prevented_p90"),
}
# Oran/ortalama sütunları olduğu gibi gösterilir (skora girmez)
FOTMOB_RATE_COLUMNS = {"FM_Pass_Pct": "Pass_Pct", "FM_Dribble_Pct": "Dribble_Pct",
                       "FM_Rating": "FotMob_Rating", "FM_Acc_Pass_p90": "Acc_Pass_p90"}
# Yalnızca oyuncu profilinde gösterilen FotMob toplamları -> _p90 görüntü adı. Bilerek _adj sütunu
# üretilmez: skora, benzerliğe ve değer modeline girmezler (etkileri henüz test edilmedi).
FOTMOB_DETAIL = {
    "FM_Tackles": "Tackles_p90", "FM_Interceptions": "Interceptions_p90", "FM_Clearances": "Clearances_p90",
    "FM_Blocks": "Blocks_p90", "FM_Errors_Shot": "Errors_Shot_p90", "FM_Pens_Conceded": "Pens_Conceded_p90",
    "FM_Pens_Won": "Pens_Won_p90", "FM_BigChances_Missed": "BigChances_Missed_p90",
    "FM_Acc_Long_Balls": "Acc_Long_Balls_p90", "FM_High_Claims": "High_Claims_p90", "FM_Sweeper": "Sweeper_p90",
}

# Sofascore toplamları (scripts/import_sofascore.py): ikili mücadele, hava topu, top kaybı,
# son üçte birde isabetli pas
SOFASCORE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sofascore_players.csv")
SOFASCORE_METRICS = {
    "SS_Duels_Won": ("Duels_Won_adj", "Duels_Won_p90"),
    "SS_Aerials_Won": ("Aerials_Won_adj", "Aerials_Won_p90"),
    "SS_Poss_Lost": ("Poss_Lost_adj", "Poss_Lost_p90"),
    "SS_Final_Third_Passes": ("Final_Third_Passes_adj", "Final_Third_Passes_p90"),
}
SOFASCORE_RATE_COLUMNS = {"SS_Duel_Pct": "Duel_Pct", "SS_Aerial_Pct": "Aerial_Pct",
                          "SS_Ground_Duel_Pct": "Ground_Duel_Pct", "SS_Rating": "Sofascore_Rating"}
# "Düşük olması iyi" metrikler (katsayıya bölünür)
LEAGUE_INVERSE_METRICS = ["GA90_adj", "OnGA_adj", "Poss_Lost_adj"]

# Bu sayidan az oyunculu rol grubunda yuzdelik dilim anlamsizlasir -> genis gruba dusulur
MIN_ROLE_GROUP = 20

# Genel skor agirliklari: att=Hucum, cre=Yaraticilik, def=Savunma, gk=Kalecilik, disc=Disiplin
# imp = Takıma Etki (oyuncu sahadayken takımın sonuçları). Savunma rollerinde daha
# ağırdır: bir stoperin değerini top kapma sayısından çok takımın gol yememesi gösterir.
ROLE_WEIGHTS = {
    "GK": {"gk": 0.85, "imp": 0.10, "disc": 0.05},
    "CB": {"def": 0.40, "imp": 0.30, "cre": 0.05, "att": 0.10, "disc": 0.15},
    "FB": {"def": 0.30, "imp": 0.20, "cre": 0.30, "att": 0.05, "disc": 0.15},
    "DM": {"def": 0.35, "imp": 0.25, "cre": 0.20, "att": 0.05, "disc": 0.15},
    "CM": {"def": 0.25, "imp": 0.20, "cre": 0.30, "att": 0.20, "disc": 0.05},
    "AM": {"att": 0.40, "imp": 0.20, "cre": 0.35, "disc": 0.05},
    "W":  {"att": 0.45, "imp": 0.20, "cre": 0.30, "disc": 0.05},
    "ST": {"att": 0.65, "imp": 0.20, "cre": 0.10, "disc": 0.05},
}
# Yaraticilik alt skoru: asist / orta / faul yaptirma agirliklari. Ortalar yalnizca
# bekler icin anlamli bir yaraticilik gostergesi; digerlerinde agirligi dusuk tutulur
# (aksi halde cok orta yapan bir kanat, icine kat eden bir driplingciyi geride birakir).
CREATIVITY_WEIGHTS_DEFAULT = {"Ast_adj": 0.60, "Crs_adj": 0.15, "Fld_adj": 0.25}
CREATIVITY_WEIGHTS_WIDE_DEF = {"Ast_adj": 0.45, "Crs_adj": 0.30, "Fld_adj": 0.25}
CREATIVITY_WEIGHTS = {"FB": CREATIVITY_WEIGHTS_WIDE_DEF, "DF": CREATIVITY_WEIGHTS_WIDE_DEF}

# Takıma etki: oyuncu sahadayken takımın 90 dakikadaki gol farkı ve yediği gol. On-Off (sahada / kenarda
# farkı) Aralık 2026'da çıkarıldı: bir dönemdeki değeri sonraki maçlardakini hiç öngörmüyor (1.194 oyuncu,
# korelasyon 0,01) ve çıkarılınca geriye dönük test iyileşiyor.
IMPACT_WEIGHTS = {"PlusMinus_adj": (0.53, True), "OnGA_adj": (0.47, False)}

# Kalecilik alt skoru. FotMob: önlenen gol (xGOT'a göre kurtarılan fazladan gol). Ağırlık kaleciyle birlikte
# yeni kulübe giden ölçülerde. 90 dk'da kurtarış yok: takımda kalan kalecide tekrarlanıyor (korelasyon 0,44),
# takım değiştirende hiç (-0,04); yani kaleciyi değil önündeki savunmayı anlatıyor.
GK_WEIGHTS = {"SavePct_adj": (0.35, True), "Goals_Prevented_adj": (0.45, True),
              "CSPct_adj": (0.10, True), "GA90_adj": (0.10, False)}
# Lig gücünün kurtarışa etkisi: gol yeme oranı / katsayı^0,25. Lig değiştiren 112 kalecide ölçülen üs 0,16
# (%95 aralık -0,02 ile 0,34); saha oyuncularının üretimindeki gibi 1 değil.
GK_LEAGUE_EXPONENT = 0.25
MIN_LEAGUE_KEEPERS = 8  # önlenen gol lig ortalaması için

# Metrik puani = (1 - Z_BLEND) x yuzdelik dilim + Z_BLEND x olceklenmis z-skor.
# Yuzdelik dilim tek basina buyuklugu ezer (15 gol ile 4 gol ayni "%99" olur);
# z-skor ise farkin ne kadar buyuk oldugunu korur. z, +-Z_CAP ile sinirlanir.
Z_BLEND = 0.5
Z_CAP = 3.0

# Alt skorlar rol ICINDE hesaplanir; bu yuzden yalnizca o role anlamli olanlar tutulur.
# (Orn. kalecilerde neredeyse herkesin hucum degeri 0 oldugu icin tek bir asist z-skoru
# tavana vurdurur ve kaleciyi "en iyi hucumcu" gibi gosterirdi.)
OUTFIELD_SUB_SCORES = ["Attacking_Score", "Creativity_Score", "Defensive_Score"]
GK_SUB_SCORES = ["Goalkeeping_Score"]


def applicable_sub_scores(group: str) -> list:
    """Bir skor grubu (rol veya FBref mevkisi) icin anlamli alt skor sutunlari."""
    if group == "GK":
        return GK_SUB_SCORES + ["Discipline_Score"]
    if group in (None, "", "ALL"):
        return []  # Roller arasi: alt skorlar karsilastirilamaz
    return OUTFIELD_SUB_SCORES + ["Discipline_Score"]


# Rolu bilinmeyen oyuncular icin (onceki FBref mevki agirliklari)
BROAD_WEIGHTS = {
    "FW": {"att": 0.55, "imp": 0.20, "cre": 0.20, "disc": 0.05},
    "MF": {"att": 0.25, "imp": 0.20, "cre": 0.30, "def": 0.20, "disc": 0.05},
    "DF": {"att": 0.10, "imp": 0.20, "cre": 0.10, "def": 0.45, "disc": 0.15},
    "GK": {"gk": 0.85, "imp": 0.10, "disc": 0.05},
}


class FootballDataProcessor:
    """
    FBref 2026-2027 veri setini temizler, 90 dakika basina (Per 90) metrikleri uretir
    ve her oyuncuya kendi ROL grubu (kaleci, stoper, bek, ön libero, kanat, santrfor...)
    icinde, yuzdelik dilim ile z-skor karisimina dayali 0-100 arasi agirlikli
    'OptiScout_Score' hesaplar. Rol bilgisi Transfermarkt alt mevkisinden gelir; bilinmiyorsa
    FBref ana mevkisi (GK, DF, MF, FW) kullanilir.

    Ham per-90 degerleri (`*_p90`) tablolarda gosterilir; skorlama ve benzerlik
    ise kucuk orneklem etkisi azaltilmis (`*_adj`) degerler uzerinden yapilir.
    """

    def __init__(
        self,
        light_path: str = "data/players_data_light-2026_2027.csv",
        full_path: str = "data/players_data-2026_2027.csv",
        market_path: str = "data/market_values.csv",
        leagues_dir: str = "data/leagues",
        overrides_path: str = "data/position_overrides.csv",
        contract_overrides_path: str = "data/contract_overrides.csv",
        external_metrics: bool = True,
    ):
        """`external_metrics=False`: FotMob ve Sofascore metrikleri kullanılmaz (form geçmişi için:
        bu veriler eski tarihlerde yoktur, skorlar tarihler arasında kıyaslanamaz hale gelirdi)."""
        self.external_metrics = external_metrics
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.light_path = os.path.join(base_dir, light_path) if not os.path.isabs(light_path) else light_path
        self.full_path = os.path.join(base_dir, full_path) if not os.path.isabs(full_path) else full_path
        self.market_path = os.path.join(base_dir, market_path) if not os.path.isabs(market_path) else market_path
        self.leagues_dir = os.path.join(base_dir, leagues_dir) if not os.path.isabs(leagues_dir) else leagues_dir
        self.overrides_path = (os.path.join(base_dir, overrides_path)
                               if not os.path.isabs(overrides_path) else overrides_path)
        self.contract_overrides_path = (
            os.path.join(base_dir, contract_overrides_path)
            if not os.path.isabs(contract_overrides_path) else contract_overrides_path)
        self.source_file = None
        self.has_market_values = False

    def extra_league_files(self) -> list:
        """`data/leagues/` icindeki ek lig dosyalari (scripts/add_league.py ile uretilir)."""
        if not os.path.isdir(self.leagues_dir):
            return []
        return sorted(os.path.join(self.leagues_dir, f) for f in os.listdir(self.leagues_dir)
                      if f.lower().endswith(".csv"))

    def extra_league_names(self) -> list:
        """Ek lig dosyalarindaki lig adlari (ör. ['Süper Lig']); kenar cubugu ayarlari icin."""
        names = set()
        for path in self.extra_league_files():
            comps = pd.read_csv(path, usecols=["Comp"])["Comp"].dropna().astype(str).unique()
            names.update(" ".join(c.split()[1:]) if len(c.split()) > 1 else c for c in comps)
        return sorted(names)

    def load_raw_data(self) -> pd.DataFrame:
        found = [p for p in (self.full_path, self.light_path) if os.path.exists(p)]
        if not found:
            raise FileNotFoundError(f"Veri dosyasi bulunamadi: {self.light_path}")
        # İki dosya da varsa güncel olan: en yüksek dakika (dosya tarihi git ile değiştiği için
        # güvenilmez). Eşitlikte tam dosya (ilk sırada).
        path = found[0]
        if len(found) > 1:
            path = max(found, key=lambda p: pd.to_numeric(
                pd.read_csv(p, usecols=["Min"])["Min"], errors="coerce").max())
        main = pd.read_csv(path)
        main["Is_Reference"] = True  # Big-5: yüzdelik sıralamanın referans havuzu
        frames = [main]
        names = [os.path.basename(path)]
        for extra in self.extra_league_files():
            frames.append(pd.read_csv(extra).assign(Is_Reference=False))
            names.append(os.path.basename(extra))
        self.source_file = " + ".join(names)
        return pd.concat(frames, ignore_index=True, sort=False)

    def clean_and_engineer(self, min_minutes: int = 180, league_strength: dict = None) -> pd.DataFrame:
        """`league_strength`: {lig adı: katsayı}. None ise DEFAULT_LEAGUE_STRENGTH kullanılır.
        Verilmeyen Big-5 ligleri BIG5_LEAGUE_STRENGTH değerini, verilmeyen ek ligler
        UNKNOWN_LEAGUE_STRENGTH değerini alır."""
        strength = dict(BIG5_LEAGUE_STRENGTH)
        strength.update(DEFAULT_LEAGUE_STRENGTH if league_strength is None else league_strength)
        self.league_strength = strength
        df = self.load_raw_data().copy()
        if "Is_Reference" not in df.columns:
            df["Is_Reference"] = True
        df["Is_Reference"] = df["Is_Reference"].fillna(True).astype(bool)

        # 1. Metin Sutunlarini Tip-Guvenli Temizle (NaN float hatalarini engeller)
        df["Player"] = df["Player"].fillna("").astype(str).str.strip()
        df["Squad"] = df["Squad"].fillna("").astype(str).str.strip()
        df["Nation"] = df["Nation"].fillna("").astype(str)
        df["Comp"] = df["Comp"].fillna("").astype(str)
        df["Pos"] = df["Pos"].fillna("MF").astype(str)

        df["Nation_Clean"] = df["Nation"].apply(
            lambda x: str(x).split()[-1] if len(str(x).split()) > 0 else str(x)
        )
        df["League"] = df["Comp"].apply(
            lambda x: " ".join(str(x).split()[1:]) if len(str(x).split()) > 1 else str(x)
        )

        # 2. Pozisyonlari Ayristir (Or: 'FW,MF' -> Primary_Pos: 'FW', Secondary_Pos: 'MF')
        pos_split = df["Pos"].str.split(",", expand=True)
        df["Primary_Pos"] = pos_split[0].str.strip()
        if pos_split.shape[1] > 1:
            df["Secondary_Pos"] = pos_split[1].fillna("").str.strip()
        else:
            df["Secondary_Pos"] = ""
        df.loc[~df["Secondary_Pos"].isin(VALID_POSITIONS), "Secondary_Pos"] = ""

        df = df[df["Primary_Pos"].isin(VALID_POSITIONS)].copy()

        # 3. Yas: bos yas 0 ile doldurulmaz (0 yasindaki oyuncu yas filtrelerini ve
        # MILP yas ortalamasi kisitini bozar). Once dogum yilindan turet, o da yoksa at.
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
        df["Born"] = pd.to_numeric(df["Born"], errors="coerce")
        df["Age"] = df["Age"].fillna(SEASON_START_YEAR - df["Born"])
        df = df[df["Age"].notna() & (df["Age"] > 0)].copy()

        # 4. Benzersiz kimlik: isim tek basina benzersiz degil (ayni isimli farkli
        # oyuncular ve sezon icinde transfer olup iki satirda gorunen oyuncular var).
        df["Player_ID"] = df["Player"] + "|" + df["Born"].fillna(0).astype(int).astype(str)
        df["Row_Key"] = df["Player_ID"] + "|" + df["Squad"]
        df["Label"] = df["Player"] + " (" + df["Squad"] + ")"

        # Transfermarkt piyasa degerleri (scripts/build_market_values.py ile uretilir)
        df = self._attach_market_values(df)

        # 5. Sayisal Sutunlari Guvenli Sekilde Donustur
        numeric_cols = [
            "MP", "Starts", "Min", "90s", "Gls", "Ast", "G+A",
            "G-PK", "PK", "PKatt", "CrdY", "CrdR", "G+A-PK", "Sh", "SoT",
            "SoT%", "Sh/90", "SoT/90", "G/Sh", "G/SoT", "Crs", "TklW",
            "Int", "Fld", "Fls", "GA", "GA90", "SoTA", "Saves", "Save%",
            "W", "D", "L", "CS", "CS%", "PKsv",
            "PPM", "onG", "onGA", "+/-", "+/-90", "On-Off", "Min%",
        ]
        optional_advanced_cols = ["xG", "npxG", "xAG", "PrgC", "PrgP", "KP", "SCA", "GCA"]
        for col in numeric_cols + optional_advanced_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # FBref'in "90s" sütunu tek ondalığa yuvarlıdır (553 dk = 6,1); oranlar gerçek dakikadan
        # hesaplanır. Çok kısa sürede oran patlamasın diye payda en az yarım maçtır.
        df["90s_safe"] = (df["Min"] / 90.0).clip(lower=0.5)

        # 6. Ham "Per 90" Metrikleri (tablolarda gosterim icin)
        # DIKKAT: FBref'teki "G+A-PK" sutunu toplam degil, zaten 90 dakika basina
        # orandir. Tekrar 90'a bolunmemesi icin penaltisiz gol+asist SAYISI ayrica uretilir.
        df["NPGA"] = df["G-PK"] + df["Ast"]
        df["Def_Actions"] = df["TklW"] + df["Int"]

        # Topa sahip olma düzeltmesi (PAdj): Topu çok elinde tutan takımın oyuncuları daha az
        # savunma yapmak zorunda kalır; ham top kapma/araya girme sayısı onları haksız yere
        # düşük gösterir. Veride topa sahip olma oranı yok; takımın 90 dakikada yaptığı toplam
        # savunma aksiyonu vekil olarak kullanılır ve ligin ortalamasına göre ölçeklenir.
        df = self._possession_adjust(df)
        df = df.copy()  # çok sayıda sütun eklendi: tabloyu birleştir (pandas PerformanceWarning)
        df["Disc_Points"] = df["CrdY"] + 3 * df["CrdR"] + 0.2 * df["Fls"]

        df["Gls_p90"] = (df["Gls"] / df["90s_safe"]).round(2)
        df["Ast_p90"] = (df["Ast"] / df["90s_safe"]).round(2)
        df["GA_non_pk_p90"] = (df["NPGA"] / df["90s_safe"]).round(2)
        df["Crs_p90"] = (df["Crs"] / df["90s_safe"]).round(2)
        df["TklW_p90"] = (df["TklW"] / df["90s_safe"]).round(2)
        df["Int_p90"] = (df["Int"] / df["90s_safe"]).round(2)
        df["Def_Actions_p90"] = (df["Def_Actions"] / df["90s_safe"]).round(2)
        df["Fld_p90"] = (df["Fld"] / df["90s_safe"]).round(2)
        df["Fls_p90"] = (df["Fls"] / df["90s_safe"]).round(2)
        df["Saves_p90"] = (df["Saves"] / df["90s_safe"]).round(2)

        # 7. Kucuk orneklem duzeltmeli (shrinkage) metrikler. On bilgi (prior),
        # dakika filtresinden ONCE, oyuncunun ROL grubundan hesaplanir: bir kanat,
        # FBref onu "MF" ya da "FW" dese de kanat ortalamasina dogru cekilir.
        # Alt mevkisi bilinmeyen oyuncular icin FBref ana mevkisi kullanilir.
        df["Prior_Group"] = (
            df["TM_Sub_Position"].map(SUB_POSITION_TO_ROLE_GROUP).fillna(df["Primary_Pos"])
        )
        k90 = SHRINK_MINUTES / 90.0

        # 7a. FotMob gelişmiş metrikleri (xG, xA, ceza sahası teması, çizgi kıran pas...).
        # Eşleşmeyen ya da FotMob'un listelemediği oyuncuda boş kalır; skorlamada o metrik
        # atlanır ve ağırlığı diğerlerine dağıtılır.
        df = self._attach_fotmob(df, FOTMOB_PATH if self.external_metrics else "")
        df = self._attach_sofascore(df, SOFASCORE_PATH if self.external_metrics else "")
        for metrics, denom in ((FOTMOB_METRICS, "FM_90s"), (SOFASCORE_METRICS, "SS_90s")):
            for src, (adj, p90) in metrics.items():
                if src in df.columns:
                    df[adj] = self._shrink_rate(df, src, denom, k90)
                    df[p90] = (df[src] / df[denom].where(df[denom] > 0)).round(2)
                else:
                    df[adj] = df[p90] = np.nan
        # Profil ayrıntıları tek seferde eklenir (sütun sütun eklemek tabloyu parçalar, yavaşlatır).
        # Eski veri dosyasında ya da form geçmişinde sütun yoksa boş kalır.
        detail = df.reindex(columns=list(FOTMOB_DETAIL))
        per90 = detail.div(df["FM_90s"].where(df["FM_90s"] > 0), axis=0).round(2).rename(columns=FOTMOB_DETAIL)
        df = pd.concat([df.drop(columns=[c for c in FOTMOB_DETAIL if c in df.columns]), detail, per90], axis=1).copy()

        per90_map = {
            "Gls_adj": "Gls",
            "NPG_adj": "G-PK",
            "Ast_adj": "Ast",
            "GA_non_pk_adj": "NPGA",
            "Sh_adj": "Sh",
            "SoT_adj": "SoT",
            "Crs_adj": "Crs",
            "TklW_adj": "TklW",
            "Int_adj": "Int",
            "Def_Actions_adj": "Def_Actions",
            "Fld_adj": "Fld",
            "Fls_adj": "Fls",
            "Saves_adj": "Saves",
            "GA90_adj": "GA",
        }
        for new_col, num in per90_map.items():
            df[new_col] = self._shrink_rate(df, num, "90s_safe", k90)

        df["Discipline_adj"] = -1.0 * self._shrink_rate(df, "Disc_Points", "90s_safe", k90)

        # Takıma etki: oyuncu sahadayken takımın sonuçları (FBref "playing time" tablosu).
        # Eski veri dosyalarında bu sütunlar yoksa etki skoru nötr kalır.
        self.has_impact = all(c in df.columns for c in ["+/-", "onGA"])
        if self.has_impact:
            df["PlusMinus_adj"] = self._shrink_rate(df, "+/-", "90s_safe", k90)
            df["OnGA_adj"] = self._shrink_rate(df, "onGA", "90s_safe", k90)
        else:
            df["PlusMinus_adj"] = df["OnGA_adj"] = 0.0
        df["G_Sh_adj"] = self._shrink_rate(df, "G-PK", "Sh", SHRINK_SHOTS)
        # FBref'in tanımı: gol olmayan isabetli şut / isabetli şut (savunmanın çizgiden çıkardığı 1-2 şut
        # "Saves"te yoktur; Saves / SoTA kullanılsaydı profildeki Save% ile skor farklı olurdu)
        self._keeper_rates(df)
        df["CSPct_adj"] = 100.0 * self._shrink_rate(df, "CS", "MP", SHRINK_MATCHES)

        # 7b. Lig gücü: zayıf liglerdeki üretim, ortak sıralamaya girmeden önce indirilir
        df = self._league_adjust(df, self.league_strength)

        # 7c. Kulüp katsayısı: kadronun toplam piyasa değeri (süre filtresinden ÖNCE, tüm
        # oyuncular üzerinden). Transfer planında "bu oyuncu bu kulübe gelir mi?" sorusu için.
        # Sezon içinde kulüp değiştiren oyuncunun iki satırından yalnızca biri "güncel kulüp"
        # satırıdır: kadro değerine, kulübün mevcut 11'ine ve transfer adaylarına o girer.
        df["Is_Current_Club"] = self._current_club_flag(df)
        if "Market_Value_EUR" in df.columns:
            cur = df[df["Is_Current_Club"]].drop_duplicates("Row_Key")
            club_value = cur.groupby("Squad")["Market_Value_EUR"].sum(min_count=1)
            df["Club_Value_EUR"] = df["Squad"].map(club_value)
        else:
            df["Club_Value_EUR"] = np.nan

        # 8. Minimum Sure Filtresi
        df = df[df["Min"] >= min_minutes].copy()

        # 9. Yuzdelik Dilim ve OptiScout Skoru
        df = self._compute_position_scores(df)

        # 10. Guven duzeltmesi: az dakikada asiri iyi (ya da kotu) gorunen oyuncunun skoru
        # liginin ortalamasina cekilir. Dakika arttikca tam skoruna cikar.
        df = self._apply_confidence(df)

        return df.reset_index(drop=True)

    @staticmethod
    def _apply_confidence(df: pd.DataFrame) -> pd.DataFrame:
        """OptiScout_Score = T + (ham skor - T) x guven,  guven = sqrt(min(1, Min / esik)).

        T = oyuncunun ligindeki ham skorlarin dakika agirlikli ortalamasi (Big-5'te ~50, Süper Lig'de ~39).
        Herkesi 50'ye cekmek zayif liglerde az oynayani duzenli oynayan takim arkadasinin ustune cikariyordu.
        Kasim 2026'ya kadarki skorla SONRAKI maclarin performansi ongoruldugunde (900 dk alti, 1.146 gozlem)
        korelasyon 50 ile 0,407, lig ortalamasiyla 0,440 (farkin %90 araligi +0,026 ile +0,040). Gecen sezonki
        seviyeye cekmek de denendi; lig ortalamasinin ustune yalnizca 0,001 ekledigi icin kullanilmadi.

        Esik CONFIDENCE_MINUTES (900 dk ~ 10 tam mac); sezon basinda kimse bu kadar oynamamissa
        en cok oynayan oyuncunun dakikasinin %60'i alinir, boylece herkes topluca dusmez.
        Ham skor `OptiScout_Raw`, guven yuzdesi `Score_Confidence` sutunlarinda durur.
        Ornek: Big-5'te 336 dk oynayan ve ham skoru 79 olan forvet ~68'e iner; 900+ dk oynayan degismez.
        """
        if df.empty or "OptiScout_Score" not in df.columns:
            return df
        mins = pd.to_numeric(df["Min"], errors="coerce").fillna(0.0)
        threshold = min(CONFIDENCE_MINUTES, 0.6 * float(mins.max())) or CONFIDENCE_MINUTES
        conf = np.sqrt((mins / threshold).clip(0.0, 1.0))
        df["OptiScout_Raw"] = df["OptiScout_Score"]
        df["Score_Confidence"] = (100.0 * conf).round(0)
        target = pd.Series(50.0, index=df.index)
        if "League" in df.columns:
            by = df["League"]
            weighted = (df["OptiScout_Raw"] * mins).groupby(by).transform("sum") / mins.groupby(by).transform("sum")
            target = weighted.where(mins.groupby(by).transform("count") >= MIN_LEAGUE_PLAYERS, 50.0).fillna(50.0)
        df["OptiScout_Score"] = (target + (df["OptiScout_Raw"] - target) * conf).round(1)
        return df

    @staticmethod
    def _left_club_by_live_tm(df: pd.DataFrame) -> pd.Series:
        """Güncel (tarayıcıdan çekilen) Transfermarkt kadrolarına göre kulübünden ayrılmış satırlar.

        Bir lig için güncel kadro verisi varsa (data/tm_live_values.csv), o ligde oynamış bir oyuncu:
          * güncel verideki kulübü FBref kulübünden farklıysa, ya da
          * hiçbir güncel kadroda görünmüyorsa (ör. lig dışına, kiralık ya da serbest gitmiş)
        artık o kulüpte değildir. Güncel verisi olmayan liglerde hiçbir satır işaretlenmez
        (Kaggle kopyası eski olduğundan yeni transferleri "ayrılmış" sanmamak için).
        """
        out = pd.Series(False, index=df.index)
        if (not os.path.exists(TM_LIVE_PATH) or "TM_Player_ID" not in df.columns
                or not {"League", "Squad", "TM_Club"} <= set(df.columns)):
            return out
        try:
            live = pd.read_csv(TM_LIVE_PATH, usecols=["player_id", "tm_league", "current_club_name"])
        except (ValueError, OSError):
            return out
        live["player_id"] = pd.to_numeric(live["player_id"], errors="coerce")
        live = live.dropna(subset=["player_id"]).drop_duplicates("player_id", keep="last")
        live_club = dict(zip(live["player_id"].astype(int), live["current_club_name"]))
        live_ids = set(live_club)
        covered = {TM_CODE_TO_LEAGUE[c] for c in live["tm_league"].dropna().unique() if c in TM_CODE_TO_LEAGUE}
        pid = pd.to_numeric(df["TM_Player_ID"], errors="coerce")
        known = pid.notna()
        in_live = known & pid.fillna(-1).astype(int).isin(live_ids)

        def different_club(squad, tm) -> bool:
            # Ad yazımı farkları ("Banfield" / "Club Atlético Banfield") ayrılma sayılmasın
            a, b = set(normalize_club(squad).split()), set(normalize_club(tm).split())
            return not (a & b)

        # Kulüp, market_values.csv'deki TM_Club yerine doğrudan güncel kadrodan okunur: güncel veri yeni
        # eklendiğinde market_values.csv henüz yeniden üretilmemiş olsa da sonuç doğru kalır.
        # Kadronun çoğunluğunda görülen güncel ad o kulübün adıdır ("Corum FK" = "Yeni Çorumspor").
        cur = pd.Series([live_club.get(int(p)) if ok else None for p, ok in zip(pid.fillna(-1), in_live)],
                        index=df.index)
        majority = set()
        counts = pd.DataFrame({"Squad": df["Squad"], "Club": cur})[in_live].groupby(["Squad", "Club"]).size()
        for squad, grp in counts.groupby(level="Squad"):
            top, n = grp.idxmax()[1], grp.max()
            if n >= CLUB_MAJORITY_MIN_PLAYERS and n >= CLUB_MAJORITY_MIN_SHARE * grp.sum():
                majority.add((squad, top))
        moved_live = pd.Series([
            ok and (sq, c) not in majority and different_club(sq, c)
            for sq, c, ok in zip(df["Squad"], cur, in_live)], index=df.index)
        out |= moved_live
        # Hiçbir güncel kadroda yok: yalnızca sezonu süren (Avrupa takvimli) liglerde. Takvim yılıyla
        # oynanan liglerde (Arjantin, Brezilya, MLS) sezon bitti; güncel kadro yeni sezonundur.
        # Ayrıca kulübün kadrosu gerçekten çekilmiş olmalı (o kulübün en az 5 oyuncusu güncel veride):
        # çekilmemiş bir kulübün bütün oyuncuları "ayrılmış" sayılmasın.
        europe = covered - CALENDAR_YEAR_LEAGUES
        scraped = in_live.groupby(df["Squad"]).sum()
        squad_scraped = df["Squad"].map(scraped).fillna(0) >= 5
        out |= known & ~in_live & df["League"].isin(europe) & squad_scraped
        return out

    @staticmethod
    def _current_club_flag(df: pd.DataFrame) -> pd.Series:
        """Aynı kişinin (Player_ID) birden çok kulüp satırı varsa güncel kulübü işaretler.

        Transfermarkt kulübüyle uyuşan satır (Moved_Since_Snapshot False) güncel sayılır; hepsi
        uyuşuyor ya da hiçbiri uyuşmuyorsa en çok dakika alınan satır. Tek satırlı oyuncu her zaman
        güncel kulübündedir.
        """
        flag = pd.Series(True, index=df.index)
        if "Player_ID" not in df.columns:
            return flag
        left = df["Left_Club"].fillna(False).astype(bool) if "Left_Club" in df.columns else pd.Series(False, index=df.index)
        dup = df["Player_ID"].duplicated(keep=False)
        if not dup.any():
            return flag & ~left
        d = df.loc[dup, ["Player_ID", "Min"]].copy()
        moved = df.loc[dup, "Moved_Since_Snapshot"] if "Moved_Since_Snapshot" in df.columns else False
        d["_stays"] = ~left.loc[dup]
        d["_match"] = ~pd.Series(moved, index=d.index).astype(bool)
        d["_min"] = pd.to_numeric(d["Min"], errors="coerce").fillna(0)
        best = d.sort_values(["_stays", "_match", "_min"], ascending=[False, False, False]).drop_duplicates(
            "Player_ID").index
        flag.loc[dup] = False
        flag.loc[best] = True
        # Güncel Transfermarkt kadrosuna göre kulüpten ayrılmış oyuncu hiçbir kulüpte "güncel" değil
        return flag & ~left

    @staticmethod
    def _split_same_name_players(df: pd.DataFrame) -> pd.DataFrame:
        """Adı ve doğum yılı aynı ama Transfermarkt numarası farklı olanlar ayrı kişidir (ör. PSG'nin
        ve Genoa'nın Vitinha'sı): kimliklerine numara eklenir. Numarası bilinmeyen satır ortak
        kimlikte kalır. Row_Key değişmez; diğer veri dosyaları ona göre eşleşir."""
        if "Player_ID" not in df.columns:
            return df
        tm = pd.to_numeric(df["TM_Player_ID"], errors="coerce")
        clash = (tm.groupby(df["Player_ID"]).transform("nunique") > 1) & tm.notna()
        if clash.any():
            df.loc[clash, "Player_ID"] += "#" + tm[clash].astype(int).astype(str)
        return df

    def _attach_market_values(self, df: pd.DataFrame) -> pd.DataFrame:
        if os.path.exists(self.market_path):
            mv = pd.read_csv(self.market_path)
            wanted = ["Row_Key", "Market_Value_EUR", "TM_Sub_Position", "TM_Club",
                      "TM_Contract_Expiry", "TM_Foot", "TM_Height_cm", "TM_Player_ID"]
            for col in wanted:
                if col not in mv.columns:  # eski market_values.csv ile geriye uyumluluk
                    mv[col] = np.nan
            mv = mv[wanted].drop_duplicates("Row_Key")
            df = df.merge(mv, on="Row_Key", how="left")
            self.has_market_values = bool(mv["Market_Value_EUR"].notna().any())
        else:
            df["Market_Value_EUR"] = np.nan
            df["TM_Player_ID"] = np.nan
            df["TM_Club"] = None
            df["TM_Sub_Position"] = None
            df["TM_Contract_Expiry"] = np.nan
            df["TM_Foot"] = None
            df["TM_Height_cm"] = np.nan
        df = self._split_same_name_players(df)
        df["Moved_Since_Snapshot"] = moved_since_snapshot(df)
        df["Left_Club"] = self._left_club_by_live_tm(df)
        df = self._apply_contract_overrides(df)
        df["Market_Value_M"] = (df["Market_Value_EUR"] / 1e6).round(1)
        df = self._apply_position_overrides(df)
        return self._attach_contract_costs(df)

    def _apply_position_overrides(self, df: pd.DataFrame) -> pd.DataFrame:
        """`data/position_overrides.csv` ile alt mevkileri elle düzeltir.

        Transfermarkt verisi sezon başında alınmış bir anlık görüntüdür; sezon içinde
        mevkisi değişen (ör. bekten kanada çekilen) oyuncular burada düzeltilir.
        Sütunlar: Player, Squad, Sub_Position[, Note]. Squad boşsa tüm kulüplerde uygulanır.
        """
        df["Position_Source"] = np.where(df["TM_Sub_Position"].notna(), "Transfermarkt", "FBref")
        if not os.path.exists(self.overrides_path):
            return df
        ov = pd.read_csv(self.overrides_path, dtype=str).fillna("")
        missing = {"Player", "Sub_Position"} - set(ov.columns)
        if missing:
            raise ValueError(f"{self.overrides_path}: eksik sütun(lar) {sorted(missing)}")
        if "Squad" not in ov.columns:
            ov["Squad"] = ""
        bad = sorted(set(ov["Sub_Position"]) - set(SUB_POSITION_TO_ROLE_GROUP))
        if bad:
            raise ValueError(f"{self.overrides_path}: tanınmayan alt mevki(ler) {bad}. "
                             f"Geçerli değerler: {sorted(SUB_POSITION_TO_ROLE_GROUP)}")
        for row in ov.itertuples(index=False):
            mask = df["Player"] == row.Player.strip()
            if row.Squad.strip():
                mask &= df["Squad"] == row.Squad.strip()
            df.loc[mask, "TM_Sub_Position"] = row.Sub_Position
            df.loc[mask, "Position_Source"] = "Elle düzeltme"
        return df

    def _apply_contract_overrides(self, df: pd.DataFrame) -> pd.DataFrame:
        """`data/contract_overrides.csv` ile sözleşme bitişi ve piyasa değerini elle düzeltir.

        Sütunlar: Player, Squad, Contract_Expiry (YYYY-MM-DD)[, Market_Value_EUR, Note].
        Squad boşsa tüm kulüplerde uygulanır. Boş bırakılan alan değiştirilmez.

        Elle girilen DEĞER, oyuncunun güncel Transfermarkt çekiminde (tm_live_values.csv) değeri varsa
        kullanılmaz: yazın girilen bir tahmin, sonradan çekilen gerçek değeri ezmesin. Çekimden sonra
        yapılan bir düzeltme için isteğe bağlı `Date` (YYYY-MM-DD) sütunu yazılır; tarih çekimden
        yeniyse elle girilen değer geçerlidir.
        """
        df["Contract_Source"] = np.select(
            [df["Moved_Since_Snapshot"], df["TM_Club"].notna()],
            ["Yaz transferi", "Transfermarkt"], default="—",
        )
        df["Override_Expiry"] = pd.NaT
        path = self.contract_overrides_path
        if not os.path.exists(path):
            return df
        ov = pd.read_csv(path, dtype=str, skipinitialspace=True).fillna("")
        missing = {"Player", "Squad", "Contract_Expiry"} - set(ov.columns)
        if missing:
            raise ValueError(f"{path}: eksik sütun(lar) {sorted(missing)}")
        if "Market_Value_EUR" not in ov.columns:
            ov["Market_Value_EUR"] = ""
        if "Date" not in ov.columns:
            ov["Date"] = ""
        live_dates = self._live_value_dates()
        scraped = pd.to_numeric(df["TM_Player_ID"], errors="coerce").map(live_dates).fillna("").astype(str)
        df["Market_Value_EUR"] = df["Market_Value_EUR"].astype(float)
        for row in ov.itertuples(index=False):
            player, squad = row.Player.strip(), row.Squad.strip()
            expiry = value = None
            if row.Contract_Expiry.strip():
                try:
                    expiry = pd.to_datetime(row.Contract_Expiry.strip(), format="%Y-%m-%d")
                except ValueError:
                    raise ValueError(f"{path}: {player} için tarih '{row.Contract_Expiry}' "
                                     "okunamadı (beklenen biçim YYYY-MM-DD)") from None
            if row.Market_Value_EUR.strip():
                value = pd.to_numeric(row.Market_Value_EUR.strip(), errors="coerce")
                if not value > 0:
                    raise ValueError(f"{path}: {player} için Market_Value_EUR "
                                     f"'{row.Market_Value_EUR}' pozitif bir sayı olmalı")
            mask = df["Player"] == player
            if squad:
                mask &= df["Squad"] == squad
            if expiry is not None:
                df.loc[mask, "Override_Expiry"] = expiry
            if value is not None:
                newer = mask & ((scraped == "") | (scraped < row.Date.strip()))
                df.loc[newer, "Market_Value_EUR"] = float(value)
            if expiry is not None or value is not None:
                df.loc[mask, "Contract_Source"] = "Elle düzeltme"
                self.has_market_values |= bool(value is not None and mask.any())
        return df

    @staticmethod
    def _live_value_dates() -> dict:
        """Güncel Transfermarkt çekiminde değeri olan oyuncular: oyuncu no -> çekim tarihi."""
        try:
            live = pd.read_csv(TM_LIVE_PATH, usecols=["player_id", "market_value_in_eur", "scraped"])
        except (ValueError, OSError):
            return {}
        live = live.dropna()
        return dict(zip(live["player_id"].astype(float), live["scraped"].astype(str)))

    @staticmethod
    def _attach_contract_costs(df: pd.DataFrame) -> pd.DataFrame:
        """Sözleşme bitişinden tahmini transfer maliyeti (Est_Fee_EUR) üretir."""
        # Dosyada iki tarih biçimi var ("2029-06-30" ve "2026-06-30 00:00:00"); yalnızca gün kısmı okunur
        expiry = pd.to_datetime(df["TM_Contract_Expiry"].astype("string").str[:10], errors="coerce")
        # Veri tarihinden önce bitmiş görünen sözleşmeler eskimiş kayıttır (yenilenmiş olabilir)
        expiry = expiry.where(expiry >= TM_SNAPSHOT_DATE)
        # Veri tarihinden sonra kulüp değiştirenin TM sözleşmesi eski kulübe aittir
        moved = (df["Moved_Since_Snapshot"] if "Moved_Since_Snapshot" in df.columns
                 else pd.Series(False, index=df.index))
        expiry = expiry.mask(moved)
        # Elle girilen tarih hem TM verisini hem "kulüp değiştirdi" kuralını ezer
        if "Override_Expiry" in df.columns:
            override = pd.to_datetime(df["Override_Expiry"])
            expiry = expiry.mask(override.notna(), override)
            moved = moved & override.isna()
        years_left = (expiry - TRANSFER_WINDOW).dt.days / 365.25
        status = np.select(
            [moved, expiry.isna(), years_left <= 0.05, years_left <= 1.05],
            ["moved", "unknown", "free", "last_year"],
            default="long",
        )
        factor = pd.Series(status, index=df.index).map(
            {"free": FEE_FACTOR_FREE, "last_year": FEE_FACTOR_LAST_YEAR, "long": 1.0, "unknown": 1.0,
             "moved": 1.0}
        )
        # Takımdaki rol primi/indirimi (sözleşmesi biten oyuncuda kulübün pazarlık gücü yoktur)
        share = df["Min%"] if "Min%" in df.columns else pd.Series(np.nan, index=df.index)
        importance = np.select(
            [share >= KEY_PLAYER_MIN_SHARE, share < FRINGE_PLAYER_MIN_SHARE],
            ["key", "fringe"], default="regular",
        )
        importance = pd.Series(importance, index=df.index).where(share.notna(), "regular")
        imp_factor = importance.map(IMPORTANCE_FACTORS).where(pd.Series(status, index=df.index) != "free", 1.0)

        df["Importance"] = importance
        df["Importance_Label"] = importance.map(IMPORTANCE_LABELS)
        df["Key_Player"] = importance == "key"
        factor = (factor * imp_factor).mask(moved, imp_factor.clip(lower=FEE_FACTOR_RECENT_MOVE))
        # Kariyerinin sonundaki oyuncuya prim yok (kilit oyuncu / yeni imza): 33 yaşındaki bir
        # yıldızı piyasa değerinin üstünde alan kulüp bulunmaz; satışta da gelir şişmesin
        age = pd.to_numeric(df["Age"], errors="coerce") if "Age" in df.columns else pd.Series(np.nan, index=df.index)
        factor = factor.mask((age >= VETERAN_NO_PREMIUM_AGE) & (factor > 1.0), 1.0)
        df["Contract_Expiry"] = expiry.dt.strftime("%Y-%m")
        df["Contract_Years_Left"] = years_left.clip(lower=0).round(1)
        df["Contract_Status"] = status
        df["Contract_Label"] = pd.Series(status, index=df.index).map(CONTRACT_STATUS_LABELS)
        df["Est_Fee_EUR"] = df["Market_Value_EUR"] * factor
        df["Est_Fee_M"] = (df["Est_Fee_EUR"] / 1e6).round(1)
        return df

    @staticmethod
    def _attach_fotmob(df: pd.DataFrame, path: str = None) -> pd.DataFrame:
        path = FOTMOB_PATH if path is None else path
        if not os.path.exists(path):
            df["FM_90s"] = np.nan
            for col in FOTMOB_RATE_COLUMNS.values():
                df[col] = np.nan
            return df
        fm = pd.read_csv(path).drop_duplicates("Row_Key")
        fm["FM_npxG"] = _non_penalty_xg(fm, df)
        keep = ["Row_Key", "FM_Min"] + [c for c in FOTMOB_METRICS if c in fm.columns] \
            + [c for c in FOTMOB_RATE_COLUMNS if c in fm.columns] + [c for c in FOTMOB_DETAIL if c in fm.columns]
        df = df.drop(columns=[c for c in keep if c != "Row_Key" and c in df.columns])
        df = df.merge(fm[keep], on="Row_Key", how="left")
        df["FM_90s"] = df["FM_Min"] / 90.0
        df = df.rename(columns={k: v for k, v in FOTMOB_RATE_COLUMNS.items() if k in df.columns})
        return df

    @staticmethod
    def _attach_sofascore(df: pd.DataFrame, path: str = None) -> pd.DataFrame:
        path = SOFASCORE_PATH if path is None else path
        if not os.path.exists(path):
            df["SS_90s"] = np.nan
            for col in SOFASCORE_RATE_COLUMNS.values():
                df[col] = np.nan
            return df
        ss = pd.read_csv(path).drop_duplicates("Row_Key")
        keep = ["Row_Key", "SS_Min"] + [c for c in SOFASCORE_METRICS if c in ss.columns] \
            + [c for c in SOFASCORE_RATE_COLUMNS if c in ss.columns]
        df = df.drop(columns=[c for c in keep if c != "Row_Key" and c in df.columns])
        df = df.merge(ss[keep], on="Row_Key", how="left")
        df["SS_90s"] = df["SS_Min"] / 90.0
        df = df.rename(columns={k: v for k, v in SOFASCORE_RATE_COLUMNS.items() if k in df.columns})
        return df

    @staticmethod
    def _possession_adjust(df: pd.DataFrame) -> pd.DataFrame:
        team = df.groupby("Squad").agg(def_act=("Def_Actions", "sum"), mins=("Min", "sum"),
                                       league=("League", "first"))
        team["team_def_p90"] = team["def_act"] / (team["mins"] / 990.0).clip(lower=1.0)
        league_mean = team.groupby("league")["team_def_p90"].transform("mean")
        team["PAdj_Factor"] = (league_mean / team["team_def_p90"]).clip(PADJ_MIN, PADJ_MAX)
        df["PAdj_Factor"] = df["Squad"].map(team["PAdj_Factor"]).fillna(1.0)
        df["TklW_raw"], df["Int_raw"], df["Def_Actions_raw"] = df["TklW"], df["Int"], df["Def_Actions"]
        for col in ["TklW", "Int", "Def_Actions"]:
            df[col] = df[col] * df["PAdj_Factor"]
        return df

    @staticmethod
    def _league_adjust(df: pd.DataFrame, league_strength: dict) -> pd.DataFrame:
        """Küçültülmüş (_adj) metrikleri lig katsayısıyla ölçekler.

        Yüksek olması iyi metrik: pozitifse x*f, negatifse x/f (eksi artı/eksi daha da kötüleşir).
        Düşük olması iyi metrik (yenilen gol): x/f.

        Big-5 (referans) ligleri kendi katsayısını alır (verilmemişse 1.0). Ek liglerin katsayısı
        Big-5 ortalamasına göre tanımlı olduğundan, Big-5 katsayılarının ortalamasıyla çarpılır.
        """
        big5 = {lg: float(league_strength.get(lg, 1.0)) for lg in BIG5_LEAGUE_STRENGTH}
        big5_mean = float(np.mean(list(big5.values())))
        factor = df["League"].map(league_strength)
        if "Is_Reference" in df.columns:
            ref_factor = df["League"].map(big5).fillna(1.0)
            extra_factor = factor.fillna(UNKNOWN_LEAGUE_STRENGTH) * big5_mean
            factor = ref_factor.where(df["Is_Reference"], extra_factor)
        factor = factor.fillna(1.0).clip(lower=0.1, upper=1.5)
        df["League_Factor"] = factor
        if (factor == 1.0).all():
            return df
        for col in LEAGUE_SCALED_METRICS:
            if col in df.columns:
                x = df[col]
                df[col] = np.where(x >= 0, x * factor, x / factor)
        for col in LEAGUE_INVERSE_METRICS:
            if col in df.columns:
                df[col] = df[col] / factor
        # Kurtarış yüzdesi: kalecinin "gol yeme oranı" (100 - kurtarış%) zayıf ligde biraz büyütülür
        if "SavePct_adj" in df.columns:
            df["SavePct_adj"] = (100.0 - (100.0 - df["SavePct_adj"]) / factor ** GK_LEAGUE_EXPONENT).clip(lower=0.0)
        if "Goals_Prevented_adj" in df.columns and "GA90_adj" in df.columns:
            # Aynı etki gol cinsinden: ortalama yenen gol x üs x ln(katsayı)
            ref_gk = df["Primary_Pos"] == "GK"
            if "Is_Reference" in df.columns and (ref_gk & df["Is_Reference"]).any():
                ref_gk &= df["Is_Reference"]  # ek lig eklemek Big-5 skorlarını değiştirmesin
            mean_ga = df.loc[ref_gk, "GA90_adj"].mean()
            df["Goals_Prevented_adj"] += GK_LEAGUE_EXPONENT * np.log(factor) * mean_ga
        if "CSPct_adj" in df.columns:
            df["CSPct_adj"] = df["CSPct_adj"] * factor
        return df

    @staticmethod
    def _keeper_rates(df: pd.DataFrame) -> None:
        """Kurtarış yüzdesi ve önlenen gol, kalecinin KENDİ liginin ortalamasına göre ölçülür.

        Gol yeme oranı (yenen gol / isabetli şut) lig ortalamasına doğru çekilir, sonra Big-5 ortalamasına
        taşınır: ligler arasındaki şut kalitesi farkı (ör. Arjantin'de isabetli şutun %27'si, Hollanda'da %36'sı
        gol) kaleciye yazılmaz. Lig gücü ayrıca `_league_adjust` içinde uygulanır."""
        df["SavePct_adj"] = np.nan
        gk = df["Primary_Pos"] == "GK"
        if not gk.any():
            return
        k = df[gk]
        lg = k.groupby("League")[["GA", "SoTA"]].sum()
        ref = k[k["Is_Reference"]] if "Is_Reference" in k.columns and k["Is_Reference"].any() else k
        ref_rate = ref["GA"].sum() / max(ref["SoTA"].sum(), 1.0)
        league_rate = k["League"].map(lg["GA"] / lg["SoTA"].where(lg["SoTA"] > 0)).fillna(ref_rate)
        rate = (k["GA"] + SHRINK_SHOTS_FACED * league_rate) / (k["SoTA"] + SHRINK_SHOTS_FACED)
        rel = (rate / league_rate.where(league_rate > 0)).fillna(1.0)
        df.loc[gk, "SavePct_adj"] = 100.0 * (1.0 - rel * ref_rate)
        if "FM_Goals_Prevented" in df.columns:
            g = k["Goals_Prevented_adj"].where(k["FM_Goals_Prevented"].notna())
            by = g.groupby(k["League"])
            center = by.transform("mean").where(by.transform("count") >= MIN_LEAGUE_KEEPERS, 0.0)
            df.loc[gk, "Goals_Prevented_adj"] = k["Goals_Prevented_adj"] - center

    @staticmethod
    def _shrink_rate(df: pd.DataFrame, num: str, denom: str, k: float) -> pd.Series:
        """(sayi + grup_ortalamasi * k) / (payda + k). Payda kucukse deger
        grup (rol) ortalamasina yaklasir; payda buyudukce ham orana yakinsar."""
        # On bilgi yalnizca referans (Big-5) oyunculardan hesaplanir: ek lig eklemek
        # mevcut oyuncularin skorlarini degistirmez.
        ref = df[df["Is_Reference"]] if "Is_Reference" in df.columns else df
        ref = ref[ref[num].notna() & ref[denom].notna()]  # eksik veri (ör. FotMob) on bilgiyi bozmasin
        sums = ref.groupby("Prior_Group")[[num, denom]].sum()
        prior_map = (sums[num] / sums[denom].replace(0, np.nan)).fillna(0.0)
        prior = df["Prior_Group"].map(prior_map).fillna(0.0)
        return (df[num] + prior * k) / (df[denom] + k)

    def _compute_position_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Yuzdelik dilimler mumkun oldugunca ROL grubu icinde hesaplanir (bek bekle,
        kanat kanatla kiyaslanir) ve her rolun kendi agirliklari kullanilir.
        Transfermarkt alt mevkisi bilinmeyen oyuncular ile cok kucuk rol gruplari
        (< MIN_ROLE_GROUP oyuncu) FBref'in genis mevki grubu (DF/MF/FW) icinde puanlanir.
        `Score_Group` sutunu her oyuncunun hangi grupta puanlandigini gosterir.
        """
        for col in ["Attacking_Score", "Creativity_Score", "Defensive_Score",
                    "Goalkeeping_Score", "Discipline_Score", "Impact_Score", "OptiScout_Score"]:
            df[col] = 0.0

        sub_pos = df["TM_Sub_Position"] if "TM_Sub_Position" in df.columns else pd.Series(None, index=df.index)
        role = sub_pos.map(SUB_POSITION_TO_ROLE_GROUP)
        is_ref = df["Is_Reference"] if "Is_Reference" in df.columns else pd.Series(True, index=df.index)
        role_sizes = role[is_ref].value_counts()
        small_roles = set(role_sizes[role_sizes < MIN_ROLE_GROUP].index)
        use_role = role.notna() & ~role.isin(small_roles)
        df["Score_Group"] = np.where(use_role, role, df["Primary_Pos"])

        # 1) Rol gruplari
        for grp in ROLE_WEIGHTS:
            mask = use_role & (role == grp)
            if mask.any():
                self._score_group(df, mask, mask, ROLE_WEIGHTS[grp], grp)

        # 2) Genis FBref grubu: yuzdelik, mevkideki TUM oyuncular arasinda hesaplanir,
        # ama yalnizca rol skoru olmayan oyunculara yazilir.
        for pos, weights in BROAD_WEIGHTS.items():
            ref_mask = df["Primary_Pos"] == pos
            target_mask = ref_mask & ~use_role
            if target_mask.any():
                self._score_group(df, ref_mask, target_mask, weights, pos)

        return df

    @staticmethod
    def _score_group(df: pd.DataFrame, ref_mask: pd.Series, target_mask: pd.Series,
                     weights: dict, group: str) -> None:
        """`ref_mask` grubuna gore metrik puanlarini hesaplar, `target_mask` satirlarina yazar.

        Yuzdelik dilim ve z-skor, gruptaki REFERANS (Big-5) oyuncularin dagilimina gore
        hesaplanir; ek liglerin oyunculari bu dagilima yerlestirilir. Boylece yeni bir lig
        eklemek mevcut oyuncularin skorlarini degistirmez.
        """
        sub = df.loc[ref_mask | target_mask]
        if "Is_Reference" in sub.columns:
            ref_rows = sub["Is_Reference"] & ref_mask.loc[sub.index]
            if ref_rows.sum() < MIN_ROLE_GROUP:  # referans cok kucukse tum grup kullanilir
                ref_rows = ref_mask.loc[sub.index]
        else:
            ref_rows = ref_mask.loc[sub.index]

        def pct(col_name: str, ascending: bool = True) -> pd.Series:
            """0-100 metrik puani: yuzdelik dilim ile olceklenmis z-skorun karisimi."""
            if col_name not in sub.columns:
                return pd.Series(50.0, index=sub.index)
            col = sub[col_name].astype(float)
            ref_vals = np.sort(col[ref_rows].dropna().to_numpy())
            n = len(ref_vals)
            if n == 0:
                return pd.Series(50.0, index=sub.index)
            # pandas rank(pct=True, method="average") ile ayni formul, referansa gore
            left = np.searchsorted(ref_vals, col.to_numpy(), side="left")
            right = np.searchsorted(ref_vals, col.to_numpy(), side="right")
            ties = right - left
            if ascending:
                below = left
            else:
                below = n - right
            # Referans satiri: pandas ile birebir ayni -> (alttakiler + (esitler + 1) / 2) / n.
            # Disaridan gelen satir: referansa eklenmis gibi; kendisi de esitlerden biri sayilir
            # -> (alttakiler + (esitler + 2) / 2) / (n + 1).
            rank_vals = _rank_fraction(below, ties, n, ref_rows.to_numpy())
            rank = pd.Series(rank_vals * 100.0, index=sub.index).where(col.notna()).clip(0, 100).fillna(50.0)
            ref_series = col[ref_rows]
            mu, std = ref_series.mean(), ref_series.std(ddof=0)
            z = (col - mu) / std if std and std > 0 else col * 0.0
            if not ascending:
                z = -z
            z_scaled = (50.0 + (50.0 / Z_CAP) * z.clip(-Z_CAP, Z_CAP)).fillna(50.0)
            return (1.0 - Z_BLEND) * rank + Z_BLEND * z_scaled

        cre_w = CREATIVITY_WEIGHTS.get(group, CREATIVITY_WEIGHTS_DEFAULT)

        def wavg(items) -> pd.Series:
            """Ağırlıklı ortalama; değeri boş olan metrik (ör. FotMob verisi olmayan oyuncu)
            atlanır ve ağırlığı o satırda diğer metriklere dağıtılır."""
            num = pd.Series(0.0, index=sub.index)
            den = pd.Series(0.0, index=sub.index)
            for w, col, asc in items:
                if col not in sub.columns:
                    continue
                v = pct(col, asc).where(sub[col].notna())
                num += (w * v).fillna(0.0)
                den += w * v.notna()
            return (num / den.where(den > 0)).fillna(50.0)

        parts = {
            # FotMob: xG (şut kalitesi) ve rakip ceza sahasında topla buluşma (tehlikeli bölge).
            # Gol ve xG penaltısızdır: penaltıcı olmak takım tercihidir, hücum üretimi değil.
            "att": wavg([(0.30, "GA_non_pk_adj", True), (0.15, "NPG_adj", True), (0.10, "SoT_adj", True),
                         (0.05, "G_Sh_adj", True), (0.25, "npxG_adj", True), (0.15, "Box_Touches_adj", True)]),
            # FotMob: xA, yaratılan şans, çizgi kıran pas
            # Sofascore: son üçte birde isabetli pas ve top kaybı (az olan iyi)
            "cre": wavg([(0.50 * w, col, True) for col, w in cre_w.items()]
                        + [(0.20, "xA_adj", True), (0.15, "Chances_adj", True),
                           (0.15, "Line_Breaking_adj", True), (0.10, "Final_Third_Passes_adj", True),
                           (0.10, "Poss_Lost_adj", False)]),
            # FotMob: top kazanma ve son üçte birde top kazanma (önde pres)
            # Sofascore: kazanılan ikili mücadele ve hava topu
            "def": wavg([(0.30, "Def_Actions_adj", True), (0.15, "TklW_adj", True), (0.15, "Int_adj", True),
                         (0.20, "Recoveries_adj", True), (0.20, "Poss_Won_Att3rd_adj", True),
                         (0.15, "Duels_Won_adj", True), (0.10, "Aerials_Won_adj", True)]),
            "gk": wavg([(w, c, asc) for c, (w, asc) in GK_WEIGHTS.items()]),
            "disc": pct("Discipline_adj"),
            "imp": sum(w * pct(c, ascending=asc) for c, (w, asc) in IMPACT_WEIGHTS.items()),
        }
        overall = sum(weights.get(k, 0.0) * v for k, v in parts.items())

        idx = target_mask[target_mask].index
        df.loc[idx, "Attacking_Score"] = parts["att"].loc[idx].round(1)
        df.loc[idx, "Creativity_Score"] = parts["cre"].loc[idx].round(1)
        df.loc[idx, "Defensive_Score"] = parts["def"].loc[idx].round(1)
        df.loc[idx, "Goalkeeping_Score"] = parts["gk"].loc[idx].round(1)
        df.loc[idx, "Discipline_Score"] = parts["disc"].loc[idx].round(1)
        df.loc[idx, "Impact_Score"] = parts["imp"].loc[idx].round(1)
        df.loc[idx, "OptiScout_Score"] = overall.loc[idx].round(1)

        # Role uygulanamayan alt skorlar bos (NaN) birakilir
        not_applicable = OUTFIELD_SUB_SCORES if group == "GK" else GK_SUB_SCORES
        df.loc[idx, not_applicable] = np.nan


PENALTY_XG = 0.79  # bir penaltının xG'si (Opta/FotMob)


def _non_penalty_xg(fm: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    """Penaltısız xG = xG − 0,79 × kullanılan penaltı. Atılan penaltı FotMob'un gol listesinden (xG ile
    aynı maçlar), kaçırılan FBref'ten gelir. Süper Lig'de oyuncu sayfalarındaki gerçek değerle sınanır."""
    if "FM_xG" not in fm.columns:
        return pd.Series(np.nan, index=fm.index)
    pens = df.drop_duplicates("Row_Key").set_index("Row_Key")[["PK", "PKatt"]].apply(pd.to_numeric, errors="coerce")
    scored_fb, att = (fm["Row_Key"].map(pens[c]).fillna(0.0) for c in ("PK", "PKatt"))
    scored = fm["FM_Pen_Goals"].fillna(scored_fb) if "FM_Pen_Goals" in fm.columns else scored_fb
    return (fm["FM_xG"] - PENALTY_XG * (scored + (att - scored_fb).clip(lower=0))).clip(lower=0)


def _rank_fraction(below, ties, n: int, is_ref) -> np.ndarray:
    """Ortalama sıra / grup büyüklüğü (pandas rank(pct=True)). Referans satırı n kişilik gruptadır ve
    `ties` onu da sayar; dışarıdan gelen satır gruba eklenir: n + 1 kişi, eşitler + kendisi."""
    is_ref = np.asarray(is_ref, dtype=bool)
    return (below + (ties + np.where(is_ref, 1.0, 2.0)) / 2.0) / np.where(is_ref, n, n + 1)


def add_decision_score(df: pd.DataFrame, form_weight: float = 1.0, coach_weight: float = 0.0) -> pd.DataFrame:
    """
    Karar skoru iki adımda kurulur:

    1) Kalite = form_weight x OptiScout (bu sezonun formu)
              + (1 - form_weight) x Kalıcı Kalite (piyasa değerinin rol içindeki yüzdelik sırası)
    2) Karar  = (1 - coach_weight) x Kalite + coach_weight x Hoca Tercihi

    Hoca Tercihi (`Coach_Score`), oyuncunun kulübünde oynanabilecek dakikaların yüzde kaçını
    aldığıdır (FBref Min%). İstatistiklerin göremediği bilgiyi (antrenman, taktik uyum,
    sakatlık sonrası form) teknik direktörün tercihi üzerinden dolaylı olarak taşır: ör. bir
    yıldız kenarda kalıyorsa ilk 11'de onun yerine düzenli oynayan oyuncu öne çıkar.

    Sezonun ilk haftalarındaki veri gürültülüdür; piyasa değeri ise oyuncunun yıllara yayılan
    performansını ve itibarını yansıtır. Karar verici kaynaklara ne kadar güveneceğini seçer.
    Piyasa değeri bilinmeyen oyuncuda kalite yalnızca formdur; dakika payı bilinmeyende
    karar skoru yalnızca kalitedir.
    """
    d = df.copy()
    log_value = np.log(d["Market_Value_EUR"].where(d["Market_Value_EUR"] > 0))
    is_ref = d["Is_Reference"] if "Is_Reference" in d.columns else pd.Series(True, index=d.index)
    rep = pd.Series(np.nan, index=d.index)
    # Rol icindeki siralama referans (Big-5) oyunculara gore yapilir: ek lig eklemek
    # Big-5 oyuncularinin itibar skorunu degistirmez.
    for _, idx in d.groupby("Score_Group").groups.items():
        vals = log_value.loc[idx]
        ref_vals = np.sort(vals[is_ref.loc[idx]].dropna().to_numpy())
        if len(ref_vals) == 0:
            ref_vals = np.sort(vals.dropna().to_numpy())
        n = len(ref_vals)
        if n == 0:
            continue
        left = np.searchsorted(ref_vals, vals.to_numpy(), side="left")
        right = np.searchsorted(ref_vals, vals.to_numpy(), side="right")
        pct = _rank_fraction(left, right - left, n, is_ref.loc[idx].to_numpy()) * 100.0
        rep.loc[idx] = np.where(vals.notna(), np.clip(pct, 0, 100), np.nan)
    d["Reputation_Score"] = rep.round(1)
    w = float(np.clip(form_weight, 0.0, 1.0))
    quality = (w * d["OptiScout_Score"] + (1 - w) * d["Reputation_Score"]).fillna(d["OptiScout_Score"])
    share = d["Min%"] if "Min%" in d.columns else pd.Series(np.nan, index=d.index)
    d["Coach_Score"] = pd.to_numeric(share, errors="coerce").clip(0, 100).round(1)
    c = float(np.clip(coach_weight, 0.0, 1.0))
    decision = ((1 - c) * quality + c * d["Coach_Score"]).fillna(quality)
    d["Decision_Score"] = decision.round(1)
    return d

