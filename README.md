[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://optiscout-turkensar.streamlit.app)
[![tests](https://github.com/turkensar/optiscout-football-dss/actions/workflows/tests.yml/badge.svg)](https://github.com/turkensar/optiscout-football-dss/actions/workflows/tests.yml)

**Türkçe** · [English](README.en.md)

# ⚽ OptiScout: Data-Driven Football Scouting & Squad Optimization DSS

Avrupa'nın 5 büyük ligi (Premier League, La Liga, Serie A, Bundesliga, Ligue 1) ile **Süper Lig dahil 17 ek ligin** (toplam 22 lig, ~7.500 oyuncu) **2026-2027 sezonu FBref** verileri üzerine inşa edilmiş; **Veri Mühendisliği**, **İstatistiksel Benzerlik Analizi (stil + seviye hibrit benzerliği)**, **Makine Öğrenmesi (piyasa değeri regresyonu)** ve **Yöneylem Araştırması (Mixed-Integer Linear Programming - MILP)** yöntemlerini birleştiren interaktif bir **Karar Destek Sistemi (Decision Support System - DSS)**.

![OptiScout demo](images/demo.gif)

---

## 🎯 Projenin Amacı ve Çözülen Problemler

Modern futbol analitiğinde oyuncu izleme (scouting) ve kadro planlama süreçleri üç temel analitik probleme dayanır:
1. **Adil Performans Kıyaslaması:** Farklı süreler alan ve farklı rollerde (stoper, bek, ön libero, kanat, santrfor...) görev yapan oyuncuların 90 dakika başına (`Per 90`) normalize edilerek kendi rolleri içinde yüzdelik dilimlerle (`Percentile 0-100`) puanlanması.
2. **İkame & Fırsat Oyuncu Keşfi (Player Similarity):** Takımdan ayrılan veya yüksek maliyetli bir yıldız oyuncunun oyun profiline istatistiksel olarak en çok benzeyen genç yeteneklerin (U23 Wonderkid) çok boyutlu uzayda bulunması.
3. **Kısıtlı Kadro Optimizasyonu (Squad Building):** Taktik diziliş, **transfer bütçesi**, yaş ortalaması sınırı ve kulüp başına maksimum oyuncu kısıtları altında matematiksel olarak en yüksek verimi üreten İlk 11'in kurulması; bütçe arttıkça kadronun ne kadar iyileştiğinin (azalan getiri) ölçülmesi.
4. **Kulüp Boşluk Analizi & Transfer Planı:** Belirli bir kulübün mevcut kadrosundaki en zayıf mevkilerin bulunması ve sınırlı bütçe ile transfer sayısı altında takımı en çok iyileştirecek transferlerin seçilmesi.
5. **Fırsat Oyuncu Tespiti:** Performansına göre piyasa değeri düşük kalan, yani piyasanın henüz fiyatlamadığı oyuncuların bulunması.

---

## 🏗️ Sistem Mimarisi ve Metodoloji

| Modül | Dosya | Kullanılan Yöntem & Algoritma | Açıklama |
| :--- | :--- | :--- | :--- |
| **1. Veri Mühendisliği & Skorlama** | `data_processor.py` | Per-90 Normalizasyon & Rol Bazlı Yüzdelik Dilim (`Percentile Rank`) | Ham FBref verilerini temizler, oyuncuları Transfermarkt alt mevkilerine göre rol gruplarına ayırır, savunma metriklerini topa sahip olmaya göre düzeltir, oyuncunun takıma etkisini (sahadayken gol farkı) ölçer, az dakika alan oyuncuların şişmiş oranlarını **Bayesian shrinkage** ile rol ortalamasına çeker ve Hücum, Yaratıcılık, Savunma, Disiplin alt kırılımlarıyla `0-100` arası **OptiScout_Score** üretir. |
| **2. İkame Oyuncu Motoru** | `similarity_engine.py` | `StandardScaler` (Z-Score) + ağırlıklı `Cosine Similarity` + RBF mesafe çekirdeği | Oyuncuların rol bazlı Per-90 vektörlerini standartlaştırır. **Stil** (kosinüs: profilin yönü) ile **Seviye**yi (z-mesafesi: üretim hacminin yakınlığı) birleştirir: Benzerlik = Stil × (0,65 + 0,35 × Seviye). Böylece aynı profildeki ama çok daha üretken bir yıldız, %100 yerine ~%78 benzer çıkar. Birbirini tekrar eden metrikler (ör. Savunma Aksiyonu = Top Kapma + Pas Arası) yarım ağırlık alır. Model eğitimi gerektirmez, açıklanabilirdir. |
| **3. Optimum İlk 11 Çözücü** | `squad_optimizer.py` | Karışık Tamsayılı Doğrusal Programlama (`scipy.optimize.milp` - HiGHS Solver) | Seçilen formasyon (`4-3-3`, `4-2-3-1`, `3-5-2` vb.), **transfer bütçesi**, maksimum yaş ortalaması ve kulüp sınırı kısıtları altında toplam kadro skorunu maksimize eder; bütçe-performans eğrisini çizer ve **kulüp bazlı transfer planı** üretir. Formasyonlar Transfermarkt alt mevkilerine dayalı **taktik rollerle** (LB, CB, DM, AM, RW, ST...) tanımlanır. |
| **4. Piyasa Değeri Modeli** | `value_model.py` | Gradient boosting (+ yorum için Ridge), oyuncuya göre gruplu 5 katlı çapraz doğrulama (out-of-fold tahmin) | Performans, yaş, lig ve rolden beklenen piyasa değerini tahmin eder; gerçek değeri tahminin çok altında kalan üst dilim oyuncuları fırsat olarak listeler. |
| **5. Piyasa Değeri Eşleştirme** | `scripts/build_market_values.py` | İsim normalizasyonu + doğum yılı + kulüp benzerliği ile kademeli eşleştirme | FBref oyuncularını Transfermarkt piyasa değerleri, alt mevkileri ve sözleşme bitiş tarihleriyle eşleştirir ve `data/market_values.csv` dosyasını üretir. |
| **6. Ek Lig Ekleme** | `scripts/add_league.py` | FBref tablolarının oyuncu kimliğiyle birleştirilmesi | FBref'ten indirilen 5 tabloyu (standart, kaleci, şut, oynama süresi, çeşitli) ana veriyle aynı sütun biçimine çevirir ve `data/leagues/` klasörüne yazar. Uygulama bu klasördeki her ligi otomatik yükler. |
| **7. İnteraktif KDS Arayüzü** | `app.py`, `views/`, `ui/` | `Streamlit` (çok sayfalı) & `Plotly` | Rol bazlı oyuncu sıralaması, dört kadranlı aykırı değer (outlier) haritası, radar karşılaştırması, taktik tahtası ve bütçe-performans eğrisi sunar. |

---

## 📸 Uygulama Ekran Görüntüleri

### 1. Rol Bazlı Oyuncu Sıralaması
Skorlar rol içinde hesaplanır: kanatlar kanatlarla, bekler beklerle kıyaslanır.
![Rol bazlı sıralama](images/overview.png)

### 2. Dört Kadran Performans Haritası (Outlier Tespiti)
![Dört kadran haritası](images/quadrant.png)

### 3. Stil + Seviye Benzerliği ile İkame Oyuncu & Wonderkid Keşfi
Lamine Yamal'a benzeyen 23 yaş altı kanatlar. **Stil** profilin yönünü, **Seviye** üretim hacminin yakınlığını gösterir; Tidiam Gomis'in stili en benzeri (93,2) olsa da seviyesi daha düşük olduğu için Antonio Nusa'nın arkasında kalır.
![Benzerlik motoru](images/similarity.png)

### 4. Bütçe Kısıtlı Optimum İlk 11 (MILP) ve Taktik Tahtası
250 milyon € bütçeyle, Arda Güler ve Hakan Çalhanoğlu "Kesin oynasın" olarak kilitlenmiş çözüm (🔒). Model kalan dokuz yeri ve rolleri bu iki oyuncuya göre doldurur; Arda Güler doğal mevkisi (10 Numara) dışında merkez orta sahada oynatıldığı için skoru uygunluk katsayısıyla indirilir.
![Optimum ilk 11](images/optimal_xi.png)

### 5. Bütçe - Performans Eğrisi
Model farklı bütçeler için yeniden çözülür; eğrinin düzleştiği nokta ek harcamanın artık anlamlı getiri sağlamadığı bütçedir.
![Bütçe-performans eğrisi](images/budget_frontier.png)

### 6. Kulüp Boşluk Analizi & Transfer Planı
Galatasaray örneği (50 milyon € bütçe, en fazla 2 transfer): model en zayıf iki mevkiye, kaleye ve stopere transfer önerir (★ = yeni transfer). Altındaki şelale grafiği, ilk 11 ortalamasındaki +5,8 puanlık artışın ne kadarının hangi mevkiden geldiğini gösterir.
![Transfer planı](images/transfer_plan.png)

### 7. Fırsat Oyuncular (Piyasa Değeri Modeli)
Çizginin üstündeki sarı noktalar, rolünde üst %25'te oynayıp piyasa değeri performansına göre tahminin çok altında kalan oyunculardır.
![Fırsat oyuncular](images/value_opportunities.png)

---

## 🧮 Matematiksel Optimizasyon Modeli (MILP)

Kadro optimizasyon modülü, $N$ oyuncudan oluşan havuzda her oyuncu $i$ ve oynayabileceği her taktik rol $r \in E_i$ için ikili karar değişkeni $x_{i,r} \in \{0, 1\}$ tanımlayarak aşağıdaki modeli çözer:

$$\max \sum_{i=1}^{N} \sum_{r \in E_i} \left( \text{Score}_i \cdot \alpha_{i,r} \right) x_{i,r}$$

Burada $\alpha_{i,r}$ **rol uygunluk katsayısıdır**. Oyuncunun Transfermarkt alt mevkisinden gelir: doğal rolünde 1.0, yakın rollerde 0.80–0.95 arası (ör. sol bek sol kanat bekinde 1.0, sağ bekte 0.85; 10 numara kanatta 0.85). Alt mevkisi bilinmeyen oyuncular FBref ana mevkisine göre 0.9 katsayıyla değerlendirilir.

| Formasyon | Roller |
| :--- | :--- |
| `4-3-3` | GK · LB · CB×2 · RB · DM · CM×2 · LW · RW · ST |
| `4-2-3-1` | GK · LB · CB×2 · RB · DM×2 · AM · LW · RW · ST |
| `4-4-2` | GK · LB · CB×2 · RB · CM×2 · LM · RM · ST×2 |
| `3-5-2` | GK · CB×3 · LWB · RWB · DM · CM×2 · ST×2 |
| `3-4-3` | GK · CB×3 · LWB · RWB · CM×2 · LW · RW · ST |

**Kısıtlar (Constraints):**
* **Formasyon Rol Kısıtı:** Her rol $r$ için $\sum_{i} x_{i,r} = R_r$ (toplamda 11 oyuncuyu da garanti eder)
* **Kişi Başına Tek Seçim:** Aynı oyuncu (birden fazla rol değişkeni veya sezon içi transfer nedeniyle iki kulüp satırı olsa bile) en fazla bir kez seçilir: $\sum_{i \in \text{kişi}_j} \sum_{r} x_{i,r} \le 1$
* **Kulüp Kotası Kısıtı:** Her kulüp $c$ için $\sum_{i \in C_c} \sum_{r} x_{i,r} \le K_{\max}$
* **Maksimum Yaş Ortalaması Kısıtı:** $\sum_{i,r} \text{Age}_i \cdot x_{i,r} \le 11 \cdot \text{Age}_{\max}$
* **Bütçe Kısıtı:** $\sum_{i,r} \text{Value}_i \cdot x_{i,r} \le B$ (Value: Transfermarkt piyasa değeri, € cinsinden)
* **Kullanıcı Kilidi:** "Kesin oynasın" seçilen her oyuncu $i \in L$ için $\sum_{r} x_{i,r} = 1$; "Kullanma" seçilenler havuzdan çıkarılır. Kilitli oyuncular lig, kulüp ve yaş filtrelerinden etkilenmez; model kalan yerleri ve rolleri onlara göre en iyi şekilde doldurur. Kilitler diğer kısıtlarla çelişirse (ör. 4-3-3'e iki santrfor) model nedenini açıklar.

Bütçe kısıtı açıkken piyasa değeri bilinmeyen oyuncular havuzdan çıkarılır; aksi halde model maliyeti bilinmeyen oyuncuları "bedava" sanıp kadroya doldururdu.

---

## 💶 Bütçe Kısıtlı Kadro ve Bütçe-Performans Eğrisi

Karar vericinin asıl sorusu "en iyi 11 kim?" değil, **"bu bütçeyle kurabileceğim en iyi 11 kim?"** sorusudur. Model, aynı kısıtlarla farklı bütçe seviyeleri için tekrar çözülerek bir **bütçe-performans eğrisi** üretir. Örnek sonuçlar (4-3-3, kulüp başına en fazla 2, yaş ortalaması ≤ 26,5, yalnızca bu sezonun formu, maliyet = piyasa değeri):

| Bütçe | Rol Uyumlu Ortalama Skor | Harcanan |
| :--- | :--- | :--- |
| €25M | 66.2 | €25M |
| €50M | 70.6 | €49M |
| €100M | 73.9 | €94M |
| €200M | 76.3 | €179M |
| €400M | 77.8 | €366M |
| Sınırsız | 77.9 | €516M |

İlk €100M kadroyu ~8 puan iyileştirirken (€25M → €100M), sonraki €300M yalnızca ~4 puan ekler ve €400M'dan sonra eğri tamamen düzleşir. Bu noktadan sonra her ek puan çok daha pahalıdır. Bu tür bir "azalan getiri" analizi, transfer bütçesinin nereye kadar anlamlı olduğunu gösterir.

### Piyasa değeri verisi

Değerler, Transfermarkt verisinden derlenen açık lisanslı (CC0) [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) projesinin `players` tablosundan alınır.

> ⚠️ **Kaynak Temmuz 2026'dan beri güncellenmiyor.** transfermarkt-datasets projesinin otomatik veri toplama hattı Temmuz 2026 ortasından beri çalışmıyor; proje Eylül 2026'da güncellemelerin durduğunu ve yeniden başlama tarihi olmadığını duyurdu. Veri **6 Temmuz 2026** tarihlidir (piyasa değeri kayıtları 12 Haziran'a kadar); yaz transferleri, sözleşme uzatmaları ve 2026/27 kadroları yer almaz. Haftalık iş kaynağı yine indirir: dosya değişmediyse (aynı SHA-256 özeti) veri tarihi ilerletilmez, yalnızca yeni FBref oyuncuları eşleştirilir. Kaynak yeniden güncellenirse sistem bunu kendiliğinden fark eder.

Eşleştirmeyi yeniden üretmek için:

```bash
# players.csv(.gz) dosyasını data/ klasörüne indirin, ardından:
python scripts/build_market_values.py --tm data/players.csv.gz
```

FBref oyuncularının yaklaşık %90'ı eşleşir (Premier League %94, Ligue 1 %84). Eşleştirme kademelidir: tam isim → kelime kümesi → soyad + ilk ad öneki → bulanık benzerlik. Her adımda doğum yılı aynı olmalıdır. Belirsiz kalan eşleşmeler bilerek boş bırakılır.

---

## 🏟️ Kulüp Boşluk Analizi & Transfer Planı

"En iyi 11 kim?" sorusu bir kulüp için gerçekçi değildir; asıl soru **"Elimdeki kadroya, bu bütçeyle kimi eklersem takım en çok iyileşir?"** sorusudur. Bu modül üç adımda çalışır:

1. **Mevcut 11:** Kulübün kendi oyuncularıyla kurulabilecek en iyi 11 MILP ile bulunur. Kadroda bir rol için doğal oyuncu yoksa (ör. sol bek), bir saha oyuncusu o role **0.5 uygunluk katsayısıyla** zorunlu olarak yerleştirilir; bu, boşluğu skora yansıtır.
2. **Boşluklar:** Mevcut 11'de rol uyumlu skoru en düşük mevkiler listelenir.
3. **Transfer planı:** Kulübün kendi oyuncuları (maliyet 0) ve dış oyuncular (maliyet = piyasa değeri) aynı modele girer. Mevcut kısıtlara iki kısıt eklenir:

$$\sum_{i \in \text{Dış}} \sum_{r} \text{Value}_i \cdot x_{i,r} \le B \qquad \sum_{i \in \text{Dış}} \sum_{r} x_{i,r} \le N_{\text{transfer}}$$

Kimin alınacağına **ve kimin yedeğe düşeceğine** model kendisi karar verir; örneğin yeni bir bek alınınca, daha önce o rolde zorunlu oynayan stoper kendi mevkisine döner. Ayrıca her boşluk için, bütçeye sığan ve mevcut oyuncudan daha iyi olan alternatif adaylar listelenir; böylece karar verici tek bir "optimum" öneriyle sınırlı kalmaz.

**Oyuncu satışı (isteğe bağlı):** Kulübün her oyuncusu için ek bir ikili değişken $s_i$ ("satılsın mı?") tanımlanır. Satılan oyuncu sahada olamaz ve satış geliri bütçeye eklenir:

$$\sum_{i \in \text{Dış}} \sum_{r} \text{Bedel}_i \cdot x_{i,r} \;\le\; B + \sum_{i \in \text{Kulüp}} \text{Gelir}_i \cdot s_i \qquad \sum_{r} x_{i,r} + s_i \le 1 \qquad \sum_i s_i \le N_{\text{satış}}$$

Satış geliri de gerçekçi bedelle hesaplanır (sözleşmesi biten oyuncu az, kilit oyuncu primli getirir) ve hedef fonksiyondaki çok küçük bir ceza sayesinde bir oyuncu yalnızca satışı daha iyi bir transferi finanse ediyorsa satılır.

**Kilit oyuncular ve insan kararı:** Takım dakikalarının ≥ %65'ini oynayan **kilit oyuncular varsayılan olarak satışa kapalıdır**; bir kulüp formdaki kilit oyuncusunu yalnızca sayısal bir iyileşme için satmaz. Kullanıcı "satışa kapalı oyuncular" listesine istediği oyuncuyu ekleyip çıkarabilir: model öneri yapar, karar karar vericinindir. Örneğin sıfır bütçeli bir senaryoda Real Madrid, kilit oyuncularına dokunmadan rotasyon ve kenar oyuncularını (Dumfries, Rüdiger) satıp gelirle bir stoper, bir sol bek ve bir orta saha alır; rol uyumlu skor 63,3'ten 68,5'e çıkar.

**Örnek (Juventus, 4-3-3, €30M, en fazla 1 transfer, yalnızca form):** Kadroda doğal sol bek olmadığı için bir stoper (Lucumí) sol bekte oynar ve rol uyumlu skoru 26,1'e düşer. Model €7M'luk bir sol bek önerir ve takımın rol uyumlu ortalaması 52,0'den 56,4'e çıkar. Bütçe €50M ve 2 transfere çıkınca bir santrfor da eklenir.


**İyileşme nereden geliyor? (delta grafiği)** Plan, mevcut 11 ile transfer sonrası 11'i mevki mevki eşleştirir. Aynı rolde kalan oyuncu kendisiyle eşlenir; değişen mevkilerde "giden → gelen" çifti oluşur. Her mevkideki farkın 11'e bölümü bir şelale (waterfall) grafiğinde gösterilir. Çubukların toplamı, iki 11'in ortalama skoru arasındaki farka tam olarak eşittir. Böylece "+8 puanın ne kadarı kaleciden, ne kadarı sol bekten geldi" sorusu yanıtlanır; ★ işaretsiz çubuklar kadro içi yer değişikliklerini gösterir.
---

### 🧩 Mevki verisi ve elle düzeltme

FBref yalnızca kaba mevki verir (DF/MF/FW). Bek, kanat, ön libero gibi roller Transfermarkt alt mevkisinden gelir:

* **Eşleştirme kontrolü:** Transfermarkt kaydı FBref mevkisiyle açıkça çelişiyorsa (örneğin orta saha oyuncusu bir kaleciyle eşleşmişse) bu başka bir kişidir ve eşleştirme reddedilir.
* **Yalnızca mevki için kayıt:** Güncel piyasa değeri olmayan ya da eski bir kayıt, isim birebir tutuyorsa yalnızca mevki için kullanılır; değer ve sözleşme boş bırakılır. Bu sayede 207 oyuncunun mevkisi bilinir hale geldi.
* **Bekler taraf değiştirmez:** Ters ayaklı kanat oyuncusu yaygındır ama bek nadiren taraf değiştirir. Sol ayaklı bir sol bek sağ bekte ancak 0.6 uyumla oynayabilir. Ayağı hedef tarafa uygunsa ya da iki ayağını da kullanıyorsa ceza uygulanmaz.
* **Elle düzeltme:** Transfermarkt verisi sezon başında alınmış bir anlık görüntüdür. Sezon içinde mevkisi değişen oyuncular `data/position_overrides.csv` dosyasıyla düzeltilir:

```csv
Player,Squad,Sub_Position,Note
Örnek Oyuncu,Galatasaray,Left Winger,sezon içinde kanada çekildi
```

`Sub_Position` Transfermarkt'ın İngilizce alt mevki adlarından biri olmalıdır (Goalkeeper, Centre-Back, Left-Back, Right-Back, Defensive Midfield, Central Midfield, Attacking Midfield, Left Midfield, Right Midfield, Left Winger, Right Winger, Second Striker, Centre-Forward). `Squad` boş bırakılırsa oyuncu tüm kulüplerde düzeltilir. Sahada doğal mevkisi dışında oynatılan oyuncunun asıl mevkisi etiketinde gösterilir.

### 🧭 Gerçekçi transfer hedefleri (kulüp ve oyuncu katsayıları)

Gerçekçilik kuralı olmadan model her kulübe skor/fiyat oranı en iyi birkaç oyuncuyu önerir. Denemede 40 kulübün 14'üne Rodri, 12'sine Harry Kane önerildi; bunlara küçük kulüpler de dahildi. Bu yüzden aday havuzu iki katsayıyla süzülür:

* **Kulüp katsayısı** = kadronun toplam Transfermarkt değeri. Bir oyuncu, mevcut kulübünün değerinin en az **%50'si** kadar değerli bir kulübe aday gösterilir (Rennes'in sol beki Alanyaspor'a önerilmez). Kariyerinin sonundaki oyuncular daha kolay alt seviyeye iner; bu yüzden **31 yaş ve üstü** için eşik **%35**'tir.
* **Oyuncu katsayısı** = oyuncunun piyasa değeri ve tahmini bonservisi. İkisi de alıcı kulübün toplam kadro değerinin **%12'sini** geçemez (kulüplerin rekor transferleri genelde kadro değerinin %8-12'si civarındadır; ~€260M'lık kadro için en fazla ~€31M). Oran arayüzde "En pahalı transfer" ayarıyla değiştirilebilir.
* **Yıldız kuralı:** Kadro değeri alıcının **1,5 katı** ve üstü olan bir kulübün **kilit oyuncusu** (31 yaş altı) aday gösterilmez (Roma'nın golcüsü Fenerbahçe'ye önerilmez).
* **Kariyer sonu indirimi:** 32 yaş ve üstü oyuncuya kilit oyuncu / yeni imza primi uygulanmaz; tahmini bonservisi (ve satış geliri) piyasa değerini geçmez.

**Öncelikli mevkiler:** "🎯 Mutlaka takviye edilecek mevkiler" seçilirse model her seçilen mevkiye mutlaka dışarıdan bir oyuncu alır (ör. "sol kanat, sağ bek, forvet ve 8 numara şart"). Bu mevkiler boşluk ve aday listelerinin başında gösterilir.

Bu kurallarla aynı oyuncunun önerildiği en fazla kulüp sayısı 14'ten 5'e düştü. Kural arayüzden kapatılabilir; %50'lik eşik "Kulüp seviyesi toleransı" ayarıyla değiştirilebilir. Eşikler varsayımdır: maaş, oyuncunun isteği ve Avrupa kupası gibi etkenler modelde yoktur.

## 💶 Güncel Transfermarkt Değerleri (elle çekim)

Kaggle'daki Transfermarkt kopyası (`davidcariboo/player-scores`) Temmuz 2026'dan beri güncellenmiyor.
Transfermarkt'ın kendi piyasa değeri güncellemeleri (ör. Aralık 2026) lig lig, kulüplerin kadro
sayfalarından tarayıcıyla, yavaş (sayfa başına birkaç saniye) çekilir ve `scripts/import_tm_live.py`
ile `data/tm_live_values.csv`'ye yazılır.

- `build_market_values.py` bu dosyayı Kaggle verisinin üstüne yazar: aynı oyuncu numarasında kulüp, değer,
  sözleşme, mevki ve ayak güncellenir; Kaggle'da olmayan yeni oyuncular eklenir. Bir lig yeniden
  çekildiğinde o ligin eski satırları değiştirilir.
- Çekilen ligler ve tarihleri `data_versions.json > transfermarkt_live`'da tutulur ve kenar çubuğunda görünür.
- Kulübünden ayrılma ("Left_Club") doğrudan bu dosyadaki güncel kulübe bakılarak belirlenir: oyuncu güncel
  kadroda başka bir kulüpte görünüyorsa ya da güncel verisi olan (Avrupa takvimli) bir ligde hiçbir kadroda
  yoksa eski kulübünde sayılmaz. Bu sayede yeni bir lig çekildiğinde `market_values.csv` yeniden üretilmeden de
  sonuç doğrudur. Kulüp adı yazım farkları ("Corum FK" / "Yeni Çorumspor") kadro çoğunluğuyla eşlenir.
- Transfermarkt'ın kullanım şartları otomatik çekmeyi yasaklar; yalnızca ticari olmayan kullanım için,
  seyrek ve yavaş yapılır. Doğrulama ekranı çıkarsa çekim durdurulur.

## 📊 FotMob Gelişmiş Oyuncu Metrikleri

FBref, Ocak 2026'da Opta verisi gidince xG, progresif pas gibi gelişmiş istatistikleri kaldırdı. Bu
boşluk FotMob'un sezon istatistik dosyalarıyla doldurulur (`scripts/update_fotmob_players.py` →
`data/fotmob_players.csv`, 22 lig; haftalık GitHub işi de yeniler).

- **Metrikler:** xG, xA, xGOT, yaratılan şans, büyük fırsat yaratma, rakip ceza sahasında topla
  buluşma, çizgi kıran pas, top kazanma, son üçte birde top kazanma, savunma aksiyonu, dripling,
  pas isabeti, kalecide önlenen gol ve FotMob reytingi.
- **Eşleştirme:** FotMob takımı → FBref kulübü, sonra aynı kulüp içinde oyuncu adı. 90+ dakika oynayan
  oyuncuların ligine göre %89-100'ü eşleşir.
- **Skora katkı:** Hücumda xG (%25) ve ceza sahası teması (%15); yaratıcılıkta xA (%20), yaratılan şans
  (%15) ve çizgi kıran pas (%15); savunmada top kazanma (%20) ve önde top kazanma (%20); kalecilikte
  önlenen gol (%45). Bu metrikler de diğerleri gibi küçük örneklem ve lig gücü düzeltmesinden geçer.
- **Yalnızca profilde gösterilenler:** müdahale, pas arası, uzaklaştırma, blok, şuta yol açan hata,
  yaptırılan ve kazandırılan penaltı, kaçırılan büyük şans, isabetli uzun top; kalecide yüksek top alma ve
  kaleden çıkış. Bunlar skora, benzerliğe ve değer modeline girmez (`data_processor.FOTMOB_DETAIL`).
  Şuta yol açan hata Arjantin ve Çekya'da verilmiyor. FotMob 90 dakikalık listelere yalnızca takımının
  maçlarının yaklaşık yarısında oynayanları alır; sınırın altındaki oyuncuda bu metrikler boştur.
- **Oyuncu sayfalarından gelenler (Süper Lig ve 5 büyük lig):** çalım yeme, isabetli orta, penaltısız xG, oyuncu
  sahadayken yenen gol ve rakibin xG'si, gollerin atılış biçimi, kalecide gole yol açan hata
  (`scripts/update_fotmob_pages.py` → `data/fotmob_pages.csv`). Profilde gösterilir, skora girmez. Her oyuncunun
  sayfası tek tek ve yavaş okunduğu için haftalık işe bağlı değildir; elle yenilenir. Uzun çekimde `--missing`
  kullanılır (`--big5 --missing --min-minutes 270`): ara ara kaydeder, yarıda kesilirse aynı komut kaldığı yerden devam eder.
- **Eksik veri:** FotMob'un listelemediği oyuncuda o metrik atlanır ve ağırlığı diğer metriklere dağılır
  (ne 0 ne 50 sayılır). İki durum vardır: takımının maçlarının yaklaşık yarısından azında oynayanlar (çizgi kıran
  pas, ceza sahası teması, top kazanma...) ve FotMob'un o istatistiği hiç vermediği ligler (Hırvatistan, Çekya ve
  Sırbistan'da xG, xA ve önlenen gol; Arjantin'de ceza sahası teması ve önde top kazanma). PPDA hiçbir ücretsiz kaynakta tüm ligler için yok; önde pres için "son üçte birde top
  kazanma" kullanılır.

## 🥊 Sofascore Metrikleri (ikili mücadele, hava topu, top kaybı)

FotMob'da olmayan birkaç metrik Sofascore'un sezon istatistiklerinden gelir. Sofascore otomatik
istekleri engellediği için veri, turnuva sayfası tarayıcıda açıkken yavaşça çekilir, JSON olarak
kaydedilir ve `scripts/import_sofascore.py` ile FBref oyuncularıyla eşleştirilip
`data/sofascore_players.csv`'ye yazılır (22 lig; 90+ dakika oynayanların ligine göre %82-100'ü eşleşir).

- **Metrikler:** kazanılan ikili mücadele ve hava topu (sayı ve yüzde), yerde ikili mücadele yüzdesi,
  top kaybı, son üçte birde isabetli pas, kilit pas, Sofascore reytingi.
- **Skora katkı:** savunmada kazanılan ikili mücadele (%15) ve hava topu (%10); yaratıcılıkta son üçte
  birde pas (%10) ve top kaybı (%10, az olan iyi). Eksik veride metrik atlanır.
- İkame aramasında da kullanılır; kafa kafaya kartları role göre hava topu, ikili mücadele yüzdesi ve
  top kaybını gösterir. Veri haftalık işle yenilenmez; elle, seyrek yenilenir.

## 🎨 Takım Stili Uyumu

Fenerbahçe ya da Galatasaray gibi topa sahip olan, rakiplerinin kapanıp az alan verdiği bir takım için,
benzer rolde oynayan takımlardan gelen oyuncular daha az uyum riski taşır: kontra oynayan bir takımın
yıldızı aynı rakamları kapalı savunmalara karşı üretemeyebilir.

- **Veri:** FotMob'un takım sezon istatistikleri (`scripts/update_team_style.py` → `data/team_style.csv`),
  22 ligin tamamı. Haftalık GitHub işi dosyayı da yeniler; FotMob'a ulaşılamazsa eski dosya kalır.
  Lig ve sezon numaraları `data/fotmob_leagues.json`'dadır (sezon numarası her sezon değişir).
- **Profil:** topa sahip olma (ağırlık 2), xG payı = xG / (xG + yenen xG) (1,5; xG verilmeyen liglerde gol
  payı), rakip ceza sahasında maç başı topla buluşma (1,5), isabetli pas (1), uzun top oranı (0,7), son
  üçte birde top kazanma / önde pres (1), top kapma + araya girme (0,7), isabetli orta (0,5).
  Her özellik **takımın kendi ligine göre** z-skoruna çevrilir; böylece Süper Lig'de ligini domine eden
  takım, Hollanda ya da Yunanistan'da aynı rolü oynayan takımla eşleşir.
- **Uyum (0-1):** ağırlıklı ortalama kare farkın RBF çekirdeği, `exp(-0,5·d²)`.
- **Kullanım:** kenar çubuğundaki *Takım stili uyumu* ağırlığı (varsayılan %20) ile transfer planında
  (MILP amaç fonksiyonu) ve ikame aramasında (sıralama) aday skoru `1 + ağırlık × (uyum − 0,5)` ile çarpılır.
  Raporlanan skorlar değişmez; tablolarda "Takım Stili" sütunu görünür. Transfer Planlayıcı sayfasında kulübün stil profili ve
  stile en yakın takımlar listelenir.
- **Sınırlama:** PPDA yerine "son üçte birde top kazanma" kullanılır; FotMob verisi yalnızca ticari olmayan
  kullanım içindir ve repoya yalnızca takım düzeyindeki toplam/ortalama sayılar yazılır.

## 📝 Sözleşme Durumu ve Tahmini Transfer Bedeli

Piyasa değeri, bir oyuncunun gerçekte kaça alınabileceğini her zaman göstermez. Sözleşmesi bitmek üzere olan bir oyuncuyu kulübü bedelsiz kaybetmemek için ucuza satar; sözleşmesi bitmiş oyuncu ise bedelsiz gelir. OptiScout, Transfermarkt'taki sözleşme bitiş tarihini kullanarak bir sonraki yaz transfer dönemi (1 Temmuz 2027) için **tahmini transfer bedeli** hesaplar:

| Sözleşme durumu (Temmuz 2027) | Tahmini bedel |
| :--- | :--- |
| Bitmiş (bedelsiz) | Piyasa değerinin %15'i (imza ücreti, menajer payı gibi masraflar) |
| Son yılında (2028'de bitiyor) | Piyasa değerinin %60'ı |
| Daha uzun / bilinmiyor | Piyasa değerinin tamamı |

Bedel ayrıca oyuncunun **takımındaki rolüne** göre ayarlanır, çünkü bir kulüp formdaki kilit oyuncusunu piyasa değerine bırakmaz:

| Takımdaki rol (takım dakikalarından aldığı pay) | Çarpan |
| :--- | :---: |
| Kilit oyuncu (≥ %65) | ×1.40 |
| Rotasyon (%40–65) | ×1.00 |
| Kenarda (< %40) | ×0.75 |

Sözleşmesi biten oyuncuya rol primi uygulanmaz (kulübün pazarlık gücü yoktur).

**Veri tarihinden sonra kulüp değiştirenler.** FBref'teki kulüp ile Transfermarkt'taki kulüp farklıysa oyuncu anlık görüntüden sonra transfer olmuştur ve kayıtlı sözleşme eski kulübe aittir. Bu oyuncularda sözleşme tarihi kullanılmaz, indirim uygulanmaz ("Yaz transferi – sözleşme bilgisi güncel değil") ve bedel en az piyasa değerinin 1.2 katıdır (`FEE_FACTOR_RECENT_MOVE`; kilit oyuncuda ×1.4). Gerekçe: yeni imza atmış bir oyuncunun kulübü onu hemen satmak zorunda değildir ve az önce ödediği bedelin üstünü ister. 1.2 bir varsayımdır. Kulüp adları sadeleştirilerek karşılaştırılır; adı hiç benzemeyen kulüpler için kadronun çoğunluğunda görülen Transfermarkt adı da aynı kulüp sayılır. Yükselen takımlarda Transfermarkt kulübü yıllar öncesinin kaydı olabilir: bu oyuncular da "yaz transferi" görünür, yani 1.2 çarpanı bazılarında bedeli olduğundan yüksek gösterebilir.

**Elle düzeltme.** Bilinen transfer ve uzatmalar `data/contract_overrides.csv` dosyasına yazılır; bu değerler Transfermarkt verisini ve yukarıdaki kuralı ezer. Boş bırakılan alan değiştirilmez. Tek istisna: oyuncunun güncel Transfermarkt çekiminde değeri varsa elle girilen **değer** kullanılmaz (yazın girilen tahmin, sonradan çekilen gerçek değeri ezmesin). Çekimden sonraki bir düzeltme için `Date` (YYYY-MM-DD) sütunu eklenir.

```csv
Player,Squad,Contract_Expiry,Market_Value_EUR,Note
Lassine Sinayoko,Paris FC,2029-06-30,8000000,"Auxerre'den Temmuz 2026, ~8M€"
```

Kenar çubuğundaki "Gerçekçi transfer bedeli" seçeneğiyle açılıp kapatılabilir; açıkken bütçe kısıtı, transfer planı, satış gelirleri ve fırsat listesi bu tahmini bedeli kullanır.

**Etkisi en çok küçük bütçelerde görülür** (4-3-3, kulüp başına en fazla 2, yaş ortalaması ≤ 26,5, yalnızca form):

| Bütçe | Yalnızca piyasa değeri | Sözleşme durumu dahil |
| :--- | :---: | :---: |
| €10M | 60.9 | **67.1** |
| €25M | 66.2 | **70.1** |
| €50M | 70.6 | **72.9** |
| €100M | 73.9 | 74.6 |
| €200M | 76.3 | 76.3 |

Sözleşmesi biten oyuncuları takip etmek, küçük bütçeli bir kulübün aynı parayla belirgin şekilde daha iyi bir kadro kurmasını sağlar; büyük bütçede fark kapanır. Örneğin fırsat listesindeki Sergio Camello'nun (Rayo Vallecano, €3M) sözleşmesi Haziran 2027'de bitmektedir.

---

## 💎 Fırsat Oyuncular: Piyasa Değeri Modeli

Bir **gradient boosting** modeli (HistGradientBoosting), oyuncunun bu sezonki performansından (OptiScout, alt skorlar, FotMob/Sofascore puanları ve xG, xA, ikili mücadele, dribling, gol, şut gibi metrikler), yaşından, dakikasından, ilk 11 oranından, kulübündeki dakika payından, boyundan, sözleşme süresinden, **geçmiş iki sezonundan** (lig dakikası, gol+asist/90, kariyer dakikası, milli takım turnuvası dakikası), liginden ve rolünden **log(piyasa değeri)** tahmin eder: **performans değeri**. Rolünde üst dilimde oynayan ve fırsat katsayısı (performans değeri / gerçek değer) en az 1,5 olan oyuncular **fırsat** olarak listelenir; geriye dönük test de aynı eşiği kullanır.

**Tasarım kararları:**
* **Out-of-fold tahmin:** Her oyuncunun tahmini, o oyuncuyu eğitimde görmemiş bir modelden gelir (5 katlı çapraz doğrulama). Katmanlar oyuncuya göre gruplanır (`GroupKFold`, `Player_ID`): sezon içinde kulüp değiştiren oyuncunun iki kaydı aynı katmandadır, model bir kaydı görüp diğerini "hiç görmeden" tahmin etmiş sayılmaz. Kulüp gücü de her katmanda yalnızca eğitim verisinden hesaplanır. Tüm veriyle eğitilen bir model ezberlediği değeri geri verir ve fırsat sinyali kaybolur. R² log(değer) üzerindendir; "medyan hata" bir güven aralığı değildir.
* **Kulüp gücü performans değerine bilerek konmadı:** Takım arkadaşlarının ortalama değeri (oyuncunun kendisi hariç) eklenince hata düşer; ama model "küçük kulüpteki iyi oyuncu ucuzdur" diye öğrenir ve tam da aranan gizli cevherleri ıskalar. Kulüp gücüyle ayrı bir **kulüp dahil tahmin** de üretilir ve profilde gösterilir; ikisi arasındaki fark kulübün ve itibarın fiyata etkisidir.
* **Model seçimi:** Gradient boosting yaş x performans, lig x performans gibi etkileşimleri yakalar ve eksik metrikleri (FotMob/Sofascore'da olmayan oyuncu) kendisi işler. Yorumlanabilir etkiler ("+10 skor puanı değeri yüzde kaç artırır?") için doğrusal Ridge modeli ayrıca eğitilir.

**Sonuçlar (5 katlı gruplu çapraz doğrulama, 6.857 oyuncu, Aralık 2026):**

| Model | R² (log değer) | Ortanca hata |
| :--- | :---: | :---: |
| Yalnızca yaş + lig + rol | 0.55 | – |
| Doğrusal model (Ridge, eski fırsat modeli) | 0.71 | %52 |
| + sözleşme süresi, FotMob/Sofascore ve ek metrikler, gradient boosting | 0.76 | %47 |
| + geçmiş iki sezon ve milli takım (**fırsat modeli**) | 0.80 | **%42** |
| + kulüp gücü ve Avrupa kupası dakikası (**kulüp dahil tahmin**) | 0.85 | %35 |

€500K altındaki değerler Transfermarkt'ta kaba yuvarlandığından (bu dilimde hata ~%100) fırsat modelinin hatası onlarsız %40'tır. Takımın gücüne bağlı metrikler (ham +/-, takıma etki, Avrupa kupası dakikası) hatayı biraz daha düşürür ama kulüp gücüyle aynı sorunu taşır (küçük kulüpteki iyi oyuncuyu ucuz sayar); bu yüzden fırsat modelinde yoktur.

**Geçmiş sezonlar** (`scripts/build_prev_seasons.py`, `data/prev_seasons.csv`): [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) (CC0) maç kayıtlarından son iki tamamlanan sezonun lig dakikası ve gol+asist üretimi, toplam lig dakikası ve son ~2,5 yıldaki milli takım turnuvası dakikası (Dünya Kupası, EURO, Copa América...). Veri seti ~14 Avrupa ligini kapsar (Premier League, LaLiga, Serie A, Bundesliga, Ligue 1, Eredivisie, Primeira Liga, Süper Lig, Belçika, İskoçya, Yunanistan, Danimarka, Rusya, Ukrayna); Championship, MLS, Güney Amerika ve Orta/Doğu Avrupa liglerinden gelen oyuncularda boş kalır ve model onlar için bu bilgi olmadan tahmin eder (eğitim oyuncularının ~%49'unda geçmiş sezon verisi var). Veri güncellemesinde yeniden üretilir.

Hata ligden lige değişir: Premier League'de en düşük, büyük kulüp primlerinin yüksek olduğu Portekiz, Yunanistan, İskoçya ve Süper Lig'de en yüksektir. **Bulgu:** Bu sezonun performansı piyasa değerinin ancak bir kısmını açıklar; değeri asıl belirleyen kulüp, lig, itibar ve geçmiş sezonlardır. Piyasanın güncel performansı yeterince fiyatlamaması, fırsat tespitinin dayandığı boşluktur (*Moneyball* yaklaşımı). Geçmiş sezonlar hatayı %47'den %43'e indirdi; kalan hatanın büyük kısmı kulüp itibarı (bilerek modelde değil) ve geçmiş sezon verisi olmayan liglerdir.

### 🧪 Geriye dönük test: model gerçekten işe yarıyor mu?

`scripts/backtest.py` modeli iki ayrı sınava sokar; tablolar `data/backtest_report.md` dosyasında ve uygulamanın Metodoloji sayfasındadır.

* **Bir sonraki güncelleme (Temmuz → Aralık 2026, 3.974 oyuncu, 19 lig):** model yalnızca yaz değerlerini ve ilk değer çekiminin yapıldığı günün performans verisini (git geçmişinden) gördü. Fırsat listesine giren 145 oyuncunun %71'inin değeri Transfermarkt'ın kış güncellemesinde en az %25 arttı; aynı derecede iyi oynayıp ucuz görünmeyenlerde bu oran %43, listede olmayan herkeste %34.
* **Bir yıl sonrası (2022-23, 2023-24, 2024-25 bitimi, 6.590 oyuncu-sezon, 12 lig):** yalnızca yaş, dakika ve gol+asist kullanan basit modelin "ucuz" dediği oyuncularda sonraki değer artışına dair **hiçbir sinyal yok** (t ≈ 0). FotMob metrikleri eklenince etki her üç sezonda da anlamlı ama **küçük** (t = 3,2-5,9).
* **Sonuç:** modelin asıl becerisi, piyasa güncellenmeden önce doğru yönü görmektir; uzun vadeli değer artışı için genç yaş ve reyting, fırsat katsayısından daha güçlü göstergelerdir. Ölçülen şey Transfermarkt değeridir, gerçek bonservis ya da sahadaki başarı değildir.

Bu nedenle liste bir **karar değil, ön elemedir**: sakatlık geçmişi, potansiyel ve sezonun ilk haftalarındaki şans faktörü modelde yoktur.

---

## 📈 Değeri Artacaklar

Fırsat modeli "bugün performansına göre ucuz mu?" diye sorar. Geriye dönük testte ucuzluk, **bir yıl sonraki** artışı zayıf öngördü. Bu yüzden artışı doğrudan öğrenen ayrı bir model kuruldu (`value_growth.py`).

* **Eğitim:** 2014'ten bu yana her 5 Ocak'ta bilinenler (yaş, piyasa değeri, mevki, oynama payı, gol+asist, takımın averajı, kadronun değeri) ve bir yıl sonraki Transfermarkt değeri; 14 Avrupa ligi, 32 bin kayıt (transfermarkt-datasets, CC0). Tabloda oyuncu adı yoktur. Hedef: değerin en az %25 artması; ayrı bir model en az %25 düşmesini tahmin eder.
* **Sınav:** 2019-2025 arasında her yıl yalnızca önceki yıllarla eğitildi (salgın indirimi nedeniyle Ocak 2020 hariç). En umutlu %10'un **%65'i** en az %25 değerlendi; genel oran %27, yalnızca en gençler seçilseydi %55. Olasılıklar gerçeğe yakındır: ortalama %65 dediklerinin %62'si arttı.
* **Son sınav (Ocak → Aralık 2026):** en umutlu %10'un %80'i arttı, genel oran %34 (güncel değeri bulunan 2.256 oyuncu; ligden ayrılanlar sayılmadığı için biraz iyimser).
* **Başka ligler:** Model lig adını bilerek kullanmaz. Bir lig eğitimden tamamen çıkarılıp yalnızca o ligde sınandığında sıralama başarısı en fazla 0,01 değişti (13 lig). Geçmiş sezonlar ve değer geçmişi de denendi, görülmemiş liglerde katkı vermediği için çıkarıldı.
* **Sınırlar:** €30 milyonun üstünde iyimserdir (ortalama %30 dedi, %17 oldu). Yetenek raporu, sakatlık ve sözleşme görmez; OptiScout skorunun geçmiş yılları olmadığı için skor girdi değildir. Güncel piyasa değeri bulunamayan oyuncular listelenmez (22 ligin hepsinin değeri Aralık 2026 tarihlidir).
* **Yenileme:** `python scripts/build_growth_data.py` (yılda bir; sonuçlar `data/growth_report.json`).

## 🎯 Rol Bazlı Skorlama

FBref yalnızca dört geniş mevki verir (`GK`, `DF`, `MF`, `FW`). Bu kaba ayrımda bir bek stoperlerle, bir kanat oyuncusu merkez orta sahalarla kıyaslanır. Veride FBref'in `MF` dediği 125'ten fazla kanat ve 60'tan fazla bek vardır. OptiScout, Transfermarkt alt mevkisini kullanarak her oyuncuyu bir **rol grubu** içinde puanlar ve her role ayrı ağırlıklar uygular:

| Rol | Savunma | Takıma Etki | Yaratıcılık | Hücum | Disiplin |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Kaleci (GK) | — (kalecilik 0.85) | 0.10 | — | — | 0.05 |
| Stoper (CB) | 0.40 | 0.30 | 0.05 | 0.10 | 0.15 |
| Bek (FB) | 0.30 | 0.20 | 0.30 | 0.05 | 0.15 |
| Ön Libero (DM) | 0.35 | 0.25 | 0.20 | 0.05 | 0.15 |
| Merkez Orta Saha (CM) | 0.25 | 0.20 | 0.30 | 0.20 | 0.05 |
| 10 Numara (AM) | — | 0.20 | 0.35 | 0.40 | 0.05 |
| Kanat (W) | — | 0.20 | 0.30 | 0.45 | 0.05 |
| Santrfor (ST) | — | 0.20 | 0.10 | 0.65 | 0.05 |

**Alt skorlar:** Hücum = penaltısız gol+asist (%30), penaltısız xG (%25), penaltısız gol (%15), ceza sahasında topla buluşma (%15), isabetli şut (%10), şut başına gol (%5). Yaratıcılık = asist (%30), xA (%20), yaratılan şans (%15), çizgi kıran pas (%15), faul yaptırma (%12,5), son bölgeye pas (%10), top kaybı (%10, az olan iyi), orta (%7,5); toplam %120 olduğu için 1,2'ye bölünür. Eksik metriğin ağırlığı oyuncunun diğer metriklerine dağılır. Penaltısız xG = xG − 0,79 × kullanılan penaltı (Süper Lig'de gerçek değerle korelasyonu 0,999). Bekler için ortaların ağırlığı %30'dur, çünkü orta yalnızca bekler için anlamlı bir yaratıcılık göstergesidir; aksi halde çok orta yapan bir kanat oyuncusu, içe kat eden bir dribling oyuncusunu geride bırakır. Savunma = savunma aksiyonu toplamı (%30), top kapma (%15), araya girme (%15), top kazanma (%20), önde top kazanma (%20), kazanılan ikili mücadele (%15), hava topu (%10); toplam %125 olduğu için 1,25'e bölünür.

**Takıma Etki:** Oyuncu sahadayken takımın sonuçlarından hesaplanır: 90 dakikada gol farkı (%53) ve sahadayken yenen gol (%47, az olan iyi). Top kapma ve araya girme sayısı bir stoperin değerini tek başına yakalayamaz; takımın o oyuncu sahadayken gol yememesi çok daha güçlü bir sinyaldir. **On-Off** (sahadayken / kenardayken farkı) Aralık 2026'da çıkarıldı: bir dönemdeki değeri sonraki maçlardakini hiç öngörmüyordu (1.194 oyuncu, korelasyon 0,01) ve çıkarılınca geriye dönük test iyileşti. Takıma etki takımın gücüyle yüksek ilişkilidir (kalecilerde 0,76): güçlü takımın oyuncusu olduğundan iyi görünebilir.

**Topa sahip olma düzeltmesi (PAdj):** Topu çok elinde tutan takımların (Arsenal, PSG, Manchester City) oyuncuları daha az savunma yapmak zorunda kalır ve ham top kapma/araya girme sayıları onları haksız yere düşük gösterir. Veride topa sahip olma oranı olmadığından, takımın 90 dakikada yaptığı toplam savunma aksiyonu vekil olarak kullanılır: her oyuncunun savunma aksiyonları `lig ortalaması / takım değeri` katsayısıyla (0.7–1.4 arası) ölçeklenir. Örneğin Arsenal ~1.27, Crystal Palace ~0.75 katsayı alır.

**Yüzdelik dilim + z-skor:** Her metrik puanı, yüzdelik dilim ile ölçeklenmiş z-skorun yarı yarıya karışımıdır. Yalnızca yüzdelik dilim kullanılsaydı 15 gol ile 4 gol aynı "%99'luk dilim" sayılır ve fark kaybolurdu. z-skor ise oyuncunun ortalamadan ne kadar uzak olduğunu korur (aşırı uç değerlerin etkisini sınırlamak için ±3 standart sapmada kesilir). Bu yüzden skorlar 0–100 aralığının tamamını kullanmaz; rol içindeki en iyi oyuncular genellikle 75–85 aralığındadır.

Kaleciler ağırlıkla önlenen gol (%45) ve kurtarış yüzdesiyle (%35), daha az da gol yemeden biten maç oranı ve 90 dakikada yenen golle (%10'ar) puanlanır. Ağırlıklar 22 ligin 2021-2026 sezonlarındaki kalecilerle seçildi (2.311 kaleci sezonu): 90 dakikada kurtarış, takım değiştiren kalecide hiç tekrarlanmadığı (korelasyon −0,04) için skordan çıktı; yenen gol ve gol yemeden bitirme büyük ölçüde savunmayı anlatır. Kurtarış yüzdesi ve önlenen gol kalecinin kendi liginin ortalamasına göre ölçülür. Lig gücü kurtarışa saha oyuncularındaki kadar değil, 0,25 üssüyle uygulanır (lig değiştiren 112 kalecide ölçülen 0,16; %95 aralık −0,02 ile 0,34). Tek sezonluk kalecilik verisi yine de çok gürültülüdür: bir sonraki sezonla ilişkisi 0,1-0,2 düzeyindedir. Alt mevkisi bilinmeyen oyuncular ile 20'den az oyuncu içeren rol grupları (ör. dakika filtresi çok yüksek seçildiğinde) FBref'in geniş mevki grubu içinde puanlanır; `Score_Group` sütunu her oyuncunun hangi grupta puanlandığını gösterir. Benzerlik motoru da aynı rol gruplarını kullanır, böylece bir kanat oyuncusunun alternatifleri FBref etiketinden bağımsız olarak diğer kanatlar arasından aranır. Arama sayfasında **kanat yönü** ve **baskın ayak** için "aynısı öne çıksın" (varsayılan; ters olan aday sıralamada %15 geriler), "yalnızca aynısı" ve "fark etmez" seçilebilir (ayak kaleci, orta saha ve santrforda varsayılan olarak hesaba katılmaz); benzerlik puanının kendisi değişmez. Oyuncunun ayrıldığı kulüpteki satırı önerilmez.

---

## 🎭 Oyun Tarzı (Taktik Rol)

OptiScout skoru oyuncunun **ne kadar iyi**, oyun tarzı **nasıl bir oyuncu** olduğunu anlatır. Skora, benzerlik puanına ve değer modeline girmez (`tactical_role.py`).

| Rol | Tarzlar |
| :--- | :--- |
| Stoper | Oyun kuran stoper, Ceza sahası stoperi, Öne çıkan stoper |
| Bek | Hücumcu bek, Oyun kuran bek, Savunmacı bek |
| Ön Libero | Oyun kuran ön libero, Top kazanan ön libero, Savunma önü çapa, Hücuma çıkan ön libero |
| Merkez Orta Saha | Oyun kurucu, Top kazanan, Ceza sahasına koşan, Yaratıcı orta saha |
| 10 Numara | Oyun kurucu 10 numara, Gölge forvet, Dripling yapan 10 numara, Presçi 10 numara |
| Kanat | Çizgi kanadı, Golcü kanat, Oyun kurucu kanat, Bire bir kanat, Çalışkan kanat |
| Santrfor | Pivot, Bitirici, Geriye gelen forvet, Hareketli forvet, Presçi forvet |

* **Hesap:** Her tarz, onu anlatan metriklerin (aynı ligde aynı roldeki oyunculara göre z-skoru) ağırlıklı ortalamasıdır. Oyuncunun kendi ortalaması çıkarılır; böylece her şeyi çok yapan iyi oyuncu değil, neyi ötekilerden çok yaptığı görünür. Pas metriklerinde takım ortalamasının yarısı düşülür.
* **Etiket:** Puanları birbirine yakın iki tarz birlikte yazılır ("Bitirici / Geriye gelen forvet"). Hiçbiri öne çıkmıyorsa "Çok yönlü" denir. En az 600 dakika ve FotMob/Sofascore verisi gerekir; kalecilerde yoktur.
* **Kalıcı mı?** 2025-26 ile 2026-27 karşılaştırıldı (2.623 oyuncu, 22 lig): aynı oyuncu ertesi sezon role göre %48-64 oranında aynı etiketi alıyor; rastgele olsa %20-33 olurdu. Belirgin etiketlerde oran %54-72, kulüp değiştirenlerde %44-58. Bu sınavda geçmişi bulunmayan hava topu, orta ve ikili mücadele metrikleri kullanılamadı.
* **Nerede?** Profilde grafik olarak, Oyuncu Keşfi'nde filtre olarak, Benzer Oyuncular'da sütun ve "yalnızca aynı oyun tarzı" seçeneği olarak.

## ⚖️ Güncel Form mu, Kalıcı Kalite mi? (Karar Skoru)

Bu sezonun ilk 10 maçı gürültülüdür: elit bir stoper birkaç kötü maçla sıralamada geride görünebilir. Her şey yalnızca veri değildir; piyasa değeri ise oyuncunun yıllara yayılan performansını ve itibarını yansıtır. Kadro ve transfer kararlarında kullanılan **karar skoru** iki kaynağı karıştırır:

$$\text{Karar Skoru} = w \cdot \text{OptiScout (form)} + (1 - w) \cdot \text{Kalıcı Kalite}$$

Kalıcı kalite, oyuncunun piyasa değerinin kendi rolü içindeki yüzdelik sırasıdır. Ağırlık $w$ kenar çubuğundan seçilir (varsayılan %70): %100 yalnızca bu sezonun verisine güvenir, daha düşük değerler sezon başı gürültüsüne karşı oyuncunun itibarını da hesaba katar. Oyuncu sıralaması ve fırsat modeli yalnızca formu kullanır; karar skoru kadro ve transfer kararlarında devreye girer.

**Hoca tercihi.** İstatistikler antrenmanı, taktik uyumu ya da sakatlık sonrası formu göremez; teknik direktör görür ve bunu kime süre verdiğiyle gösterir. Bu yüzden karar skoruna oyuncunun kulübünde oynanabilecek dakikalardan aldığı pay (FBref Min%) de eklenir:

$$\text{Karar Skoru} = (1 - h) \cdot \big[w \cdot \text{Form} + (1 - w) \cdot \text{Kalıcı Kalite}\big] + h \cdot \text{Dakika Payı}$$

$h$ kenar çubuğundan seçilir (varsayılan %20, en fazla %50). Örneğin Galatasaray'da dakikaların %83'ünü alan Yunus Akgün ile %46'sını alan Leroy Sané arasındaki fark büyür; ilk 11 ve transfer planı teknik direktörün gerçek tercihlerine yaklaşır.

---

## 📉 Küçük Örneklem Düzeltmesi (Bayesian Shrinkage)

Sezonun başında 300 dakika oynamış bir oyuncunun 3 golü, 90 dakika başına çok yüksek bir orana dönüşür. Bu gürültüyü azaltmak için skorlama ve benzerlik hesaplarında her oran, oyuncunun rol grubunun ortalamasına doğru çekilir (ör. bir kanat oyuncusu, FBref onu `MF` ya da `FW` olarak etiketlemiş olsun, kanat ortalamasına çekilir):

$$\text{oran}_{adj} = \frac{\text{sayı} + \mu_{\text{rol}} \cdot k}{\text{payda} + k}$$

Per-90 metriklerde $k = 450$ dakikadır (5 maçlık sanal veri). Çok oynayan oyuncular neredeyse hiç etkilenmez. Tablolarda gösterilen `*_p90` değerleri ham değerlerdir.

**Güven düzeltmesi.** Shrinkage tek tek oranları düzeltir, ama birkaç maçta her metrikte parlayan bir oyuncu yüzdelik sıralamada yine en üste çıkabilir. Bu yüzden son skor da dakikaya göre oyuncunun **kendi liginin ortalamasına** ($T$; Big-5'te yaklaşık 50, Süper Lig'de 39) çekilir:

$$\text{OptiScout} = T + (\text{ham skor} - T) \cdot \sqrt{\min(1,\ \text{dakika} / 900)}$$

900 dakikadan (~10 tam maç) sonra skor değişmez. Sezon başında kimse 900 dakikaya ulaşmamışsa eşik, en çok oynayan oyuncunun dakikasının %60'ıdır. Örnek: Big-5'te 336 dakikada 4 gol 3 asist yapan bir forvetin ham skoru 79 iken OptiScout'u 68 olur. Ham skor `OptiScout_Raw`, güven yüzdesi `Score_Confidence` sütunundadır.

Ocak 2027'ye kadar herkes 50'ye çekiliyordu; bu, zayıf liglerde az oynayanı düzenli oynayan takım arkadaşının üstüne çıkarıyordu. Kasım 2026'ya kadarki skorla sonraki maçların performansı öngörüldüğünde (900 dakikanın altında 1.146 gözlem, 8 lig) korelasyon 50 ile 0,407, lig ortalamasıyla 0,440'tır (farkın %90 aralığı +0,026 ile +0,040). Oyuncunun geçen sezonki seviyesine çekmek de denendi; lig ortalamasının üstüne yalnızca 0,001 eklediği için kullanılmadı.

---

## 🌍 Ek Ligler ve Lig Gücü Katsayısı

Big-5'e ek olarak 17 lig vardır. Her biri FBref'in oyuncu tablolarından gelir ve `scripts/add_league.py` ile ana veri biçimine çevrilir. İlk dördü yerleşiktir; diğerleri `update_leagues.py --html-dir` ile kaydedilmiş sayfalardan **otomatik tanınır** (lig numarası ve adı sayfa adresinden, ülke "Governing Country" satırından okunur) ve `data/extra_leagues.json`'a kaydedilir.

**Katsayılar ölçülür, varsayılmaz** (`scripts/calibrate_leagues.py` → `data/league_strength.json`; tablo `data/league_strength.md` dosyasında ve Metodoloji sayfasında). Üç kaynak, belirsizliklerine göre ağırlıklandırılıp birleştirilir:

1. **Oyuncu ölçümü:** 2020-21'den beri 22 lig arasındaki 3.068 lig değişikliğinde oyuncunun gol+asist ve şut üretiminin ne kadar değiştiği. Ortalamaya dönüş, yaş, mevki ve takım değiştirmenin etkisi yerinde kalan oyunculardan öğrenilip ayrılır; ligin gol ortamı da (Bundesliga'da çok, Arjantin'de az gol) güç farkı sayılmaz.
2. **Kulüp ölçümü:** maç sonuçlarından (transfermarkt-datasets, CC0) kulüplerin hücum ve savunma gücü; ligleri Avrupa kupası maçları birbirine bağlar. UEFA dışı ligler ve Championship için yoktur.
3. **Eski varsayım** (`ASSUMED_LEAGUE_STRENGTH`): zayıf ağırlıkla; verisi az olan ligi uçlardan korur.

| Lig | Katsayı ($f$) | Lig | Katsayı ($f$) |
| :--- | :---: | :--- | :---: |
| Brasileirão | 0.84 | MLS | 0.75 |
| Primeira Liga | 0.83 | Polonya | 0.74 |
| Arjantin | 0.82 | Avusturya, İsviçre | 0.73 |
| Belçika, Danimarka | 0.81 | İskoçya | 0.68 |
| Süper Lig, Eredivisie | 0.80 | Hırvatistan | 0.67 |
| Championship | 0.79 | Çekya | 0.65 |
| Yunanistan | 0.77 | Sırbistan | 0.56 |

**Doğrulama:** katsayılar yalnızca 2025 öncesi transferlerle hesaplanıp sonrasında lig değiştirenlerde sınandı. Katsayı hiç kullanılmazsa Big-5'e gelenler beklenenin %22 altında üretiyor; ölçülen katsayılarla gol+asistte gerçek / beklenen oranı 1,01 (eski varsayımla 1,04), şutta 1,07 (1,11). Eski varsayımlara göre iyileşme her iki ölçüde de var ama küçük ve istatistiksel olarak sınırda (t = 2,1 ve 1,6).

Katsayılar kenar çubuğundan değiştirilebilir.

```bash
# her lig klasöründe: stats.csv keepers.csv shooting.csv playingtime.csv misc.csv
python scripts/add_league.py --src data/eredivisie --comp "nl Eredivisie" --out data/leagues/eredivisie-2026_2027.csv
python scripts/build_market_values.py   # Transfermarkt eşleştirmesini tüm liglerle yeniler
```

`data/leagues/` klasöründeki her dosya uygulamaya otomatik yüklenir ve kenar çubuğunda kendi katsayı ayarıyla görünür. Katsayısı tanımlanmamış yeni bir lig, temkinli olarak 0.75 alır.

**Sorun:** Skorlar bütün liglerin oyuncuları birlikte sıralanarak hesaplanır. Düzeltme yapılmazsa Süper Lig'de 90 dakikada 1 gol atan bir santrfor, Premier League'de aynı oranı tutturanla aynı puanı alır. Düzeltmesiz denemede Süper Lig, en iyi 100 oyuncu içinde 23 oyuncuyla en kalabalık lig çıkıyordu (Premier League: 10).

**Çözüm, iki adım:**

1. **Lig katsayısı ($f$):** Ek ligin üretim metrikleri sıralamadan önce katsayıyla ölçeklenir. Gol, asist, şut, top kapma ve artı/eksi gibi yüksek olması iyi metrikler $f$ ile çarpılır; yenilen gol $f$'ye bölünür. Kalecinin gol yeme oranı daha yumuşak düzeltilir: $(100 - \text{kurtarış}\%) / f^{0,25}$. Süper Lig için ölçülen değer $f = 0.80$'dir ve kenar çubuğundan değiştirilebilir.
2. **Referans havuzu:** Yüzdelik dilimler, z-skorlar, küçük örneklem ön bilgisi ve itibar skoru yalnızca Big-5 oyuncularının dağılımından hesaplanır. Ek ligin oyuncuları bu dağılıma yerleştirilir. Sonuç olarak yeni bir lig eklemek ya da katsayıyı değiştirmek **Big-5 oyuncularının skorlarını hiç değiştirmez**; bu durum testlerle güvenceye alınmıştır.

Ölçülen katsayılarla en iyi 100 oyuncunun 86'sı Big-5'ten, 5'i Süper Lig'den, 5'i Brezilya'dan gelir (Aralık 2026); Big-5 skorları ek lig katsayılarından etkilenmez.


**Big-5 içi farklar (yumuşak katsayı).** Big-5 ligleri de kendi aralarında küçük bir katsayı alır: Premier League 1.00, La Liga ve Bundesliga 0.98, Serie A ve Ligue 1 0.97. Farklar bilinçli olarak %2-3 ile sınırlıdır, çünkü lig katsayısı ligin *ortalama* rakip gücünü ölçer, takımın kendi gücünü değil: PSG ile Ligue 1'in son sırasındaki takım aynı indirimi alır ve kulüplerin Şampiyonlar Ligi performansı FBref verisinde yoktur. Daha sert bir katsayı (ör. Ligue 1 0.92) PSG'nin elit oyuncularını haksız biçimde aşağı çekerdi. Ek liglerin katsayıları Big-5 *ortalamasına* göre tanımlıdır ve uygulanırken Big-5 katsayılarının ortalamasıyla çarpılır; böylece anlamları değişmez.

Varsayılan değerlerle Premier League oyuncularının skoru ortalama +1,2 artar (Haaland 73,4 → 74,4), Serie A ve Ligue 1 oyuncularınınki ortalama 0,6 düşer (Dembélé 61,7 → 61,0); La Liga, Bundesliga ve ek ligler ortalamada değişmez. Kenar çubuğundaki "Big-5 lig katsayıları" bölümünden ayarlanabilir; hepsi 1.00 yapılırsa Big-5 eşit sayılır.
---

## 🔄 Veri Güncelleme

Sezon ilerledikçe veriler iki yoldan güncellenir. Son güncelleme tarihleri (her ek lig için ayrı) `data/data_versions.json` dosyasında tutulur ve uygulamanın kenar çubuğunda gösterilir.

| Veri | Kaynak | Nasıl | Sıklık |
|---|---|---|---|
| Big-5 istatistikleri | Kaggle `hubertsidorowicz/football-players-stats-2026-2027` | GitHub Actions (`update-data.yml`) | Her pazartesi, otomatik |
| Piyasa değeri, sözleşme, mevki | Kaggle `davidcariboo/player-scores` (Transfermarkt) | GitHub Actions (`update-data.yml`) | Her pazartesi denenir; kaynak 6 Temmuz 2026'dan beri donuk (yukarıdaki not) |
| Süper Lig, Portekiz, Hollanda, Belçika | FBref | Yerelde `python scripts/update_leagues.py` | İstendiğinde |

**Otomatik iş (Big-5 + Transfermarkt + FotMob):** `scripts/update_data.py` iki veri setini indirir, repodaki dosyayla aynı sütunları seçerek `players_data_light` dosyasını yeniden üretir, piyasa değerlerini yeniden eşleştirir ve testleri çalıştırır. Veri değiştiyse ve testler geçtiyse sonuç repoya commit'lenir. Yeni dosya bozuk görünürse (sütun eksik, oyuncu sayısı %20'den fazla düşmüş) hiçbir şey yazılmaz. Verinin tarihi indirme günü değil, kaynağın dosyayı Kaggle'da yayınladığı gündür; Transfermarkt dosyası bir önceki çalıştırmayla aynıysa tarih hiç ilerletilmez. Kaynak 45 günden uzun süredir yenilenmediyse iş sarı bir uyarı verir, uygulama da 60 günden eski Transfermarkt verisinde kenar çubuğunda uyarı gösterir. Kurulum için repo ayarlarında (*Settings → Secrets and variables → Actions*) Kaggle API anahtarından iki sır tanımlanır: `KAGGLE_USERNAME` ve `KAGGLE_KEY`. İş, *Actions → update-data → Run workflow* ile elle de başlatılabilir.

**Ek ligler (yerel):** FBref otomatik istekleri Cloudflare ile engellediği için ek ligler bulut yerine kendi bilgisayarında, gerçek bir tarayıcı penceresiyle çekilir. Doğrulama çıkarsa pencerede kullanıcı tamamlar; betik sayfalar arasında birkaç saniye bekleyerek her lig için 5 tabloyu indirir, `add_league.py` ile birleştirir. Bir ligin tablolarından biri eksik gelirse o lig hiç değiştirilmez.

```bash
pip install -r requirements-update.txt
python -m playwright install chromium   # bir kez
python scripts/update_leagues.py        # ya da --league super_lig
python -m pytest -q
```

Cloudflare otomatik açılan pencereyi doğrulamada takarsa yedek yol: sayfaları kendi tarayıcında açıp tek bir klasöre kaydet, sonra `python scripts/update_leagues.py --html-dir <klasör>` çalıştır. Kaydetmenin iki yolu da çalışır: **Ctrl+U** ile kaynak kodunu açıp **Ctrl+S** (`.html`), ya da doğrudan **Ctrl+S → "Web sayfası, tek dosya"** (`.mhtml`). Betik hangi sayfanın hangi lig ve tabloya ait olduğunu kendisi tanır; dosya adları önemli değildir ve aynı sayfanın birden fazla kaydı varsa en yenisini kullanır. Yalnızca bir ligi güncellemek için `--league super_lig` eklenir; tarih yalnızca güncellenen lig için yazılır.


**Form geçmişi (`data/history/`).** Veri dosyaları her güncellemede üzerine yazıldığı için, her güncellemeden sonra oyuncu skorlarının küçük bir anlık görüntüsü (`<veri tarihi>.csv.gz`, ~110 KB) saklanır: oyuncu, kulüp, lig, rol, dakika, gol/asist, OptiScout skoru ve alt skorlar. Görüntüler sabit ayarlarla (en az 90 dakika, varsayılan lig katsayıları) alınır ki farklı tarihlerdeki skorlar kıyaslanabilsin; veri değişmediyse yeni dosya yazılmaz. Haftalık iş ve `update_leagues.py` bunu kendiliğinden yapar (elle: `python scripts/snapshot.py`). İlk üç nokta (11 Kasım, 17 Kasım, 1 Aralık) repo geçmişindeki veri dosyalarından bugünkü kodla yeniden hesaplanmıştır. Bu geçmiş, Oyuncu Keşfi sayfasındaki "formu yükselenler ve düşenler" listesini ve Karşılaştır sayfasındaki oyuncu form grafiklerini besler. Skorlar tarihler arasında kıyaslanabilsin diye yalnızca FBref metrikleriyle hesaplanır (FotMob/Sofascore eski tarihlerde yoktur). **Skor yöntemi değişince** (ağırlık, lig katsayısı, güven düzeltmesi) geçmiş `python scripts/snapshot.py --rebuild` ile bugünkü kodla yeniden üretilir; yoksa yöntem farkı form değişimi gibi görünür. `tests/test_history.py` bunu denetler.

---

## ⚔️ Kafa Kafaya (Karşılaştır sayfası)

İki takımı ya da iki oyuncuyu karşılaştırır ve sonucu sosyal medyada paylaşılabilir bir PNG kartı (1080×1350) olarak indirir.

- **Takım vs takım:** Her takımın yalnızca kendi kadrosuyla kurabileceği en iyi 11 MILP ile bulunur (`SquadOptimizer.club_xi`, transfer planının başlangıç 11'iyle aynı model). Aynı mevkideki oyuncular eşlenir (iki stoper varsa iyisi iyisiyle); her eşleşmede rol uyumlu karar skoru büyük olan "üstün" sayılır. Özet: kazanılan eşleşme sayısı, ortalama skor farkı ve en büyük farkın olduğu mevki.
- **Oyuncu vs oyuncu:** OptiScout ve karar skoru, rolüne uygun alt skorlar ve rolün temel istatistikleri (ör. kaleci için kurtarış yüzdesi ve maç başı yenilen gol; "az olan iyi" ölçütlerde düşük değer kazanır). Form geçmişinde iki ya da daha fazla nokta varsa skorların zaman içindeki seyri de çizilir. Farklı rollerdeki oyuncularda skorlar her oyuncunun kendi rolündeki sırasıdır.

Kartlardaki yazı tipi [Inter](https://rsms.me/inter/)'dir (`assets/fonts/`, SIL Open Font License 1.1, lisans metni `assets/fonts/LICENSE-Inter.txt`). Kart mantığı ve çizimi `headtohead.py` içindedir.

---

## 🩺 Veri Kalite Raporu

Her veri güncellemesinden sonra `scripts/data_quality.py` çalışır (elle de çalıştırılabilir) ve `data/quality_report.md` yazar:

* Lig başına oyuncu kaydı, kulüp sayısı ve piyasa değeri / alt mevki / FotMob / Sofascore eşleşme oranı
* Sezon içinde kulüp değiştiren oyuncular ve güncel Transfermarkt kadrosuna göre kulübünden ayrılanlar
* Bir önceki güncellemeye göre yeni / kaybolan eşleşmeler ve olağan dışı değer değişimleri (>%60 ve ≥ €10M)
* Kaynak yaşları (hangi veri kaç gündür güncellenmedi)

Bir ligin eşleşme oranı 10 puandan fazla düşerse, oyuncu kaydı %20'den fazla azalırsa, bir lig kaybolursa ya da bir kaynak 45 günden eskiyse uyarı verilir (GitHub Actions'ta sarı uyarı, uygulamada kenar çubuğundaki "🩺 Veri kalitesi" kutusu). Rapor güncellemeyi durdurmaz.

---

## ⚠️ Bilinen Sınırlamalar

* **xG/xA kapsamı:** FBref artık gelişmiş Opta metriklerini yayınlamıyor; xG ve xA FotMob'dan gelir. Hırvatistan, Çekya ve Sırbistan'da verilmediği için oradaki skorlar gol, asist ve şut gibi temel istatistiklere dayanır.
* **Bedel ve etki varsayımları:** Takıma etki metrikleri takımın genel gücünden de etkilenir (iyi takımda oynayan oyuncunun gol farkı yüksektir). Topa sahip olma düzeltmesi gerçek topa sahip olma oranı yerine bir vekil kullanır. Kilit oyuncu eşiği (%65) ve rol çarpanları (×1.4 / ×0.75) varsayımdır. %15 ve %60 oranları sektör pratiğine dayalı varsayımlardır; sözleşme tarihleri Transfermarkt verisinin tarihine aittir ve sonrasında yapılan uzatmaları içermez. Veriden önce bitmiş görünen sözleşmeler eskimiş kayıt sayılır ve tam bedel uygulanır.
* **Değer modeli:** Geçmiş sezon verisi yalnızca ~14 Avrupa ligi için var; sakatlık geçmişi ve milli takım maçlarının turnuva dışı olanları (eleme, hazırlık) yok. Ortanca hata %43'tür. Fırsat listesi bir ön eleme aracıdır.
* **Transfer planı varsayımları:** Maaşlar modele dahil değildir. Satış kararlarında model yalnızca ilk 11'in gücüne bakar; kadro derinliğini ve oyuncunun varlık değerini hesaba katmaz (ör. ilk 11'i çok az iyileştirmek için değerli bir oyuncuyu satabilir), bu yüzden satış sayısı sınırlı tutulmalıdır. Maliyet olarak piyasa değeri ya da sözleşme durumuna göre tahmini bedel kullanılır. Kulüp kadrosu süre filtresinden muaftır: en az 90 dakika oynamış bütün güncel oyuncular mevcut 11'e aday olur (transfer adayları ise süre filtresini geçmelidir). Hiç oynamamış / sakat oyuncular kadroda görünmez.
* **Penaltısız, dakika başına üretim:** Skorlar toplam gol sayısını değil penaltısız 90 dakika başına üretimi ödüllendirir. Bu yüzden örneğin penaltı golleri olan ve çok oynayan bir yıldız, daha az oynayıp yüksek oranla gol atan bir oyuncunun gerisinde kalabilir.
* **Rol verisi:** Roller Transfermarkt'ın tek bir "ana" alt mevkisine dayanır; birden fazla rolde oynayan oyuncular yalnızca ana rolünde puanlanır (MILP'de diğer rollere uygunluk katsayısıyla yerleştirilebilir). Rol ağırlıkları uzman görüşüne dayalı varsayımlardır.
* **Takım ve lig bağlamı:** Savunma aksiyonları topa sahip olma oranından, kaleci metrikleri takım savunmasından etkilenir. Big-5 ligleri arasındaki farklar yalnızca yumuşak bir katsayıyla (%2-3) yansıtılır; her lig için tek bir lig katsayısı kullanılır ve bu katsayı kaleciler dışında her metrik ve her rol için aynıdır (gerçekte ligler arası fark mevkiye göre değişebilir).
* **Piyasa değeri tarihi:** Transfermarkt verisi 6 Temmuz 2026'da donmuştur (kaynak proje güncellemeleri durdurdu); yaz transferleri ve sözleşme uzatmaları yoktur. Ayrıca Transfermarkt değerleri kendi içinde yılda yalnızca birkaç kez revize edilir. Tarih kenar çubuğunda görünür. Piyasa değeri bir tahmindir, gerçek bonservis bedeli değildir.
* **Oyuncu kimliği:** Veride benzersiz oyuncu ID'si yok; kimlik `isim + doğum yılı` ile kurulur. İkisi de aynı olan farklı oyuncular (ör. iki "Vitinha") Transfermarkt numarasıyla ayrılır; numarası bilinmeyen kayıtlarda bu ayrım yapılamaz. Yaşı ve doğum yılı boş olan oyuncular analizden çıkarılır. Sezon içinde kulüp değiştiren oyuncunun her kulüpteki istatistiği ayrı satırdır; yalnızca güncel kulüp satırı (`Is_Current_Club`: Transfermarkt kulübüyle uyuşan, yoksa en çok oynadığı) kadro değerine, kulübün mevcut 11'ine ve transfer adaylarına girer; benzer oyuncu listesinde kişi bir kez görünür.

---

## 🗂️ Uygulama Yapısı

Uygulama çok sayfalıdır: soldaki menüden sayfa seçilir ve her sayfa yalnızca açıldığında hesaplama yapar.

| Bölüm | Sayfa | Dosya |
| :--- | :--- | :--- |
| Genel | 🏠 Ana Sayfa (özet, hızlı arama, formda oyuncular, fırsatlar, gençler) | `views/home.py` |
| Oyuncu | 🔎 Oyuncu Keşfi (sıralama, dört kadran, form) | `views/discover.py` |
| Oyuncu | 👤 Oyuncu Profili (radar, güçlü/zayıf yönler, benzer oyuncular, PDF/PNG scout raporu) | `views/profile.py` |
| Oyuncu | 🔁 Benzer Oyuncular (ikame, genç yetenek) | `views/similar.py` |
| Oyuncu | 🌱 Genç Yetenekler (yaşıtlarına göre sıralama, form eğilimi, forma payı) | `views/young.py` |
| Oyuncu | ⚔️ Karşılaştır (takım vs takım, oyuncu vs oyuncu, PNG kart) | `views/compare.py` |
| Oyuncu | 💎 Piyasa Fırsatları (değer modeli) | `views/opportunities.py` |
| Kadro | ⭐ En İyi 11 (MILP, bütçe eğrisi) | `views/best_xi.py` |
| Kadro | 📋 Transfer Planlayıcı (boşluk analizi, transfer ve satış planı) | `views/transfers.py` |
| Kişisel | ⭐ İzleme Listem (notlar, etiketler, JSON/CSV dışa-içe aktarma) | `views/watchlist_page.py` |
| Bilgi | ℹ️ Metodoloji (bu README'nin yöntem bölümleri) | `views/methodology.py` |

* `app.py`: sayfa ayarları, kenar çubuğu ve sayfa menüsü. Kenar çubuğunda temel ayarlar (minimum süre, ligler, form ağırlığı, takım stili) her zaman görünür; lig katsayıları, gerçekçi bedel ve hoca tercihi "⚙️ Gelişmiş ayarlar"da, veri tarihleri "📦 Veri kaynakları ve güncellik"te, kalite raporu "🩺 Veri kalitesi"ndedir.
* `ui/common.py`: sayfaların ortak parçaları (önbellekli hesaplamalar, tablo, saha çizimi, grafik yardımcıları).
* Oyuncu Keşfi, Benzer Oyuncular, Piyasa Fırsatları, En İyi 11 ve Transfer Planlayıcı tablolarında bir satıra tıklayınca o oyuncunun profili açılır. Profildeki yüzdelikler oyuncunun rol grubundaki, süre filtresini geçen oyuncularla kıyaslanır (`player_profile.py`); güçlü yön rolünde en az %70'lik, gelişim alanı en fazla %35'lik dilimdeki metriklerdir.
* **Scout raporu** (`scout_report.py`): profil sayfasından tek sayfalık A4 rapor (PDF ve PNG) indirilir: özet kutular, rol içi yüzdelik radarı, güçlü yönler / gelişim alanları ve benzer oyuncular. Pillow ile çizilir, ek bağımlılık gerekmez.
* **Genç Yetenek Göstergesi** (`talent.py`) = 0,6 × yaş grubu yüzdeliği (aynı rol ve yaş sınırındaki oyuncular arasında OptiScout sırası) + 0,2 × form eğilimi (veri geçmişindeki ilk ve son anlık görüntü arasındaki skor değişimi; geçmişi olmayan nötr) + 0,2 × forma payı (kulübündeki dakika payı). Tek sezon verisiyle bir potansiyel tahmini değil, bugünkü durumun özetidir.
* **Alternatif transfer planları** (`SquadOptimizer.alternative_plans`): Plan B, Plan A'nın transferleri aday dışı bırakılarak aynı bütçe ve kısıtlarla yeniden çözülür; Plan C, A ve B'deki isimler olmadan. Planlar birbirinden tamamen farklı isimler kullanır. **"İstemediğim oyuncular"** listesine eklenen bir öneri (`excluded_ids`) aday dışı kalır ve plan kalan adaylarla yeniden hesaplanır.
* **Bütçe–iyileşme eğrisi ve strateji karşılaştırması** (`SquadOptimizer.transfer_frontier`): transfer planı bütçenin 0, ¼, ½, 1, 1½ ve 2 katıyla yeniden çözülür; harcanan para ile transfer sonrası 11'in skoru çizilir. Daha ucuz bir plan en az onun kadar iyiyse nokta verimsizdir (Pareto). Mevcut ayarlar; zorunlu mevkiler olmadan, yalnızca 23 yaş ve altı, satışa izin vererek gibi stratejilerle karşılaştırılabilir.
* **Profilde değer tahmini ve form geçmişi:** değer modelinin oyuncunun kendi değerini görmeden yaptığı performans değeri, piyasa değeri ve fırsat katsayısı (tahmin / değer; 1,5 ve üstü "ucuz", 0,67 ve altı "pahalı"); ayrıca kulüp dahil tahmin ve kulüp etkisi (büyük kulüpte artı, küçük kulüpte eksi). Form geçmişi, her veri güncellemesinde `data/history`'ye yazılan anlık görüntülerden OptiScout skoru ve toplam dakika grafiğidir; dakika eklenmeden değişen skor gürültü olarak belirtilir.
* **İzleme listesi** (`watchlist.py`): profilden ⭐ ile eklenir; not ve etiket tutulur. Streamlit Cloud'da kalıcı kayıt alanı olmadığından liste oturumdadır; JSON olarak indirilip sonra geri yüklenir (veri güncellemesinde oyuncu kimliği değişse bile ad + kulüple yeniden bulunur).
* **Bellek:** Streamlit Community Cloud ~1 GB'ı aşan uygulamayı kapatır. Büyük tablolar önbellekte tek kopya tutulur ve sayfalara `ui.memory.share()` ile verilir; süreç boşalan belleği her çalıştırmanın sonunda sisteme iade eder (`ui/memory.py`).
* **Dil desteği** (`i18n.py`, `locales/en.json`): arayüz, tablolar, grafikler, scout raporu ve kartlar Türkçe ve İngilizcedir. Metinler kodda Türkçe yazılır ve `T(...)` ile gösterilir; `?lang=en` uygulamayı İngilizce açar. Yeni bir metin eklenince İngilizcesi `locales/en.json`'a yazılır, `tests/test_i18n.py` eksikleri yakalar. Metodoloji sayfasının İngilizcesi `README.en.md`'den gelir; README değişince o da güncellenmelidir.
* Sayfalar kenar çubuğundaki ayarları `ui.page_setup()` ile alır; hesaplama modülleri (`data_processor.py`, `squad_optimizer.py`...) arayüzden bağımsızdır.

---

## 🚀 Kurulum ve Çalıştırma

```bash
# 1. Repoyu klonlayın
git clone https://github.com/turkensar/optiscout-football-dss.git
cd optiscout-football-dss

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 3. Streamlit karar destek arayüzünü başlatın
python -m streamlit run app.py
```

### Testler

```bash
pip install pytest
python -m pytest -q
```

