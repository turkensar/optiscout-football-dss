# Lig Katsayıları Nasıl Ölçüldü?

Katsayı, "bu ligdeki üretim Big-5'te ne kadar eder?" sorusunun cevabıdır. 16387 ardışık sezon çiftindeki **3068 lig değişikliğinden** (FotMob, 22 lig) ve Avrupa kupalarıyla birbirine bağlanan maç sonuçlarından (transfermarkt-datasets) ölçüldü.

| Lig | Katsayı | Eski varsayım | Oyuncu ölçümü | Lig değiştiren | Kulüp ölçümü |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Brasileirão | **0,84** | 0,75 | 0,87 | 256 | — |
| Primeira Liga | **0,83** | 0,80 | 0,86 | 306 | 0,79 |
| Liga Profesional Argentina | **0,82** | 0,70 | 0,86 | 192 | — |
| Belgian Pro League | **0,81** | 0,80 | 0,82 | 350 | 0,79 |
| Danish Superliga | **0,81** | 0,68 | 0,77 | 138 | 0,98 |
| Süper Lig | **0,80** | 0,75 | 0,84 | 389 | 0,71 |
| Eredivisie | **0,80** | 0,75 | 0,80 | 277 | 0,83 |
| Championship | **0,79** | 0,75 | 0,80 | 623 | — |
| Super League Greece | **0,77** | 0,70 | 0,80 | 202 | 0,78 |
| MLS | **0,75** | 0,70 | 0,77 | 362 | — |
| Ekstraklasa | **0,74** | 0,65 | 0,78 | 123 | 0,73 |
| Austrian Bundesliga | **0,73** | 0,72 | 0,78 | 124 | 0,65 |
| Swiss Super League | **0,73** | 0,70 | 0,77 | 178 | 0,68 |
| Scottish Premiership | **0,68** | 0,65 | 0,69 | 147 | 0,69 |
| Croatian Football League | **0,67** | 0,68 | 0,72 | 82 | 0,58 |
| Czech First League | **0,65** | 0,68 | 0,58 | 32 | 0,66 |
| Serbian SuperLiga | **0,56** | 0,65 | — | 17 | 0,49 |

## Doğrulama (2025 ve sonrasında lig değiştirenler)

Katsayılar yalnızca 2025 öncesiyle hesaplanıp sonraki transferlerde sınandı. "Gerçek / beklenen" 1'e ne kadar yakınsa o kadar iyi.

| Üretim | Katsayılar | Tahmin hatası | Big-5'e gidenler: gerçek / beklenen | Big-5'ten çıkanlar: gerçek / beklenen |
| :--- | :--- | ---: | ---: | ---: |
| Gol+asist (933 transfer) | katsayı yok | 1,811 | 0,78 | 1,26 |
| Gol+asist (933 transfer) | eski varsayım | 1,684 | 1,04 | 0,92 |
| Gol+asist (933 transfer) | **ölçülen** | 1,663 | 1,01 | 0,95 |
| Şut (667 transfer) | katsayı yok | 3,264 | 0,83 | 1,18 |
| Şut (667 transfer) | eski varsayım | 3,111 | 1,11 | 0,87 |
| Şut (667 transfer) | **ölçülen** | 3,029 | 1,07 | 0,90 |

## Sınırlar

- Kulüpler, istatistiğin söylediğinden iyi olduğuna inandıkları oyuncuyu alır; bu yüzden oyuncu ölçümü ligleri olduğundan biraz güçlü gösterebilir.
- Katsayı gol+asist ve şuttan ölçüldü; savunma metriklerine de aynı katsayı uygulanır.
- MLS, Brezilya, Arjantin ve Championship için kulüp ölçümü yoktur (UEFA kupalarında oynamazlar). Sırbistan ve Çekya'da lig değiştiren oyuncu azdır; katsayıları daha belirsizdir.
- Big-5'in kendi içindeki ölçülen farklar (Premier League = 1): La Liga 0,88, Bundesliga 0,84, Serie A 0,88, Ligue 1 0,82. Uygulama bilerek daha yumuşak farklar kullanır.
