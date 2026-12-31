# Geriye Dönük Test: Model Gerçekten İşe Yarıyor mu?

## Bir sonraki Transfermarkt güncellemesi (2026-07-31 → 2026-12-22)

Yaz değerleri ve sonbahar performansıyla tahmin yapıldı, sonra kış değerlerine bakıldı (3974 oyuncu, 19 lig).

| Modele göre | Fırsat katsayısı | Oyuncu | Ortanca değişim | %25+ artan | %25+ düşen |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 (en pahalı) | 0,35 | 795 | −%8 | %17 | %24 |
| 2 | 0,60 | 795 | %0 | %19 | %16 |
| 3 | 0,86 | 794 | %0 | %27 | %17 |
| 4 | 1,22 | 795 | %0 | %32 | %11 |
| 5 (en ucuz) | 2,04 | 795 | +%5 | %43 | %9 |

Değeri en az %25 artanların oranı (27 yaş ve altı, €1M ve üstü):

| Grup | Oyuncu | %25+ artan | Ortanca değişim |
| :--- | ---: | ---: | ---: |
| **Fırsat listesi** (rolünde en iyi %25, katsayı ≥ 1,5) | 145 | **%71** | +%50 |
| Aynı derecede iyi oynayan ama ucuz görünmeyen (katsayı < 1,5) | 537 | %43 | +%17 |
| Listede olmayan herkes | 2069 | %34 | %0 |

- Yaş, lig, rol ve başlangıç değeri sabit tutulunca etki 0,20 (t = 16,7). OptiScout skoru tek başına daha güçlü bir gösterge (t = 20,1).

## Bir yıl sonrası (2022-23, 2023-24, 2024-25 sezonları)

Her sezonun bitiminde, 1 Temmuz'da bilinenlerle tahmin yapıldı; bir yıl sonraki değere bakıldı (6590 oyuncu-sezon, 12 Avrupa ligi).

| Modele göre | Fırsat katsayısı | Oyuncu | Ortanca değişim | %25+ artan | %25+ düşen |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 (en pahalı) | 0,49 | 1319 | −%17 | %19 | %40 |
| 2 | 0,75 | 1317 | −%14 | %20 | %39 |
| 3 | 0,99 | 1318 | −%14 | %22 | %38 |
| 4 | 1,30 | 1317 | −%12 | %23 | %35 |
| 5 (en ucuz) | 1,98 | 1319 | −%7 | %28 | %32 |

Yaş, lig, mevki ve başlangıç değeri sabit tutulunca etkiler (t > 2 anlamlı sayılır):

| Sezon | Basit model | Gelişmiş model (FotMob metrikleriyle) | Yalnızca FotMob reytingi |
| :--- | ---: | ---: | ---: |
| 2022-23 | 0,035 (t 1,9) | 0,129 (t 5,9) | t 10,3 |
| 2023-24 | 0,001 (t 0,0) | 0,067 (t 3,2) | t 6,3 |
| 2024-25 | −0,033 (t −1,8) | 0,076 (t 3,7) | t 8,9 |
| hepsi | −0,000 (t −0,0) | 0,091 (t 7,5) | t 14,7 |

**Değer artışını doğrudan öğrenen model** (önceki sezonlarla eğitildi, 2024-25 sezonunda sınandı; o sezonda en az %25 değerlenenlerin genel oranı %22):

| Girdiler | Sıralama korelasyonu | İlk %10'da %25+ artan | Son %10'da %25+ artan |
| :--- | ---: | ---: | ---: |
| Yaş, değer, lig, mevki | 0,42 | %47 | %1 |
| + temel istatistikler | 0,44 | %48 | %1 |
| + FotMob metrikleri | 0,46 | %53 | %1 |

## Nasıl okunmalı

- Ölçülen şey Transfermarkt değeridir; gerçek bonservis ya da sahadaki başarı değildir.
- Kış testindeki sinyalin bir kısmı, Transfermarkt'ın modelin de gördüğü sonbahar performansına tepki vermesidir: modelin asıl becerisi, piyasa güncellenmeden önce doğru yönü görmektir.
- Bir yıl sonrası için etki küçüktür (yaz güncellemesi sezonu zaten fiyatlamıştır); genç yaş, tek başına çok daha güçlü bir değer artışı göstergesidir.
- Son değeri bulunmayan oyuncular (ligi bırakan, kapsam dışına giden) sayılmadı; sonuçlar bu yüzden biraz iyimser olabilir.
