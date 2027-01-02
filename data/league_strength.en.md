# How Were the League Factors Measured?

The factor answers the question "how much is output in this league worth in the Big-5?". It was measured from **3068 league changes** across 16387 consecutive season pairs (FotMob, 22 leagues) and from match results linked through European cups (transfermarkt-datasets).

| League | Factor | Old assumption | Player estimate | League changers | Club estimate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Brasileirão | **0.84** | 0.75 | 0.87 | 256 | — |
| Primeira Liga | **0.83** | 0.80 | 0.86 | 306 | 0.79 |
| Liga Profesional Argentina | **0.82** | 0.70 | 0.86 | 192 | — |
| Belgian Pro League | **0.81** | 0.80 | 0.82 | 350 | 0.79 |
| Danish Superliga | **0.81** | 0.68 | 0.77 | 138 | 0.98 |
| Süper Lig | **0.80** | 0.75 | 0.84 | 389 | 0.71 |
| Eredivisie | **0.80** | 0.75 | 0.80 | 277 | 0.83 |
| Championship | **0.79** | 0.75 | 0.80 | 623 | — |
| Super League Greece | **0.77** | 0.70 | 0.80 | 202 | 0.78 |
| MLS | **0.75** | 0.70 | 0.77 | 362 | — |
| Ekstraklasa | **0.74** | 0.65 | 0.78 | 123 | 0.73 |
| Austrian Bundesliga | **0.73** | 0.72 | 0.78 | 124 | 0.65 |
| Swiss Super League | **0.73** | 0.70 | 0.77 | 178 | 0.68 |
| Scottish Premiership | **0.68** | 0.65 | 0.69 | 147 | 0.69 |
| Croatian Football League | **0.67** | 0.68 | 0.72 | 82 | 0.58 |
| Czech First League | **0.65** | 0.68 | 0.58 | 32 | 0.66 |
| Serbian SuperLiga | **0.56** | 0.65 | — | 17 | 0.49 |

## Validation (league changes from 2025 onwards)

The factors were computed from data before 2025 only and tested on later transfers. The closer "actual / expected" is to 1, the better.

| Output | Factors | Prediction error | Moves to the Big-5: actual / expected | Moves out of the Big-5: actual / expected |
| :--- | :--- | ---: | ---: | ---: |
| Goals+assists (920 transfer) | no factor | 1.818 | 0.78 | 1.26 |
| Goals+assists (920 transfer) | old assumption | 1.691 | 1.04 | 0.92 |
| Goals+assists (920 transfer) | **measured** | 1.669 | 1.01 | 0.95 |
| Shots (659 transfer) | no factor | 3.263 | 0.83 | 1.18 |
| Shots (659 transfer) | old assumption | 3.113 | 1.11 | 0.87 |
| Shots (659 transfer) | **measured** | 3.036 | 1.07 | 0.90 |

## Limits

- Clubs sign players they believe are better than their statistics suggest, so the player estimate may make leagues look slightly stronger than they are.
- The factor was measured on goals+assists and shots; the same factor is applied to defensive metrics.
- There is no club estimate for MLS, Brazil, Argentina and the Championship (they do not play in UEFA cups). Few players changed leagues from Serbia and Czechia, so their factors are less certain.
- Measured gaps within the Big-5 (Premier League = 1): La Liga 0.88, Bundesliga 0.84, Serie A 0.88, Ligue 1 0.82. The app deliberately uses gentler gaps.
