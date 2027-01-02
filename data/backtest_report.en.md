# Backtest: Does the Model Really Work?

## The next Transfermarkt update (2026-07-31 → 2026-12-22)

Predictions were made from summer values and autumn performance, then checked against winter values (3974 players, 19 leagues).

| According to the model | Opportunity ratio | Players | Median change | Rose 25%+ | Fell 25%+ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 (most overpriced) | 0.35 | 795 | −8% | 17% | 24% |
| 2 | 0.60 | 795 | 0% | 19% | 16% |
| 3 | 0.86 | 794 | 0% | 27% | 17% |
| 4 | 1.22 | 795 | 0% | 32% | 11% |
| 5 (most underpriced) | 2.04 | 795 | +5% | 43% | 9% |

Share of players whose value rose by at least 25% (age 27 and under, €1M and above):

| Group | Players | Rose 25%+ | Median change |
| :--- | ---: | ---: | ---: |
| **Opportunity list** (top 25% in role, ratio ≥ 1.5) | 145 | **71%** | +50% |
| Playing equally well but not looking cheap (ratio < 1.5) | 537 | 43% | +17% |
| Everyone not on the list | 2069 | 34% | 0% |

- With age, league, role and starting value held constant, the effect is 0.20 (t = 16.7). The OptiScout score on its own is a stronger signal (t = 20.1).

## One year later (2022-23, 2023-24, 2024-25 seasons)

At the end of each season, predictions used only what was known on 1 July and were checked against the value one year later (6590 player-seasons, 12 European leagues).

| According to the model | Opportunity ratio | Players | Median change | Rose 25%+ | Fell 25%+ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 (most overpriced) | 0.49 | 1319 | −17% | 19% | 40% |
| 2 | 0.75 | 1317 | −14% | 20% | 39% |
| 3 | 0.99 | 1318 | −14% | 22% | 38% |
| 4 | 1.30 | 1317 | −12% | 23% | 35% |
| 5 (most underpriced) | 1.98 | 1319 | −7% | 28% | 32% |

Effects with age, league, position and starting value held constant (t > 2 counts as significant):

| Season | Simple model | Advanced model (with FotMob metrics) | FotMob rating only |
| :--- | ---: | ---: | ---: |
| 2022-23 | 0.035 (t 1.9) | 0.129 (t 5.9) | t 10.3 |
| 2023-24 | 0.001 (t 0.0) | 0.067 (t 3.2) | t 6.3 |
| 2024-25 | −0.033 (t −1.8) | 0.076 (t 3.7) | t 8.9 |
| all | −0.000 (t −0.0) | 0.091 (t 7.5) | t 14.7 |

**Model that learns the value rise directly** (trained on earlier seasons, tested on 2024-25; overall, 22% of players rose by at least 25% that season):

| Inputs | Rank correlation | Rose 25%+ in the top 10% | Rose 25%+ in the bottom 10% |
| :--- | ---: | ---: | ---: |
| Age, value, league, position | 0.42 | 47% | 1% |
| + basic statistics | 0.44 | 48% | 1% |
| + FotMob metrics | 0.46 | 53% | 1% |

## How to read this

- What is measured is Transfermarkt value, not actual fees or success on the pitch.
- Part of the signal in the winter test is Transfermarkt reacting to the same autumn performance the model saw: the model's real skill is seeing the right direction before the market is updated.
- One year ahead the effect is small (the summer update has already priced the season in); young age alone is a much stronger sign of a value rise.
- Players without a final value (left the league, moved out of coverage) were not counted, so the results may be slightly optimistic.
