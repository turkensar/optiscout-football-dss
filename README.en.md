[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://optiscout-turkensar.streamlit.app/?lang=en)
[![tests](https://github.com/turkensar/optiscout-football-dss/actions/workflows/tests.yml/badge.svg)](https://github.com/turkensar/optiscout-football-dss/actions/workflows/tests.yml)

[Türkçe](README.md) · **English**

# ⚽ OptiScout: Data-Driven Football Scouting & Squad Optimization DSS

An interactive **Decision Support System (DSS)** built on **2026-2027 FBref** data for Europe's Big-5 leagues (Premier League, La Liga, Serie A, Bundesliga, Ligue 1) and **17 extra leagues, including the Süper Lig** (22 leagues, about 7,500 players). It combines **data engineering**, **statistical similarity (style + level)**, **machine learning (market value regression)** and **operations research (Mixed-Integer Linear Programming, MILP)**.

![OptiScout demo](images/demo.gif)

---

## 🎯 Purpose and Problems Solved

Scouting and squad planning in modern football analytics rest on a few analytical problems:
1. **Fair performance comparison:** players with different playing times and roles (centre-back, full-back, defensive midfielder, winger, striker...) are normalised per 90 minutes and scored with 0-100 percentiles within their own role.
2. **Replacements and similar players:** finding the young talents who are statistically closest to the profile of a star who has left or costs too much.
3. **Constrained squad building:** building the XI with the highest mathematical return under a formation, **transfer budget**, average age limit and club quota, and measuring how much the squad improves as the budget grows (diminishing returns).
4. **Squad gap analysis and transfer plan:** finding the weakest positions in a club's current squad and choosing the signings that improve the team most with a limited budget and number of transfers.
5. **Opportunity detection:** finding players whose market value is low for their performance, in other words players the market has not priced yet.

---

## 🏗️ System Architecture and Methodology

| Module | File | Method | Description |
| :--- | :--- | :--- | :--- |
| **1. Data engineering and scoring** | `data_processor.py` | Per-90 normalisation and role-based percentile ranks | Cleans raw FBref data, groups players by Transfermarkt sub-position, adjusts defensive metrics for possession, measures team impact (goal difference while on the pitch), pulls inflated rates of low-minute players towards the role average with **Bayesian shrinkage**, and produces a 0-100 **OptiScout_Score** with Attack, Creativity, Defence and Discipline sub-scores. |
| **2. Similar player engine** | `similarity_engine.py` | `StandardScaler` (z-score) + weighted cosine similarity + RBF distance kernel | Standardises role-based per-90 vectors and combines **style** (cosine: direction of the profile) with **level** (z-distance: volume of output): Similarity = Style × (0.65 + 0.35 × Level). A far more productive star with the same profile therefore comes out about 78% similar instead of 100%. Overlapping metrics get half weight. No training needed, and it is explainable. |
| **3. Best XI solver** | `squad_optimizer.py` | Mixed-integer linear programming (`scipy.optimize.milp`, HiGHS) | Maximises the total squad score under the chosen formation, **transfer budget**, average age and club limits; draws the budget-performance curve and builds a **transfer plan for a club**. Formations are defined with **tactical roles** based on Transfermarkt sub-positions (LB, CB, DM, AM, RW, ST...). |
| **4. Market value model** | `value_model.py` | Gradient boosting (+ Ridge for interpretation), 5-fold cross-validation grouped by player | Estimates the market value expected from performance, age, league and role, and lists top-tier players whose real value is far below the estimate as opportunities. |
| **5. Market value matching** | `scripts/build_market_values.py` | Tiered matching with name normalisation, birth year and club similarity | Matches FBref players with Transfermarkt market values, sub-positions and contract expiry dates and writes `data/market_values.csv`. |
| **6. Adding leagues** | `scripts/add_league.py` | Joining FBref tables by player id | Converts the 5 tables downloaded from FBref (standard, keepers, shooting, playing time, misc) to the main column format in `data/leagues/`. The app loads every league in that folder. |
| **7. Interactive interface** | `app.py`, `views/`, `ui/` | `Streamlit` (multipage) and `Plotly` | Role-based rankings, a four-quadrant outlier map, radar comparison, a tactics board and the budget-performance curve. |

---

## 📸 Application Screenshots

### 1. Role-Based Player Ranking
Scores are computed within roles: wingers are compared with wingers, full-backs with full-backs.
![Role-based ranking](images/overview.png)

### 2. Four-Quadrant Performance Map
![Four-quadrant map](images/quadrant.png)

### 3. Replacements and Wonderkids by Style + Level Similarity
Wingers under 23 who resemble Lamine Yamal. **Style** is the direction of the profile and **Level** the closeness of output volume; Tidiam Gomis has the most similar style (93.2) but ranks behind Antonio Nusa because his level is lower.
![Similarity engine](images/similarity.png)

### 4. Best XI with a Budget (MILP) and Tactics Board
A €250M solution with Arda Güler and Hakan Çalhanoğlu locked in (🔒). The model fills the other nine places and roles around them; Arda Güler plays in central midfield instead of his natural role, so his score is reduced by the fit factor.
![Best XI](images/optimal_xi.png)

### 5. Budget-Performance Curve
The model is solved again for different budgets; where the curve flattens, extra spending no longer brings a meaningful return.
![Budget-performance curve](images/budget_frontier.png)

### 6. Squad Gap Analysis and Transfer Plan
Galatasaray example (€50M budget, at most 2 signings): the model suggests signings for the two weakest positions, goalkeeper and centre-back (★ = new). The waterfall chart shows how much of the +5.8 points in the XI average comes from each position.
![Transfer plan](images/transfer_plan.png)

### 7. Opportunities (Market Value Model)
Yellow points above the line are players in the top 25% of their role whose market value is far below the estimate.
![Opportunities](images/value_opportunities.png)

---

## 🧮 Mathematical Optimization Model (MILP)

For a pool of $N$ players, the squad optimizer defines a binary decision variable $x_{i,r} \in \{0, 1\}$ for every player $i$ and every tactical role $r \in E_i$ he can play, and solves:

$$\max \sum_{i=1}^{N} \sum_{r \in E_i} \left( \text{Score}_i \cdot \alpha_{i,r} \right) x_{i,r}$$

Here $\alpha_{i,r}$ is the **role-fit factor**. It comes from the Transfermarkt sub-position: 1.0 in the natural role and 0.80–0.95 in nearby roles (e.g. a left-back is 1.0 at left wing-back and 0.85 at right-back; an attacking midfielder is 0.85 on the wing). Players without a known sub-position get 0.9 based on their main FBref position.

| Formation | Roles |
| :--- | :--- |
| `4-3-3` | GK · LB · CB×2 · RB · DM · CM×2 · LW · RW · ST |
| `4-2-3-1` | GK · LB · CB×2 · RB · DM×2 · AM · LW · RW · ST |
| `4-4-2` | GK · LB · CB×2 · RB · CM×2 · LM · RM · ST×2 |
| `3-5-2` | GK · CB×3 · LWB · RWB · DM · CM×2 · ST×2 |
| `3-4-3` | GK · CB×3 · LWB · RWB · CM×2 · LW · RW · ST |

**Constraints:**
* **Formation roles:** for every role $r$, $\sum_{i} x_{i,r} = R_r$ (this also guarantees 11 players)
* **One selection per person:** the same player (even with several role variables or two club rows after a mid-season transfer) is chosen at most once: $\sum_{i \in \text{person}_j} \sum_{r} x_{i,r} \le 1$
* **Club quota:** for every club $c$, $\sum_{i \in C_c} \sum_{r} x_{i,r} \le K_{\max}$
* **Maximum average age:** $\sum_{i,r} \text{Age}_i \cdot x_{i,r} \le 11 \cdot \text{Age}_{\max}$
* **Budget:** $\sum_{i,r} \text{Value}_i \cdot x_{i,r} \le B$ (Value: Transfermarkt market value in €)
* **User locks:** for every player $i \in L$ marked "Must play", $\sum_{r} x_{i,r} = 1$; players marked "Do not use" leave the pool. Locked players ignore the league, club and age filters, and the model fills the rest around them. If the locks conflict with other constraints (e.g. two strikers in a 4-3-3), the model explains why.

With the budget constraint on, players without a known market value are removed from the pool; otherwise the model would treat them as free and fill the squad with them.

---

## 💶 Budgeted Squads and the Budget-Performance Curve

The real question for a decision maker is not "who is the best XI?" but **"what is the best XI I can build with this budget?"**. The model is solved again at different budgets under the same constraints to produce a **budget-performance curve**. Example (4-3-3, at most 2 per club, average age ≤ 26.5, this season's form only, cost = market value):

| Budget | Role-adjusted average score | Spent |
| :--- | :--- | :--- |
| €25M | 66.2 | €25M |
| €50M | 70.6 | €49M |
| €100M | 73.9 | €94M |
| €200M | 76.3 | €179M |
| €400M | 77.8 | €366M |
| Unlimited | 77.9 | €516M |

Going from €25M to €100M improves the squad by about 8 points, while the next €300M adds only about 4, and after €400M the curve is flat. This kind of diminishing-returns analysis shows how far a transfer budget is meaningful.

### Market value data

Values come from the `players` table of [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets), an openly licensed (CC0) project compiled from Transfermarkt.

> ⚠️ **The source has not been updated since July 2026.** The project's automatic pipeline stopped in mid-July 2026, and in September 2026 the project announced that updates had stopped with no date for a restart. The data is dated **6 July 2026** (market value records up to 12 June), so summer transfers, contract extensions and 2026/27 squads are missing. The weekly job still downloads the source: if the file is unchanged (same SHA-256), the data date is not moved forward and only new FBref players are matched. If the source is updated again, the system notices by itself.

To rebuild the matching:

```bash
# download players.csv(.gz) into data/, then:
python scripts/build_market_values.py --tm data/players.csv.gz
```

About 90% of FBref players are matched (Premier League 94%, Ligue 1 84%). Matching is tiered: full name → word set → surname + first-name prefix → fuzzy similarity. The birth year must agree at every step, and ambiguous matches are left empty on purpose.

---

## 🏟️ Squad Gap Analysis and Transfer Plan

"Who is the best XI?" is not realistic for a club. The real question is **"whom should I add to my squad, with this budget, to improve the team most?"**. The module works in three steps:

1. **Current XI:** the best XI from the club's own players is found with MILP. If the squad has no natural player for a role (e.g. left-back), an outfield player is placed there with a **0.5 fit factor**, so the gap shows up in the score.
2. **Gaps:** the positions with the lowest role-adjusted scores in the current XI are listed.
3. **Transfer plan:** the club's own players (cost 0) and outside players (cost = market value) enter the same model with two extra constraints:

$$\sum_{i \in \text{Out}} \sum_{r} \text{Value}_i \cdot x_{i,r} \le B \qquad \sum_{i \in \text{Out}} \sum_{r} x_{i,r} \le N_{\text{signings}}$$

The model decides who to sign **and who drops to the bench**. For example, when a new full-back arrives, the centre-back who was filling in returns to his own position. For every gap, alternative candidates who fit the budget and are better than the current player are also listed, so the decision maker is not tied to a single "optimum".

**Player sales (optional):** an extra binary variable $s_i$ ("sell him?") is defined for each of the club's players. A sold player cannot play, and the income is added to the budget:

$$\sum_{i \in \text{Out}} \sum_{r} \text{Fee}_i \cdot x_{i,r} \;\le\; B + \sum_{i \in \text{Club}} \text{Income}_i \cdot s_i \qquad \sum_{r} x_{i,r} + s_i \le 1 \qquad \sum_i s_i \le N_{\text{sales}}$$

Sale income also uses the realistic fee (an expiring contract brings little, a key player brings a premium), and a very small penalty in the objective ensures a player is sold only if the sale funds a better signing.

**Key players and the human decision:** **key players** (≥ 65% of team minutes) are **not for sale by default**, because a club does not sell an in-form key player for a purely numerical gain. The user can edit the list: the model suggests, the decision maker decides. In a zero-budget scenario, for example, Real Madrid keeps its key players, sells rotation and fringe players (Dumfries, Rüdiger) and buys a centre-back, a left-back and a midfielder; the role-adjusted score rises from 63.3 to 68.5.

**Example (Juventus, 4-3-3, €30M, at most 1 signing, form only):** the squad has no natural left-back, so a centre-back (Lucumí) plays there and his role-adjusted score falls to 26.1. The model suggests a €7M left-back, and the team average rises from 52.0 to 56.4. With €50M and 2 signings, a striker is added too.

**Where does the improvement come from? (waterfall chart)** The plan pairs the current XI with the XI after transfers position by position. A player who stays in the same role is paired with himself; changed positions form an "out → in" pair. Each gap divided by 11 is one bar, and the bars add up exactly to the difference between the two averages. Bars without a ★ are moves within the squad.

---

### 🧩 Position data and manual corrections

FBref only gives coarse positions (DF/MF/FW). Roles such as full-back, winger and defensive midfielder come from the Transfermarkt sub-position:

* **Match check:** if the Transfermarkt record clearly contradicts the FBref position (e.g. a midfielder matched with a goalkeeper), it is a different person and the match is rejected.
* **Records used for position only:** an old record or one without a current market value is used only for position if the name matches exactly; value and contract stay empty. This gave 207 more players a known position.
* **Full-backs do not switch sides:** inverted wingers are common, but a full-back rarely changes sides. A left-footed left-back fits at right-back only at 0.6. There is no penalty if his foot suits the side or he is two-footed.
* **Manual corrections:** players whose position changed during the season are corrected in `data/position_overrides.csv`:

```csv
Player,Squad,Sub_Position,Note
Example Player,Galatasaray,Left Winger,moved to the wing during the season
```

`Sub_Position` must be one of Transfermarkt's English sub-position names (Goalkeeper, Centre-Back, Left-Back, Right-Back, Defensive Midfield, Central Midfield, Attacking Midfield, Left Midfield, Right Midfield, Left Winger, Right Winger, Second Striker, Centre-Forward). If `Squad` is empty, the player is corrected at all clubs. On the pitch, the label of a player used out of position shows his natural position.

### 🧭 Realistic transfer targets (club and player rules)

Without a realism rule the model suggests the same few players with the best score/price ratio to every club. In a trial, Rodri was suggested to 14 of 40 clubs and Harry Kane to 12, including small ones. The candidate pool is therefore filtered:

* **Club level** = the squad's total Transfermarkt value. A player is suggested only to clubs worth at least **50%** of his current club. Players near the end of their careers step down more easily, so the threshold is **35%** for age **31 and over**.
* **Player level** = the player's market value and estimated fee. Neither may exceed **12%** of the buyer's total squad value (record signings are usually around 8-12% of squad value; about €31M at most for a €260M squad). The share can be changed with "Most expensive signing".
* **Star rule:** a **key player** (under 31) of a club whose squad is worth at least **1.5 times** the buyer's is not suggested.
* **End-of-career discount:** no key-player or recent-signing premium from age 32; the estimated fee (and sale income) does not exceed the market value.

**Priority positions:** if "🎯 Positions that must be strengthened" is used, the model always signs an outside player for each chosen position. These positions appear first in the gap and candidate lists.

With these rules, the largest number of clubs receiving the same suggestion fell from 14 to 5. The rule can be switched off, and the 50% threshold changed with "Club level tolerance". The thresholds are assumptions: wages, the player's wishes and European football are not in the model.

## 💶 Current Transfermarkt Values (manual collection)

The Kaggle copy of Transfermarkt (`davidcariboo/player-scores`) has not been updated since July 2026. Transfermarkt's own market value updates (e.g. December 2026) are collected league by league from club squad pages in a browser, slowly (a few seconds per page), and written to `data/tm_live_values.csv` with `scripts/import_tm_live.py`.

- `build_market_values.py` puts this file on top of the Kaggle data: for the same player number, the club, value, contract, position and foot are updated, and players missing from Kaggle are added. When a league is collected again, its old rows are replaced.
- Collected leagues and their dates are kept in `data_versions.json > transfermarkt_live` and shown in the sidebar.
- Whether a player has left his club ("Left_Club") is decided from the current club in this file: if he appears in another squad, or in no squad of a league with current data (European calendar), he no longer counts at his old club. Spelling differences between club names are resolved by the majority of the squad.
- Transfermarkt's terms of use forbid automated collection; this is done rarely, slowly and only for non-commercial use. If a verification screen appears, collection stops.

## 📊 FotMob Advanced Player Metrics

FBref removed advanced statistics such as xG and progressive passes when it lost Opta data in January 2026. The gap is filled with FotMob's season statistics files (`scripts/update_fotmob_players.py` → `data/fotmob_players.csv`, 22 leagues; also refreshed by the weekly GitHub job).

- **Metrics:** xG, xA, xGOT, chances created, big chances created, touches in the opposition box, line-breaking passes, recoveries, possession won in the final third, defensive actions, dribbles, pass accuracy, goals prevented (goalkeepers) and the FotMob rating.
- **Matching:** FotMob team → FBref club, then the player's name within the club. 89-100% of players with 90+ minutes are matched, depending on the league.
- **Role in the score:** in Attack xG (25%) and box touches (15%); in Creativity xA (20%), chances created (15%) and line-breaking passes (15%); in Defence recoveries (20%) and high recoveries (20%); in Goalkeeping goals prevented (45%). They go through the same small-sample and league strength corrections.
- **Shown on the profile only:** tackles, interceptions, clearances, blocks, errors leading to a shot, penalties conceded and won, big chances missed, accurate long balls; for goalkeepers high claims and sweeper actions. These are not in the score, similarity or value model (`data_processor.FOTMOB_DETAIL`). Errors leading to a shot are not available in Argentina and Czechia. FotMob's per-90 lists only include players who featured in about half of their team's matches.
- **From player pages (Süper Lig and the Big-5):** dribbled past, accurate crosses, non-penalty xG, goals and xG conceded while on the pitch, how goals were scored, and errors leading to a goal for goalkeepers (`scripts/update_fotmob_pages.py` → `data/fotmob_pages.csv`). Shown on the profile, not in the score. Pages are read one by one and slowly, so this is refreshed by hand and not by the weekly job. For long runs `--missing` is used (`--big5 --missing --min-minutes 270`): it saves as it goes and continues where it stopped.
- **Missing data:** if FotMob does not list a player, the metric is skipped and its weight is spread over the other metrics (it counts as neither 0 nor 50). This happens for players who featured in fewer than about half of their team's matches, and in leagues where FotMob does not give the statistic at all (xG, xA and goals prevented in Croatia, Czechia and Serbia; box touches and high recoveries in Argentina). No free source has PPDA for all leagues; possession won in the final third is used for high pressing.

## 🥊 Sofascore Metrics (duels, aerials, possession lost)

A few metrics that FotMob lacks come from Sofascore's season statistics. Sofascore blocks automated requests, so the data is collected slowly with the tournament page open in a browser, saved as JSON, matched to FBref players with `scripts/import_sofascore.py` and written to `data/sofascore_players.csv` (22 leagues; 82-100% of players with 90+ minutes are matched).

- **Metrics:** duels and aerials won (count and percentage), ground duel percentage, possession lost, accurate final-third passes, key passes, Sofascore rating.
- **Role in the score:** duels won (15%) and aerials (10%) in Defence; final-third passes (10%) and possession lost (10%, lower is better) in Creativity. Missing metrics are skipped.
- They are also used in the replacement search, and head-to-head cards show aerials, duel percentage and possession lost depending on the role. This data is not part of the weekly job; it is refreshed by hand, rarely.

## 🎨 Team Style Fit

For a possession team whose opponents sit deep and leave little space, such as Fenerbahçe or Galatasaray, players from teams in a similar role carry less adaptation risk: the star of a counter-attacking team may not produce the same numbers against packed defences.

- **Data:** FotMob's team season statistics (`scripts/update_team_style.py` → `data/team_style.csv`) for all 22 leagues, refreshed by the weekly job. If FotMob cannot be reached, the old file stays. League and season numbers are in `data/fotmob_leagues.json`.
- **Profile:** possession (weight 2), xG share = xG / (xG + xG conceded) (1.5; goal share where xG is not given), touches in the opposition box per match (1.5), accurate passes (1), long-ball ratio (0.7), possession won in the final third / high press (1), tackles won + interceptions (0.7), accurate crosses (0.5). Every feature is turned into a z-score **relative to the team's own league**, so a team that dominates the Süper Lig is matched with one that plays the same part in the Netherlands or Greece.
- **Fit (0-1):** an RBF kernel of the weighted mean squared difference, `exp(-0.5·d²)`.
- **Use:** with the *Team style fit* weight in the sidebar (20% by default), the candidate score is multiplied by `1 + weight × (fit − 0.5)` in the transfer plan (MILP objective) and the replacement search (ranking). Reported scores do not change; tables show a "Team Style" column. The Transfer Planner lists the club's style profile and the closest teams.
- **Limit:** "possession won in the final third" is used instead of PPDA. FotMob data is for non-commercial use, and only team-level totals and averages are written to the repo.

## 📝 Contract Status and Estimated Transfer Fee

Market value does not always show what a player can really be bought for. A club sells a player with an expiring contract cheaply rather than lose him for nothing, and an out-of-contract player comes for free. OptiScout uses the contract expiry date from Transfermarkt to compute an **estimated transfer fee** for the next summer window (1 July 2027):

| Contract status (July 2027) | Estimated fee |
| :--- | :--- |
| Expired (free) | 15% of market value (signing bonus, agent's share and similar costs) |
| Final year (ends in 2028) | 60% of market value |
| Longer / unknown | Full market value |

The fee is also adjusted by the player's **status in the squad**, because a club does not let an in-form key player go at market value:

| Squad status (share of team minutes) | Multiplier |
| :--- | :---: |
| Key player (≥ 65%) | ×1.40 |
| Rotation (40–65%) | ×1.00 |
| Fringe (< 40%) | ×0.75 |

There is no status premium for a player whose contract is expiring (the club has no bargaining power).

**Players who changed clubs after the data date.** If the club in FBref differs from the one in Transfermarkt, the player moved after the snapshot and the recorded contract belongs to his old club. His contract date is not used, no discount applies ("Summer transfer – contract info out of date"), and the fee is at least 1.2 times the market value (`FEE_FACTOR_RECENT_MOVE`; ×1.4 for a key player). The reason: a club that has just signed a player does not have to sell him and will want more than it paid. The 1.2 is an assumption. Club names are simplified before comparison, and the Transfermarkt name seen for most of a squad counts as the same club. For promoted teams the Transfermarkt club may be years old, so the 1.2 multiplier can overstate the fee for some players.

**Manual corrections.** Known transfers and extensions go into `data/contract_overrides.csv`; these values override the Transfermarkt data and the rule above. Empty fields are left unchanged. One exception: if the current Transfermarkt collection has a value for the player, a manually entered **value** is ignored. For a correction made after the collection, add a `Date` (YYYY-MM-DD) column.

```csv
Player,Squad,Contract_Expiry,Market_Value_EUR,Note
Lassine Sinayoko,Paris FC,2029-06-30,8000000,"From Auxerre in July 2026, ~8M€"
```

It can be switched on and off with "Realistic transfer fee" in the sidebar; when on, the budget constraint, transfer plan, sale income and opportunity list use this estimated fee.

**The effect is largest at small budgets** (4-3-3, at most 2 per club, average age ≤ 26.5, form only):

| Budget | Market value only | With contract status |
| :--- | :---: | :---: |
| €10M | 60.9 | **67.1** |
| €25M | 66.2 | **70.1** |
| €50M | 70.6 | **72.9** |
| €100M | 73.9 | 74.6 |
| €200M | 76.3 | 76.3 |

Following expiring contracts lets a club with a small budget build a clearly better squad with the same money; at large budgets the gap closes.

---

## 💎 Opportunities: The Market Value Model

A **gradient boosting** model (HistGradientBoosting) estimates **log(market value)** from this season's performance (OptiScout, sub-scores, FotMob/Sofascore ratings and metrics such as xG, xA, duels, dribbles, goals and shots), age, minutes, share of starts, share of club minutes, height, contract length, **the past two seasons** (league minutes, goals+assists/90, career minutes, national team tournament minutes), league and role. The result is the **performance value**. Players in the top tier of their role with an opportunity ratio (performance value / real value) of at least 1.5 are listed as **opportunities**; the backtest uses the same threshold.

**Design decisions:**
* **Out-of-fold estimates:** each estimate comes from a model that did not see the player in training (5-fold cross-validation). Folds are grouped by player (`GroupKFold`, `Player_ID`), so both records of a player who changed clubs mid-season are in the same fold. Club strength is also computed from training data only in each fold. A model trained on all data would return the memorised value and the signal would vanish. R² is on log(value), and the "median error" is not a confidence interval.
* **Club strength was deliberately left out of the performance value:** adding the average value of team-mates (excluding the player) lowers the error, but the model then learns that "a good player at a small club is cheap" and misses exactly the hidden gems we are looking for. A separate **estimate including the club** is also produced and shown on the profile; the gap between the two is the effect of the club and reputation on the price.
* **Model choice:** gradient boosting captures interactions such as age × performance and league × performance, and handles missing metrics by itself. A linear Ridge model is trained separately for interpretable effects ("by what percentage do 10 more points raise the value?").

**Results (5-fold grouped cross-validation, 6,857 players, December 2026):**

| Model | R² (log value) | Median error |
| :--- | :---: | :---: |
| Age + league + role only | 0.55 | – |
| Linear model (Ridge, the old opportunity model) | 0.71 | 52% |
| + contract length, FotMob/Sofascore and extra metrics, gradient boosting | 0.76 | 47% |
| + past two seasons and national team (**opportunity model**) | 0.80 | **42%** |
| + club strength and European cup minutes (**estimate including the club**) | 0.85 | 35% |

Values below €500K are coarsely rounded on Transfermarkt (error around 100% in that band); without them the opportunity model's error is 40%. Metrics tied to team strength (raw +/-, team impact, European cup minutes) lower the error a little more but have the same problem as club strength, so they are not in the opportunity model.

**Past seasons** (`scripts/build_prev_seasons.py`, `data/prev_seasons.csv`): league minutes and goals+assists in the last two completed seasons, total league minutes, and national team tournament minutes over the past ~2.5 years, from [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) (CC0) match records. The dataset covers about 14 European leagues. For players from the Championship, MLS, South America and Central/Eastern Europe the fields stay empty and the model works without them (about 49% of training players have past-season data).

The error varies by league: lowest in the Premier League, highest in Portugal, Greece, Scotland and the Süper Lig, where big-club premiums are high. **Finding:** this season's performance explains only part of market value; club, league, reputation and past seasons matter more. Opportunity detection rests on the market not fully pricing current performance (the *Moneyball* idea). Most of the remaining error is club reputation (deliberately not in the model) and leagues without past-season data.

### 🧪 Backtest: does the model really work?

`scripts/backtest.py` puts the model through two separate tests; the tables are in `data/backtest_report.en.md` and on the app's Methodology page.

* **The next update (July → December 2026, 3,974 players, 19 leagues):** the model saw only summer values and the performance data of the day the first values were collected (from git history). Of the 145 players on the opportunity list, 71% gained at least 25% in Transfermarkt's winter update; among those who played equally well but did not look cheap it was 43%, and among everyone not on the list 34%.
* **One year later (end of 2022-23, 2023-24 and 2024-25; 6,590 player-seasons, 12 leagues):** a simple model with only age, minutes and goals+assists shows **no signal** of later value gains (t ≈ 0). With FotMob metrics the effect is significant in all three seasons but **small** (t = 3.2-5.9).
* **Conclusion:** the model's real skill is seeing the right direction before the market is updated. For long-term value growth, young age and ratings are stronger signs than the opportunity ratio. What is measured is Transfermarkt value, not real fees or success on the pitch.

The list is therefore **a first filter, not a decision**: injury history, potential and early-season luck are not in the model.

---

## 📈 Likely to Rise

The opportunity model asks "is he cheap for his performance today?". In the backtest, cheapness predicted the rise **one year later** only weakly, so a separate model was built to learn the rise directly (`value_growth.py`).

* **Training:** what was known every 5 January since 2014 (age, market value, position, share of minutes, goals+assists, team goal difference, squad value) and the Transfermarkt value one year later; 14 European leagues, 32,000 records (transfermarkt-datasets, CC0). The table has no player names. Target: a value rise of at least 25%; a separate model estimates a drop of at least 25%.
* **Test:** each year from 2019 to 2025 was tested with a model trained on earlier years only (January 2020 excluded because of pandemic markdowns). Of the most promising 10%, **65%** gained at least 25%; the overall rate was 27%, and 55% if only the youngest had been picked. The probabilities are close to reality: of those given 65% on average, 62% rose.
* **Latest test (January → December 2026):** 80% of the most promising 10% rose against 34% overall (2,256 players with a current value; slightly optimistic because players who left the league are not counted).
* **Other leagues:** the model deliberately does not use the league name. When a league was removed from training and used only for testing, ranking quality changed by at most 0.01 (13 leagues).
* **Limits:** optimistic above €30 million (it said 30% on average and 17% happened). It does not see scouting reports, injuries or contracts, and the OptiScout score is not an input because it has no past years. Players without a current market value are not listed.
* **Refreshing:** `python scripts/build_growth_data.py` (once a year; results in `data/growth_report.json`).

## 🎯 Role-Based Scoring

FBref gives only four broad positions (`GK`, `DF`, `MF`, `FW`). With that split a full-back is compared with centre-backs and a winger with central midfielders: more than 125 wingers and 60 full-backs are labelled `MF` by FBref. OptiScout uses the Transfermarkt sub-position to score each player within a **role group** and gives every role its own weights:

| Role | Defence | Team Impact | Creativity | Attack | Discipline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Goalkeeper (GK) | — (goalkeeping 0.85) | 0.10 | — | — | 0.05 |
| Centre-Back (CB) | 0.40 | 0.30 | 0.05 | 0.10 | 0.15 |
| Full-Back (FB) | 0.30 | 0.20 | 0.30 | 0.05 | 0.15 |
| Defensive Midfielder (DM) | 0.35 | 0.25 | 0.20 | 0.05 | 0.15 |
| Central Midfielder (CM) | 0.25 | 0.20 | 0.30 | 0.20 | 0.05 |
| Attacking Midfielder (AM) | — | 0.20 | 0.35 | 0.40 | 0.05 |
| Winger (W) | — | 0.20 | 0.30 | 0.45 | 0.05 |
| Striker (ST) | — | 0.20 | 0.10 | 0.65 | 0.05 |

**Sub-scores:** Attack = non-penalty goals+assists (30%), non-penalty xG (25%), non-penalty goals (15%), touches in the box (15%), shots on target (10%), goals per shot (5%). Creativity = assists (30%), xA (20%), chances created (15%), line-breaking passes (15%), fouls drawn (12.5%), final-third passes (10%), possession lost (10%, lower is better), crosses (7.5%); the total is 120%, so it is divided by 1.2. The weight of a missing metric is spread over the others. Non-penalty xG = xG − 0.79 × penalties taken (0.999 correlation with the real value in the Süper Lig). For full-backs crosses weigh 30%, because crossing is a meaningful sign of creativity only for them. Defence = total defensive actions (30%), tackles won (15%), interceptions (15%), recoveries (20%), high recoveries (20%), duels won (15%), aerials (10%); the total is 125%, so it is divided by 1.25.

**Team impact** is computed from the team's results while the player is on the pitch: goal difference per 90 (53%) and goals conceded while on the pitch (47%, lower is better). Counting tackles and interceptions cannot capture a centre-back's worth; not conceding while he plays is a much stronger signal. **On-Off** (the difference between being on and off the pitch) was removed in December 2026: its value in one period did not predict later matches at all (1,194 players, correlation 0.01), and the backtest improved without it. Team impact is strongly linked to team strength (0.76 for goalkeepers), so players of strong teams may look better than they are.

**Possession adjustment (PAdj):** players of teams that keep the ball (Arsenal, PSG, Manchester City) have less defending to do, and raw tackle and interception counts unfairly make them look weak. As the data has no possession figure, the team's total defensive actions per 90 are used as a proxy: each player's defensive actions are scaled by `league average / team value` (between 0.7 and 1.4). Arsenal gets about 1.27 and Crystal Palace about 0.75.

**Percentile + z-score:** every metric score is an equal mix of a percentile and a scaled z-score. With percentiles alone, 15 goals and 4 goals could both be "99th percentile" and the gap would be lost. The z-score keeps the distance from the average (cut at ±3 standard deviations to limit extremes). Scores therefore do not use the full 0–100 range; the best players in a role are usually between 75 and 85.

Goalkeepers are scored mainly on goals prevented (45%) and save percentage (35%), with clean sheets and goals conceded per 90 at 10% each. The weights were chosen with goalkeepers from 22 leagues in 2021-2026 (2,311 goalkeeper seasons): saves per 90 was dropped because it does not repeat at all when a goalkeeper changes teams (correlation −0.04), and goals conceded and clean sheets mostly describe the defence. Save percentage and goals prevented are measured against the goalkeeper's own league average. League strength is applied to saves with an exponent of 0.25, less than for outfield players (measured 0.16 for 112 goalkeepers who changed leagues; 95% interval −0.02 to 0.34). Single-season goalkeeping data is still very noisy: its correlation with the next season is about 0.1-0.2.

Players without a known sub-position, and role groups with fewer than 20 players, are scored within FBref's broad group; the `Score_Group` column shows which group was used. The similarity engine uses the same role groups. On the search page, **side** and **preferred foot** can be set to "prefer the same" (default; a candidate on the other side drops 15% in the ranking), "only the same" or "does not matter"; the similarity score itself does not change. A player's row at a club he has left is not suggested.

---

## 🎭 Play Style (Tactical Role)

The OptiScout score says **how good** a player is; play style says **what kind of player** he is. It is not part of the score, similarity or value model (`tactical_role.py`).

| Role | Styles |
| :--- | :--- |
| Centre-Back | Ball-playing centre-back, Box-defending centre-back, Front-foot centre-back |
| Full-Back | Attacking full-back, Build-up full-back, Defensive full-back |
| Defensive Midfielder | Deep-lying playmaker, Ball-winning defensive midfielder, Anchor, Advancing defensive midfielder |
| Central Midfielder | Playmaker, Ball winner, Box crasher, Creative midfielder |
| Attacking Midfielder | Classic number 10, Shadow striker, Dribbling number 10, Pressing number 10 |
| Winger | Touchline winger, Goalscoring winger, Playmaking winger, One-on-one winger, Hard-working winger |
| Striker | Target man, Poacher, Deep-lying forward, Mobile forward, Pressing forward |

* **Calculation:** each style is the weighted average of the metrics that describe it (z-scores against players in the same league and role). The player's own average is subtracted, so what shows is what he does more of than others, not simply that he does everything well. Half of the team average is removed from passing metrics.
* **Label:** two styles with close scores are shown together ("Poacher / Deep-lying forward"). If none stands out, the player is an "All-rounder". It needs at least 600 minutes and FotMob/Sofascore data, and goalkeepers have none.
* **Does it last?** Comparing 2025-26 with 2026-27 (2,623 players, 22 leagues), the same player gets the same label the next season 48-64% of the time depending on the role; chance would give 20-33%. For clear labels it is 54-72%, and for players who changed clubs 44-58%.
* **Where?** As a chart on the profile, a filter in Player Discovery, and a column and a "same play style only" option in Similar Players.

## ⚖️ Current Form or Lasting Quality? (Decision Score)

The first 10 matches of a season are noisy: an elite centre-back can look ordinary after a few bad games. Market value, on the other hand, reflects performance and reputation built over years. The **decision score** used for squads and transfers mixes both:

$$\text{Decision Score} = w \cdot \text{OptiScout (form)} + (1 - w) \cdot \text{Lasting Quality}$$

Lasting quality is the percentile rank of the player's market value within his role. The weight $w$ is set in the sidebar (70% by default): 100% trusts this season's data only, and lower values also count reputation. Player rankings and the opportunity model use form only.

**Coach's trust.** Statistics cannot see training, tactical fit or form after an injury. The coach can, and shows it through playing time. The player's share of the available club minutes (FBref Min%) is therefore added:

$$\text{Decision Score} = (1 - h) \cdot \big[w \cdot \text{Form} + (1 - w) \cdot \text{Lasting Quality}\big] + h \cdot \text{Share of Minutes}$$

$h$ is set in the sidebar (20% by default, 50% at most). At Galatasaray, for example, the gap between Yunus Akgün (83% of minutes) and Leroy Sané (46%) grows, so the XI and the transfer plan move closer to the coach's real choices.

---

## 📉 Small-Sample Correction (Bayesian Shrinkage)

Three goals in 300 minutes early in the season turn into a very high per-90 rate. To reduce this noise, every rate used in scoring and similarity is pulled towards the average of the player's role group:

$$\text{rate}_{adj} = \frac{\text{count} + \mu_{\text{role}} \cdot k}{\text{denominator} + k}$$

For per-90 metrics $k = 450$ minutes (5 matches of virtual data). Regular starters are barely affected. The `*_p90` values in the tables are raw values.

**Confidence correction.** Shrinkage fixes single rates, but a player who shines in every metric over a few matches can still top the percentile ranking. The final score is therefore also pulled, by minutes, towards the **average of the player's own league** ($T$; about 50 in the Big-5, 39 in the Süper Lig):

$$\text{OptiScout} = T + (\text{raw score} - T) \cdot \sqrt{\min(1,\ \text{minutes} / 900)}$$

The score does not change after 900 minutes (about 10 full matches). If nobody has reached 900 minutes early in the season, the threshold is 60% of the most-used player's minutes. Example: a Big-5 forward with 4 goals and 3 assists in 336 minutes has a raw score of 79 and an OptiScout score of 68. The raw score is in `OptiScout_Raw` and the confidence percentage in `Score_Confidence`.

Until January 2027 everyone was pulled towards 50, which in weaker leagues lifted low-minute players above team-mates who played regularly. When scores up to November 2026 were used to predict later matches (1,146 observations under 900 minutes, 8 leagues), the correlation was 0.407 with 50 and 0.440 with the league average (90% interval of the difference +0.026 to +0.040). Pulling towards the player's level last season was also tried, but it added only 0.001 and was not used.

---

## 🌍 Extra Leagues and the League Strength Factor

There are 17 leagues besides the Big-5. Each comes from FBref's player tables and is converted to the main format with `scripts/add_league.py`. The first four are built in; the others are **recognised automatically** from saved pages with `update_leagues.py --html-dir` and recorded in `data/extra_leagues.json`.

**The factors are measured, not assumed** (`scripts/calibrate_leagues.py` → `data/league_strength.json`; table in `data/league_strength.en.md` and on the Methodology page). Three sources are combined, weighted by their uncertainty:

1. **Player estimate:** how much a player's goals+assists and shots changed across 3,068 league changes among 22 leagues since 2020-21. Regression to the mean, age, position and the effect of changing teams are learned from players who stayed and separated out; the goal environment of a league (many goals in the Bundesliga, few in Argentina) does not count as strength.
2. **Club estimate:** the attacking and defensive strength of clubs from match results (transfermarkt-datasets, CC0), with leagues linked through European cup matches. Not available for non-UEFA leagues and the Championship.
3. **Old assumption** (`ASSUMED_LEAGUE_STRENGTH`): with a low weight, to protect leagues with little data from extremes.

| League | Factor ($f$) | League | Factor ($f$) |
| :--- | :---: | :--- | :---: |
| Brasileirão | 0.84 | MLS | 0.75 |
| Primeira Liga | 0.83 | Poland | 0.74 |
| Argentina | 0.82 | Austria, Switzerland | 0.73 |
| Belgium, Denmark | 0.81 | Scotland | 0.68 |
| Süper Lig, Eredivisie | 0.80 | Croatia | 0.67 |
| Championship | 0.79 | Czechia | 0.65 |
| Greece | 0.77 | Serbia | 0.56 |

**Validation:** the factors were computed from transfers before 2025 only and tested on later league changes. Without any factor, players who move to the Big-5 produce 22% less than expected; with the measured factors the actual / expected ratio is 1.01 for goals+assists (1.04 with the old assumptions) and 1.07 for shots (1.11). The improvement over the old assumptions shows in both measures but is small and statistically borderline (t = 2.1 and 1.6).

The factors can be changed in the sidebar.

```bash
# in each league folder: stats.csv keepers.csv shooting.csv playingtime.csv misc.csv
python scripts/add_league.py --src data/eredivisie --comp "nl Eredivisie" --out data/leagues/eredivisie-2026_2027.csv
python scripts/build_market_values.py   # refreshes the Transfermarkt matching for all leagues
```

Every file in `data/leagues/` is loaded automatically and appears in the sidebar with its own factor. A new league without a defined factor gets a cautious 0.75.

**The problem:** scores rank players from all leagues together. Without a correction, a striker who scores once per 90 minutes in the Süper Lig gets the same score as one who does it in the Premier League. In an uncorrected trial the Süper Lig had the most players in the top 100 (23, against 10 for the Premier League).

**The solution, in two steps:**

1. **League factor ($f$):** the output metrics of an extra league are scaled before ranking. Metrics where higher is better (goals, assists, shots, tackles, plus/minus) are multiplied by $f$, and goals conceded are divided by $f$. The goalkeeper's rate of conceding is corrected more gently: $(100 - \text{save}\%) / f^{0.25}$.
2. **Reference pool:** percentiles, z-scores, the small-sample prior and the reputation score are computed from the distribution of Big-5 players only, and players from extra leagues are placed on that distribution. Adding a league or changing a factor therefore **never changes the scores of Big-5 players**; tests guarantee this.

With the measured factors, 86 of the top 100 players come from the Big-5, 5 from the Süper Lig and 5 from Brazil (December 2026).

**Gaps within the Big-5 (gentle factor).** The Big-5 leagues also get small factors among themselves: Premier League 1.00, La Liga and Bundesliga 0.98, Serie A and Ligue 1 0.97. The gaps are deliberately limited to 2-3%, because a league factor measures the *average* strength of opponents, not of the team itself: PSG and the bottom team of Ligue 1 get the same discount, and Champions League performance is not in the FBref data. A harsher factor (e.g. 0.92 for Ligue 1) would unfairly pull down PSG's elite players. Extra-league factors are defined relative to the Big-5 *average*.

With the default values, Premier League players gain 1.2 points on average (Haaland 73.4 → 74.4), and Serie A and Ligue 1 players lose 0.6 (Dembélé 61.7 → 61.0); La Liga, the Bundesliga and the extra leagues stay the same on average.

---

## 🔄 Updating the Data

The data is updated in two ways during the season. The last update dates (separately for each extra league) are kept in `data/data_versions.json` and shown in the sidebar.

| Data | Source | How | How often |
|---|---|---|---|
| Big-5 statistics | Kaggle `hubertsidorowicz/football-players-stats-2026-2027` | GitHub Actions (`update-data.yml`) | Every Monday, automatic |
| Market value, contract, position | Kaggle `davidcariboo/player-scores` (Transfermarkt) | GitHub Actions (`update-data.yml`) | Tried every Monday; the source has been frozen since 6 July 2026 |
| Extra leagues | FBref | `python scripts/update_leagues.py` on a local machine | On demand |

**Automatic job (Big-5 + Transfermarkt + FotMob):** `scripts/update_data.py` downloads the datasets, rebuilds `players_data_light` with the same columns as the file in the repo, matches market values again and runs the tests. The result is committed only if the data changed and the tests pass. If a new file looks broken (missing columns, over 20% fewer players), nothing is written. The data date is the day the source published the file on Kaggle, not the download day. The job warns if a source has not been refreshed for more than 45 days. It needs two secrets from a Kaggle API key in the repo settings (`KAGGLE_USERNAME` and `KAGGLE_KEY`) and can also be started from *Actions → update-data → Run workflow*.

**Extra leagues (local):** FBref blocks automated requests, so extra leagues are collected on your own computer in a real browser window. If a verification appears, the user completes it in the window; the script waits a few seconds between pages, downloads 5 tables per league and joins them with `add_league.py`. If one of a league's tables is missing, that league is not changed at all.

```bash
pip install -r requirements-update.txt
python -m playwright install chromium   # once
python scripts/update_leagues.py        # or --league super_lig
python -m pytest -q
```

Alternative: open the pages in your own browser, save them to one folder and run `python scripts/update_leagues.py --html-dir <folder>`. Both **Ctrl+U** then **Ctrl+S** (`.html`) and **Ctrl+S → "Webpage, single file"** (`.mhtml`) work. The script recognises which page belongs to which league and table; file names do not matter.

**Form history (`data/history/`).** Data files are overwritten on each update, so a small snapshot of player scores (`<data date>.csv.gz`, about 110 KB) is kept after every update. Snapshots use fixed settings (at least 90 minutes, default league factors) and FBref metrics only, so that scores on different dates can be compared. They feed the "form risers and fallers" list and the player form charts. **When the scoring method changes**, the history is rebuilt with today's code (`python scripts/snapshot.py --rebuild`); otherwise a change of method would look like a change of form. `tests/test_history.py` checks this.

---

## ⚔️ Head to Head (Compare page)

Compares two teams or two players and downloads the result as a PNG card (1080×1350) to share on social media.

- **Team vs team:** the best XI each team can build from its own squad is found with MILP (`SquadOptimizer.club_xi`, the same model as the starting XI of the transfer plan). Players in the same position are paired (with two centre-backs, best against best), and the one with the higher role-adjusted decision score wins the matchup. Summary: matchups won, average score gap and the position with the biggest gap.
- **Player vs player:** OptiScout and decision scores, sub-scores that suit the role and the role's basic statistics (for goalkeepers, for instance, save percentage and goals conceded per match; the lower value wins where lower is better). If the form history has two or more points, scores over time are drawn too. For players in different roles, each score is the rank within the player's own role.

The cards use the [Inter](https://rsms.me/inter/) typeface (`assets/fonts/`, SIL Open Font License 1.1, license text in `assets/fonts/LICENSE-Inter.txt`). Card logic and drawing are in `headtohead.py`.

---

## 🩺 Data Quality Report

`scripts/data_quality.py` runs after every data update (and can be run by hand) and writes `data/quality_report.md`:

* Player records, clubs and market value / sub-position / FotMob / Sofascore match rates per league
* Players who changed clubs during the season or have left their club according to the current Transfermarkt squad
* New and lost matches and unusual value changes since the last update (>60% and ≥ €10M)
* Source ages (how many days since each source was updated)

There is a warning if a league's match rate falls by more than 10 points, its player records drop by more than 20%, a league disappears or a source is older than 45 days (a yellow warning in GitHub Actions and the "🩺 Data quality" box in the sidebar). The report does not stop the update.

---

## ⚠️ Known Limitations

* **xG/xA coverage:** FBref no longer publishes advanced Opta metrics; xG and xA come from FotMob. They are not available in Croatia, Czechia and Serbia, so scores there rest on basic statistics such as goals, assists and shots.
* **Fee and impact assumptions:** team impact metrics are also affected by overall team strength. The possession adjustment uses a proxy instead of real possession. The key-player threshold (65%), the status multipliers (×1.4 / ×0.75) and the 15% and 60% contract rates are assumptions based on industry practice. Contract dates belong to the date of the Transfermarkt data and do not include later extensions. Contracts that appear to have ended before the data date count as outdated and the full fee applies.
* **Value model:** past-season data exists for only about 14 European leagues; injury history and national team matches outside tournaments are missing. The median error is 42%. The opportunity list is a first filter.
* **Transfer plan assumptions:** wages are not in the model. For sales the model looks only at the strength of the XI and ignores squad depth and the player's asset value, so the number of sales should be kept low. The club's squad is exempt from the minutes filter: every current player with at least 90 minutes can enter the current XI, while transfer candidates must pass the filter. Players who have not played at all or are injured do not appear in the squad.
* **Non-penalty, per-minute output:** scores reward non-penalty output per 90 minutes, not total goals. A star who plays a lot and scores penalties can therefore rank behind a player who plays less and scores at a higher rate.
* **Role data:** roles rest on a single "main" Transfermarkt sub-position; players who cover several roles are scored in their main one only (the MILP can place them in others with the fit factor). Role weights are assumptions based on expert judgement.
* **Team and league context:** defensive actions are affected by possession and goalkeeper metrics by the team's defence. Gaps within the Big-5 are reflected only with a gentle factor (2-3%). Each league has a single factor, which is the same for every metric and role except goalkeepers.
* **Market value date:** the Kaggle copy of Transfermarkt has been frozen since 6 July 2026; current values are collected by hand, league by league, and their dates are in the sidebar. Transfermarkt itself revises values only a few times a year, and a market value is an estimate, not a real fee.
* **Player identity:** the data has no unique player id; identity is `name + birth year`. Different players with both in common (e.g. two players called "Vitinha") are separated by their Transfermarkt number, if it is known. Players without an age or birth year are left out. A player who changed clubs mid-season has one row per club; only the current club row (`Is_Current_Club`) counts for squad value, the current XI and transfer candidates.

---

## 🗂️ Application Structure

The app has several pages; each one is computed only when it is opened.

| Section | Page | File |
| :--- | :--- | :--- |
| General | 🏠 Home (summary, quick search, players in form, opportunities, young players) | `views/home.py` |
| Player | 🔎 Player Discovery (ranking, four quadrants, form) | `views/discover.py` |
| Player | 👤 Player Profile (radar, strengths and weaknesses, similar players, PDF/PNG scout report) | `views/profile.py` |
| Player | 🔁 Similar Players (replacements, young talent) | `views/similar.py` |
| Player | 🌱 Young Talents (rank within the age group, form trend, share of minutes) | `views/young.py` |
| Player | ⚔️ Compare (team vs team, player vs player, PNG card) | `views/compare.py` |
| Player | 💎 Market Opportunities (value models) | `views/opportunities.py` |
| Squad | ⭐ Best XI (MILP, budget curve) | `views/best_xi.py` |
| Squad | 📋 Transfer Planner (gap analysis, signings and sales) | `views/transfers.py` |
| Personal | ⭐ My Watchlist (notes, tags, JSON/CSV export and import) | `views/watchlist_page.py` |
| Info | ℹ️ Methodology (the method sections of this README) | `views/methodology.py` |

* `app.py` holds the page settings, sidebar and page menu; `ui/common.py` holds the shared parts (cached calculations, tables, pitch drawing, chart helpers). Pages receive the sidebar settings through `ui.page_setup()`, and the calculation modules do not depend on the interface.
* **Languages** (`i18n.py`, `locales/en.json`): the interface, tables, charts, scout report and cards are available in Turkish and English. Texts are written in Turkish in the code and shown with `T(...)`. `?lang=en` opens the app in English. `tests/test_i18n.py` catches missing translations.
* **Scout report** (`scout_report.py`): a one-page A4 report (PDF and PNG) from the profile page, drawn with Pillow.
* **Young Talent Index** (`talent.py`) = 0.6 × percentile in the age group + 0.2 × form trend + 0.2 × share of minutes. It sums up the present and is not a forecast of potential.
* **Alternative transfer plans** (`SquadOptimizer.alternative_plans`): Plan B is solved again with the same budget and constraints but without Plan A's signings; Plan C without the names in A and B. A suggestion added to "Players I do not want" is no longer a candidate, and the plan is recomputed.
* **Budget-improvement curve** (`SquadOptimizer.transfer_frontier`): the plan is solved at 0, ¼, ½, 1, 1½ and 2 times the budget. A point is inefficient if a cheaper plan is at least as good (Pareto).
* **Watchlist** (`watchlist.py`): kept in the browser session, as Streamlit Cloud has no permanent storage; it can be downloaded as JSON and loaded again.
* **Memory:** Streamlit Community Cloud closes apps above about 1 GB. Large tables are cached as a single copy and given to pages with `ui.memory.share()`; free memory is returned to the system after each run (`ui/memory.py`).

---

## 🚀 Installation and Running

```bash
# 1. Clone the repo
git clone https://github.com/turkensar/optiscout-football-dss.git
cd optiscout-football-dss

# 2. Install the dependencies
pip install -r requirements.txt

# 3. Start the Streamlit interface
python -m streamlit run app.py
```

### Tests

```bash
pip install pytest
python -m pytest -q
```
