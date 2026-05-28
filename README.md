# Projecting Fantasy Football Points

A data science project that uses machine learning to project NFL player fantasy football performance (PPR scoring) for the upcoming season.

**Authors:** Brett Cerenzio, Prasad Patil, and Dylan Stafeil  
**Course:** IST 718 — Big Data Analytics

---

## Overview

Fantasy football managers rely on projected points to make roster decisions. This project investigates whether those projections can be improved using historical performance data, player age, and positional stats. We explore year-to-year consistency by position, build gradient boosting models to forecast season-level PPR fantasy points, and generate 2026 projections for QB, RB, WR, and TE.

---

## Data

- **Source:** [Sleeper API](https://docs.sleeper.com/)
- **Coverage:** Player-week observations from the 2018–2025 NFL seasons
- **Raw size:** ~79,000 rows (all players); ~6,250 rows after filtering
- **Positions:** QB, RB, WR, TE
- **Key fields:**
  - Player info: `player_id`, `full_name`, `team`, `position`, `age`
  - Weekly stats: passing yards/TDs, rushing yards/TDs, receiving yards/TDs, receptions, kicking, defensive stats
  - Fantasy scoring: `pts_ppr`, `proj_pts_ppr`
  - Season and week indicators

### Data Cleaning Steps

1. Removed non-PPR scoring format columns (standard, half-PPR)
2. Merged Sleeper player metadata to obtain player ages
3. Filtered to skill positions: QB, RB, WR, TE
4. Aggregated weekly rows to season-level totals
5. Added `games_played` to track availability

---

## Infrastructure

Data was stored and queried using **PySpark**:

- Each row represents one player-season
- Built a `fantasy_football` PySpark database
- Stored as a **season-partitioned Parquet table** for efficient querying

---

## Analysis

### Year-to-Year Correlations

We computed lagged correlation matrices for each position to assess how predictable each stat category is from one season to the next:

| Position | pts_ppr → pts_ppr (lag) |
|----------|------------------------|
| QB       | 0.63                   |
| RB       | 0.66                   |
| WR       | 0.69                   |
| TE       | 0.65                   |

WRs and TEs showed the most stable receiving production year-over-year. QBs had moderate consistency, partly driven by the high variance of rushing contribution.

---

## Modeling

### Global Gradient Boosting Model

A single GBT model trained across all positions using:
- Previous season PPR points (`pts_ppr`)
- Player age
- Traditional football metrics (passing yards/TDs, rush yards/TDs, receptions, receiving yards/TDs)
- Position index

**Performance:**

| Metric    | Value  |
|-----------|--------|
| RMSE      | 62.6   |
| MAE       | 36.8   |
| R²        | 48.9%  |

**Top Features (by importance):**
1. `pts_ppr` (prior season PPR points) — by far the most important
2. `age`
3. `rush_yd`
4. `rec` / `rec_yd`
5. `position_idx`

### Position-Specific Models

Separate GBT models were trained per position to capture position-specific patterns:

| Position | RMSE    |
|----------|---------|
| QB       | 89.36   |
| RB       | 67.09   |
| WR       | 53.52   |
| TE       | 39.98   |

TEs were the most predictable; QBs had the highest variance, largely due to the bimodal distribution of starter vs. non-starter output.

---

## 2026 Projections (Top 10 by Position)

### QBs
| Player           | Age | 2025 PPR | 2026 Projected |
|------------------|-----|----------|----------------|
| Jaxson Dart      | 22  | 246.6    | 362.5          |
| Jared Goff       | 31  | 305.1    | 358.8          |
| Jordan Love      | 27  | 241.1    | 288.6          |
| Matthew Stafford | 37  | 358.4    | 272.6          |
| Drake Maye       | 23  | 360.0    | 270.9          |

### RBs
| Player              | Age | 2025 PPR | 2026 Projected |
|---------------------|-----|----------|----------------|
| Breece Hall         | 24  | 207.7    | 270.4          |
| Jonathan Taylor     | 26  | 362.3    | 245.3          |
| De'Von Achane       | 24  | 322.8    | 230.9          |
| James Cook          | 26  | 302.2    | 225.3          |
| Jahmyr Gibbs        | 23  | 366.9    | 213.0          |

### WRs
| Player              | Age | 2025 PPR | 2026 Projected |
|---------------------|-----|----------|----------------|
| Amon-Ra St. Brown   | 26  | 324.0    | 263.3          |
| Ja'Marr Chase       | 25  | 313.6    | 253.8          |
| Jaxon Smith-Njigba  | 23  | 359.9    | 252.2          |
| Puka Nacua          | 24  | 375.0    | 237.5          |
| Tetairoa McMillan   | 22  | 211.4    | 231.6          |

### TEs
| Player        | Age | 2025 PPR | 2026 Projected |
|---------------|-----|----------|----------------|
| Trey McBride  | 26  | 315.9    | 241.2          |
| Travis Kelce  | 36  | 193.2    | 228.5          |
| Kyle Pitts    | 25  | 210.8    | 188.7          |
| George Kittle | 32  | 161.5    | 128.8          |
| Brock Bowers  | 23  | 176.2    | 128.4          |

---

## Repository Structure

```
.
├── IST_718_Final_Presentation.pdf    # Slide deck
├── IST_718_Final_Project_Notebook.ipynb  # Full analysis notebook
├── README.md
└── LICENSE
```

---

## Future Work

- Experiment with **XGBoost** and other model architectures
- Filter out players with 0 or negative fantasy points to reduce noise
- Split data by games played in the prior season to handle injury-affected years
- Incorporate **injury history** (e.g., use 2-season-ago stats for players who missed significant time)
- Add **rate and usage stats** (targets/game, snap share, carry rate) on top of raw season totals

---

## Requirements

The notebook uses the following main libraries:

- `pyspark`
- `pandas`
- `scikit-learn`
- `matplotlib` / `seaborn`
- `requests` (Sleeper API calls)

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
