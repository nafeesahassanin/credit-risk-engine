# Predictive Credit Risk Engine

This project builds a quantitative credit risk model from scratch 
using real financial statement data for five manufacturing companies. 
It implements the Altman Z-Score model, extends it with additional 
financial metrics, converts outputs to distress scores using a 
logistic transformation, runs Monte Carlo macro stress simulations, 
and visualizes findings through a complete visualization suite. 

---

## Why Manufacturing Companies?

The Altman Z-Score was developed and validated specifically on 
manufacturing firms. Using Boeing (BA), Ford (F), General Electric 
(GE), 3M (MMM), and Caterpillar (CAT) means the model is being used on the 
kind of firm it was designed for.

These five companies also span a genuine spectrum of financial health, 
from Ford deep in distress territory to 3M and Caterpillar firmly in the 
safe zone, which makes the comparisons analytically interesting rather 
than five similar companies producing similar results.

---

## Architecture
data_ingestion.py pulls financial statements from Yahoo Finance,
stores in SQLite database across 4 tables
altman_zscore.py calculates five-ratio Altman Z-Score per
company per year, classifies Safe/Grey/Distress
scoring_model.py extends Altman with profitability, liquidity,
and efficiency metrics, converts to 0-100 composite score and distress score
stress_simulator.py runs 10,000 Monte Carlo simulations per
company per scenario under three macro stress environments
visualizations.py generates five charts saved to charts/ folder
main.py runs the complete pipeline end to end with one command: python main.py

---

## How to Run

1. Clone the repository
2. Install dependencies:
pip install -r requirements.txt
3. Run the full pipeline:
python main.py
4. Charts save automatically to the charts/ folder
5. Database saves to database/credit_risk.db
   
---

## Visualizations

### Altman Z-Score Timeline (2022-2025)
![Z-Score Timeline](charts/1_zscore_timeline.png)

### Distress Score Heatmap
![Distress Heatmap](charts/2_distress_heatmap.png)

### Composite Score Radar Chart
![Radar Chart](charts/3_radar_chart.png)

### Baseline vs Stressed Z-Scores
![Stress Comparison](charts/4_stress_comparison.png)

### Monte Carlo Distributions — Recession Scenario
![Monte Carlo Distributions](charts/5_monte_carlo_distributions.png)

---

## The Four Methods

### 1. Altman Z-Score (1968)

Calculates five financial ratios and combines them using
Edward Altman's original coefficients:
Z = 1.2(X1) + 1.4(X2) + 3.3(X3) + 0.6(X4) + 1.0(X5)

X1 = Working Capital / Total Assets        (liquidity)
X2 = Retained Earnings / Total Assets      (accumulated profitability)
X3 = EBIT / Total Assets                   (operating efficiency)
X4 = Market Cap / Total Liabilities        (leverage)
X5 = Revenue / Total Assets                (asset efficiency)

Z > 2.99  →  Safe Zone
1.81-2.99 →  Grey Zone
Z < 1.81  →  Distress Zone

### 2. Extended Composite Scoring

Normalizes the Z-Score alongside three additional metric
categories to a 0-100 scale using min-max normalization,
then combines them using weighted averaging:
Altman Z-Score:    40% weight
Profitability:     25% weight  (net profit margin, ROA)
Liquidity:         20% weight  (current ratio, FCF margin)
Efficiency:        15% weight  (asset turnover, debt-to-equity)

### 3. Distress Score — Logistic Transformation

Converts the composite health score to a distress score
(not a calibrated probability) using a logistic function:
Distress score = 1 / (1 + e^(0.1 × (score - 50))) × 100
This produces a smooth S-curve where high composite scores
map to low distress scores and vice versa.

### 4. Monte Carlo Stress Simulation

For each of three macro scenarios, draws 10,000 random shock
values from normal distributions.
30% of operating costs are held fixed. Shocks to revenue, costs, assets
and equity value are correlated. Losses and write-downs reduce retained
earnings.
The scenario sizes are
assumptions set by judgment. The model applies them to each company's financial
metrics, and recalculates the Altman Z-Score for each
simulation. Reports the median (P50), severe (P5), and
extreme tail (P1) outcomes.

Recession:      -20% revenue, +10% costs, -10% assets, -30% equity value
Rate Shock:     -5% revenue,  +15% costs, -5% assets, -20% equity value
Sector Crisis:  -30% revenue, +5% costs,  -15% assets, -40% equity value

---

### Methodology Notes
- All metrics are scaled across all companies and years together, so adding
  data can change earlier scores.
- Higher is better for every metric except debt-to-equity. Zero or negative
  equity receives the worst leverage score.
- The efficiency score also includes leverage (60% asset turnover, 40%
  debt-to-equity).
- In the stress test, sales and EBIT are divided by starting total assets so
  that write-downs cannot raise the Z-Score. Balance sheet ratios use
  stressed assets.

---

## Tests

    python -m unittest discover tests -v

The tests cover metric direction, edge cases, the Z-Score formula, stress
shocks and the weight sensitivity function. They check that the code behaves
as intended, not that the model predicts defaults.

---

## Results

### Latest Year (2025)

| Company | Z-Score | Zone | Composite | Distress score |
|---|---|---|---|---|
| Ford | 0.790 | Distress | 30.1 | 88.0 |
| Boeing | 1.391 | Distress | 32.8 | 84.8 |
| GE | 3.485 | Safe | 65.2 | 17.9 |
| Caterpillar | 4.229 | Safe | 82.8 | 3.6 |
| 3M | 4.493 | Safe | 87.0 | 2.4 |

### Stress Test (average change in median Z-Score across 3 scenarios)

| Company | Average change |
|---|---|
| Caterpillar | -1.30 |
| 3M | -1.07 |
| GE | -0.97 |
| Ford | -0.90 |
| Boeing | -0.86 |

### Normalization Sensitivity
Latest-year rankings were compared under min-max, percentile rank,
winsorized min-max, z-score and median/IQR scaling. Rank correlation with
min-max was 0.9 to 1.0. The only changes were swaps between neighbors
(3M and Caterpillar, Boeing and Ford). Run `python normalization_test.py`.

### Weight Sensitivity
Varying each composite weight by up to 50% (then rescaling) left the
top three unchanged. Ford and Boeing swapped places in about 18% of
trials. Run it with `python sensitivity.py`.

---

## Key Findings

1. **Ford and Boeing are in the distress zone** in every year from 2022 to 2025. For Ford, the Altman model may fit poorly because of its finance arm.
2. **GE moved from Grey (2022-2023) to Safe (2024-2025)**, a period that included its spin-offs.
3. **3M's score deteriorated sharply in 2023** (distress score 83.8) and recovered by 2025.
4. **Caterpillar has the largest average Z-Score decline under stress**, but Ford and Boeing remain the weakest in absolute terms.

---

## SQL and Data Pipeline

Financial statement data is stored in a normalized SQLite
database across four tables — income_statement, balance_sheet,
cash_flow, and market_data. Z-Score and scoring results are
stored back into the database after calculation so downstream
modules can query them without recalculating.

Key SQL techniques used throughout:

- Multi-table JOINs to combine financial statement data
- CASE WHEN for safe division-by-zero handling
- INSERT OR REPLACE for idempotent data loading

---

## Limitations

- The sample is five companies, so rankings and correlations are descriptive.
  The model has not been validated against actual default outcomes.
- The composite score partly double counts: the Z-Score already includes
  liquidity, profitability and efficiency ratios.
- The Altman Z-Score was calibrated on US manufacturing firms
  from the 1960s. Ford's persistent distress classification
  reflects a known limitation of the model for
  capital-intensive automotive manufacturing rather than
  necessarily indicating imminent bankruptcy risk
- Market cap (X4) uses current rather than historical values,
  introducing some look-ahead bias in historical year
  calculations
- Stress shocks are assumed normally distributed, which may understate
  extreme events
- Shock sizes, correlations and the fixed-cost share are set by judgment
- Years with negative equity (Boeing 2022-2024) are given the
  highest debt-to-equity in the sample
- The logistic transformation weights and composite score
  weights are set by judgment rather than statistical
  calibration against known distress outcomes

---

## What I Would Build Next

- Calibrate the logistic transformation against a historical
  dataset of actual corporate distress events to validate
  the distress score outputs
- Add Conditional Z-Score analysis — what financial metric
  improvements would move Boeing from Distress to Grey Zone?
- Extend to a multi-sector comparison using sector-adjusted
  versions of the Altman model
- Build an automated monitoring system that pulls updated
  quarterly data and flags companies whose Z-Score trend
  is deteriorating

---

## Tools Used

- Python 3.14
- yfinance — real financial statement data from Yahoo Finance
- pandas — data manipulation and SQL results handling
- NumPy — Monte Carlo simulation and array operations
- matplotlib — all five visualizations
- SQLite — normalized database storage and retrieval
- Git and GitHub — version control and project hosting
