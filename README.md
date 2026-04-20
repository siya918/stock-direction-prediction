# stock-direction-prediction
Binary classification study predicting daily stock price direction using  Logistic Regression and XGBoost — featuring walk-forward validation,  coefficient stability analysis, and Monte Carlo permutation importance  for rigorous feature selection.
## Project Overview
A binary classification study predicting whether a stock's daily closing 
price will be higher or lower the following trading day. The project 
follows a rigorous eight-stage evidence-driven progression — from raw 
Open High Low Close Volume (OHLCV) data through to a statistically 
validated non-linear model — with every modelling decision justified by 
the output of the previous stage.

---

## Motivation
Predicting financial market direction is one of the most studied and 
difficult problems in quantitative finance. Rather than chasing the 
highest possible accuracy number, this project prioritises methodological 
rigour — using proper time series validation, statistical feature testing, 
and honest interpretation of results including failures. The goal is to 
demonstrate a principled data science workflow on a genuinely hard problem.

---

## Dataset
- Daily Open High Low Close Volume (OHLCV) stock data
- 1231 observations spanning from March 2012
- Target variable: 1 if next day Close > today's Close, 0 otherwise
- Class distribution: 52.9% Up, 47.1% Down

---

## Project Progression

### Stage 1a — Raw Open High Low Close Volume Logistic Regression
Logistic regression on the five raw variables with no feature engineering. 
Establishes the true performance floor. Result: mean accuracy of 0.4888 — 
below the dummy classifier baseline of 0.5229, confirming that raw price 
levels carry no usable linear signal due to severe multicollinearity 
between Open, High, Low, and Close.

### Stage 1b — Raw Close Only Logistic Regression
Isolates Close as the most stable raw feature to test whether 
multicollinearity alone caused Stage 1a's failure. Result: mean accuracy 
dropped further to 0.4820, confirming the problem is not multicollinearity 
but that raw price levels contain no directional information regardless 
of how many variables are used.

### Stage 2 — Feature Engineering
Constructs 23 technical indicators from raw data across five categories — 
momentum (Relative Strength Index, Moving Average Convergence Divergence), 
volatility (rolling standard deviations, Bollinger Bands), trend structure 
(Moving Average ratios and crossovers), volume (Volume ratio, Volume 
change), and market regime (trend and volatility regime flags). All 
features are built using only past data to prevent future information 
leakage.

### Stage 3 — Engineered Features Logistic Regression (16 features)
Runs logistic regression on a reduced set of 23 engineered features after 
removing redundant pairs identified by correlation analysis above the 0.85 
threshold. Result: mean accuracy of 0.5274 — first model to beat the 
baseline. Coefficient stability analysis reveals a clear two-tier structure 
of consistent versus noisy features.

### Stage 4 — Stability Pruned Logistic Regression (11 features)
Removes features with stability scores below 1.0 — those whose 
coefficients flipped direction or changed magnitude inconsistently across 
folds. Stability is measured as the absolute ratio of mean coefficient to 
standard deviation across all five folds. Result: mean accuracy of 0.5303, 
confirming removed features were not contributing positively.

### Stage 5 — Monte Carlo Permutation Importance
Runs a permutation importance test — shuffling each feature's values 100 
times and measuring the resulting accuracy drop — to identify which 
features carry statistically significant predictive signal. This goes 
beyond coefficient stability by testing whether the actual data values 
in each feature are informative, not just whether the model uses them 
consistently. Result: only Relative Strength Index (RSI_14) and Close 
pass the p<0.05 significance threshold.

### Stage 6 — Statistically Validated Logistic Regression (2 features)
Logistic regression on only the two permutation-validated features. 
Relative Strength Index achieves a stability score of 9.33 with a 
consistent negative coefficient across all folds — higher Relative 
Strength Index reliably predicts Down moves, aligning with its original 
design as an overbought indicator. Result: mean accuracy of 0.5303.

### Stage 7 — Extreme Gradient Boosting (XGBoost) Validated Features (2 features)
Replaces logistic regression with Extreme Gradient Boosting on the same 
two validated features. Extreme Gradient Boosting can learn non-linear 
relationships but struggles with only two inputs — it essentially learns 
a threshold which logistic regression handles more efficiently at this 
feature count. Result: mean accuracy of 0.5224, highest variance of any 
model at standard deviation 0.0523.

### Stage 8 — Extreme Gradient Boosting Extended (4 features)
Adds regime_trend and Price_to_MA5 — features showing marginal signal at 
p=0.10 and p=0.20 — to give Extreme Gradient Boosting the contextual 
variables needed to learn that Relative Strength Index means different 
things in different market conditions. Result: mean accuracy of 0.5403 
and standard deviation of 0.0286 — the best and most consistent 
performance across the entire project.

---

## Results Summary

| Stage | Model | Features | Mean Accuracy | Standard Deviation |
|---|---|---|---|---|
| 1a | Raw Open High Low Close Volume Logistic Regression | 5 | 0.4888 | 0.0510 |
| 1b | Raw Close Logistic Regression | 1 | 0.4820 | 0.0429 |
| 2/3 | Engineered Logistic Regression | 16 | 0.5274 | 0.0444 |
| 4 | Stability Pruned Logistic Regression | 11 | 0.5303 | 0.0480 |
| 5/6 | Monte Carlo Validated Logistic Regression | 2 | 0.5303 | 0.0456 |
| 7 | Extreme Gradient Boosting Validated | 2 | 0.5224 | 0.0523 |
| 8 | Extreme Gradient Boosting Extended | 4 | **0.5403** | **0.0286** |

Dummy classifier baseline: 0.5229

---

## Validation Strategy
All models use walk-forward TimeSeriesSplit validation with 5 folds. 
Random train/test splitting is deliberately avoided — it would contaminate 
the test set with future data, producing inflated accuracy numbers that 
collapse in real use. In walk-forward validation the model always trains 
on the past and predicts the future, never the reverse.

---

## Key Findings
- Raw Open High Low Close Volume data performs below random chance due 
  to multicollinearity between price variables
- Feature engineering lifted performance above the baseline for the 
  first time
- Coefficient stability analysis identified that most engineered features 
  behave inconsistently across time periods
- Monte Carlo permutation importance confirmed Relative Strength Index 
  as the only feature with statistically significant predictive signal 
  at p<0.05
- Extreme Gradient Boosting with contextual market regime features 
  achieved the best accuracy and lowest variance of any model tested
- The consistent negative coefficient of Relative Strength Index across 
  all folds aligns with financial theory — high Relative Strength Index 
  signals overbought conditions which precede Down moves

---

## Limitations
- 1211 observations limits statistical power — many features may carry 
  real signal that cannot be validated at this sample size
- Results are specific to this asset and time period — out of sample 
  testing on other assets is required to validate generalisability
- Transaction costs, bid-ask spread, and slippage are not accounted for
- The Monte Carlo permutation test used 100 simulations due to 
  computational constraints — 1000 or more would produce more reliable 
  p-values

---

## Future Work
- Expand the dataset to 10 or more years of data across multiple assets
- Test Long Short-Term Memory (LSTM) networks that learn temporal 
  sequences rather than treating each trading day as independent
- Incorporate alternative data sources — sentiment, macroeconomic 
  indicators, sector rotation signals
- Apply transaction cost modelling to assess real-world tradability 
  of the signal

---

## Technology Stack
- Python
- pandas — data manipulation
- numpy — numerical computation
- scikit-learn — Logistic Regression, StandardScaler, TimeSeriesSplit, 
  DummyClassifier
- XGBoost — Extreme Gradient Boosting classifier
- matplotlib — visualisation
- seaborn — correlation heatmaps

## Installation
```bash
pip install -r requirements.txt
```

## Repository Structure
