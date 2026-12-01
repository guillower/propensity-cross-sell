# Propensity modelling: temporal validation, thresholds and retraining

A propensity model is not evaluated once. It goes into production, decides who
gets called every month, and degrades quietly while the portfolio changes
underneath it.

This repository builds the whole cycle on public data from bank telephone
campaigns: train, pick an architecture, set the contact threshold, measure
drift, retrain. The headline result is uncomfortable, and it is the reason the
project exists: **the frozen model ends with an AUC of 0.502, which is a coin
flip**, while the same model retrained every quarter reaches 0.78.

📊 **[Side-by-side model card](https://guillower.github.io/propensity-cross-sell/)**
— training windows, variables, architecture and measured result on one page.
Generated with `python src/dashboard.py`.

---

## The data

[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro,
Cortez and Rita, 2014). Telephone campaigns run by a Portuguese bank to sell
term deposits.

| | |
|---|---|
| Contacts | 41,188 |
| Period | May 2008 – November 2010 |
| Variables | 20 (customer, campaign history, macro) |
| Overall conversion | 11.27% |
| Licence | CC BY 4.0 |

The CSV carries no date, only the name of the month. Since the rows are in
chronological order, the year is reconstructed by detecting the December-to-
January rollovers (`src/data.py`). Without a time axis there is no backtest, no
drift and no retraining.

The first thing that reconstruction reveals is that **the 2010 portfolio looks
nothing like the 2008 one**:

![History](reports/figures/01_history.png)

Conversion goes from under 4% to over 50%. The later campaigns are far more
selective and far smaller. Any threshold calibrated in 2008 is meaningless two
years later.

---

## First decision: `duration` stays out

`duration` is the length of the call in seconds. It is the most predictive
variable in the dataset and it is useless: it is only known **after** the call,
and a call lasting 0 seconds never ends in a sale.

| Model | AUC (random split) |
|---|---|
| Gradient boosting **without** `duration` | 0.804 |
| Gradient boosting **with** `duration` | 0.951 |

Fifteen points of AUC handed over by a variable that does not exist in
production at the moment of deciding. It is excluded in `src/features.py`.

---

## Architecture comparison

Seven models, two validation schemes: a random split (the standard in the
literature on this dataset) and a temporal split (train on 2008, test on
2009–2010).

![Model comparison](reports/figures/02_model_comparison.png)

| Model | AUC random | AUC temporal | Drop |
|---|---|---|---|
| Random forest | 0.804 | **0.687** | 0.117 |
| SVM RBF (Nyström) | 0.801 | **0.687** | 0.113 |
| HistGradientBoosting | 0.804 | 0.634 | 0.170 |
| XGBoost | 0.801 | 0.633 | 0.168 |
| LightGBM | 0.803 | 0.576 | 0.227 |
| Elastic net | 0.796 | 0.502 | 0.294 |
| Logistic regression | 0.796 | 0.498 | 0.297 |

**Under a random split the seven are indistinguishable** (0.796–0.804). Out of
time they fan out, the ordering changes, and the linear models fall to pure
chance.

The cause is in the data, not the models: between train and test **the
macroeconomic variables do not overlap at all**.

| Variable | Range in 2008 | Range in 2009–10 | KS |
|---|---|---|---|
| `euribor3m` | 3.05 – 5.04 | 0.63 – 1.81 | 1.000 |
| `emp_var_rate` | −0.20 – 1.40 | −3.40 – −1.10 | 1.000 |
| `nr_employed` | 5,176 – 5,228 | 4,964 – 5,099 | 1.000 |

That is the 2008 financial crisis splitting the dataset in two. A KS of 1.000
means complete separation. The linear models extrapolate beyond their range and
invert the ordering; the tree-based ones saturate at the edge and degrade more
gracefully.

The production model is **random forest**: same temporal AUC as the SVM, four
times faster to train, and with interpretable importances, which matters when
the model has to be explained to the business.

---

## Initial model performance

Trained on 2008, evaluated on the 13,498 contacts from 2009–2010.

| Metric | Random forest | Logistic |
|---|---|---|
| AUC | 0.687 | 0.499 |
| Log loss | 0.690 | 1.787 |
| Brier | 0.211 | 0.244 |
| Capture in the top 22% | **37.5%** | 30.2% |
| Lift in the top 22% | **1.70** | 1.37 |

![Lift chart](reports/figures/03_lift_chart.png)

Contacting the most propense 22% captures 37.5% of the sales. The first decile
converts 1.69 times above the mean.

---

## The threshold is not 0.5, and it is not constant

A propensity model is not used with the textbook threshold. It comes from one
of two things (`src/thresholds.py`):

- **Capacity.** The sales team can make N calls a month. The threshold is the
  score of the customer at position N in the ranking. Here it is the top 22%.
- **Expected value.** Calling is worth it while `p × margin > cost`. With a
  cost of €5 and a margin of €50, the theoretical threshold is 0.10.

What matters is that the threshold **expires**. If the score distribution
moves, the cut that used to leave 78% of the portfolio out stops doing so:

![Threshold and capacity](reports/figures/05_threshold_capacity.png)

The threshold set in 2008 selects anywhere between **28.4% and 96.9%** of the
portfolio depending on the quarter. In 2010Q2 it would call almost every
customer with a team that can only handle 22%. Recalculated each quarter it
stays pinned at 22.0–22.3%.

---

## Backtest: frozen against retrained

Eight quarters, from 2009Q1 to 2010Q4. Two policies:

- **Frozen**: the 2008 model, untouched.
- **Retrained**: retrained on everything prior to the quarter, with the
  threshold recalculated on that quarter.

![Backtest AUC](reports/figures/04_backtest_auc.png)

| | Frozen | Retrained |
|---|---|---|
| Mean AUC | 0.502 | **0.657** |
| Mean capture in the top 22% | 22.0% | **31.5%** |
| Total profit, same budget | €30,190 | **€35,340** |

Retraining wins in 6 of the 8 quarters. In 2009Q1 the two series coincide
because there is no new history to retrain on yet; in 2009Q2 the frozen model
wins, and that is the only case.

The profit comparison is at **equal budget**: both policies contact 22% of the
portfolio, so what is being compared is who they pick, not how many people they
call. Without equalising the budget the fixed threshold "wins" purely by calling
more people, which is not an option when the constraint is team capacity.

---

## Drift: catching it before it shows up in sales

The score PSI is computed against the training period, quarter by quarter.
Industry convention: below 0.10 stable, 0.10–0.25 watch, above 0.25 review.

![Drift](reports/figures/06_drift.png)

**All eight quarters land in the review band**, between 1.8 and 8.7. The signal
appears without waiting for the sales results to close, which is exactly the
point: feature drift and score drift are measured on day one of the quarter,
whereas target drift only becomes visible with a lag.

---

## Expanding or rolling window

If the 2008 portfolio no longer exists, training on it ought to get in the way,
and dropping it ought to help. That is the obvious hypothesis on seeing the
backtest, so the pipeline tests it with a third policy: a **rolling window**
that keeps only the last 4 quarters.

![Expanding against rolling](reports/figures/08_windows.png)

| Policy | Mean AUC | Capture top 22% | Rows in the last training run |
|---|---|---|---|
| Frozen | 0.502 | 22.0% | 27,690 |
| Expanding | **0.6573** | **31.5%** | 40,856 |
| Rolling, 4 quarters | 0.6546 | 31.4% | **2,702** |

**It does not help.** Windows of 2 and 3 quarters were also tested (0.6568 and
0.6495) and all of them fall inside the same margin. With quarters of 264 to 847
rows, those differences are noise.

The reason lies in how a tree works: it does not average, it asks. The rules it
learns from 2008 — "is the customer retired?", "did they buy in the previous
campaign?" — still hold in 2010. And the ones that did expire, the high-euríbor
rules, never fire for a 2010 customer: they sit in the model unused. Old data
poisons nothing; **what failed was the old model, not the old data**.

This lines up with the permutation importances: the macro variables, the ones
that shift most between periods, score zero importance within the test set. They
break the model through the jump between periods, not by being present.

### When it would help

The result depends on a detail of this dataset: **it has no monetary customer
variable**. The customer fields are age, job, marital status, education and two
yes/no indicators; the economic ones are macro, identical for every customer in
the same month.

With amounts there would be a different problem from the one measured here. A
split learned as "income > €3,000" keeps firing years later, but €3,000 no longer
means the same thing: the rule is not left unused, it is left **used wrongly**.
That is where a rolling window is the right fix, and a more surgical one is to
replace the absolute amount with its percentile within the period, which does not
expire.

On the evidence here the rolling window buys no accuracy, but it does buy
something operational: **the same performance training on fifteen times less
data**. If compute time is the constraint, it is free.

---

## Layout

```
src/
  data.py            loading and time-axis reconstruction
  features.py        feature selection, leakage exclusion
  model.py           the seven architectures
  metrics.py         AUC, log loss, lift, top-k capture
  thresholds.py      capacity and expected-value thresholds
  drift.py           PSI and KS
  compare_models.py  architecture comparison
  pipeline.py        initial model + backtest with retraining
  plots.py           figures
  dashboard.py       side-by-side model card in HTML
docs/
  index.html         the model card, served by GitHub Pages
reports/
  model_comparison.csv   backtest.csv       metrics.json
  initial_lift.csv       feature_drift.csv  importances.csv
  figures/
```

## Reproducing

```bash
pip install -r requirements.txt
python src/compare_models.py   # architecture comparison
python src/pipeline.py         # initial model + backtest
python src/plots.py            # figures
python src/dashboard.py        # model card -> docs/index.html
```

The data downloads itself on first run. Fixed seed (1234) throughout.

---

## Known limits

- **Small quarters.** From 2009Q3 onward the quarters hold between 264 and
  1,215 contacts. The metrics for those periods are noisy and should be read as
  a trend, not as a point measurement.
- **The jump in base rate is not purely natural drift.** Between 2008 and 2010
  the bank changes its contact strategy, not just its economic context. The
  dataset does not document that change, so there is no way to separate how much
  of the deterioration is drift and how much is a change of campaign.
- **Cost and margin are assumptions.** €5 and €50 are reasonable values to
  illustrate the calculation, not bank figures. They are parameterised in
  `src/pipeline.py`.
- **The SVM RBF is an approximation.** An exact kernel does not scale to 27,000
  rows; Nyström with 500 components plus a calibrated LinearSVC is used instead,
  which is the usual practice.
- **No hyperparameter tuning.** The seven models run with sensible defaults. A
  sweep could shift the ordering, though it is unlikely to close the 0.19 gap
  between linear models and trees under temporal validation.
- **The tie between windows does not generalise.** It is a result of this
  dataset, which has no monetary customer variables. With amounts, the result
  would most likely change.

---

## Credits

Data: S. Moro, P. Cortez and P. Rita, *A Data-Driven Approach to Predict the
Success of Bank Telemarketing*, Decision Support Systems, 2014. UCI Machine
Learning Repository, CC BY 4.0.

Personal project on public data. It contains no data, code or results belonging
to any employer.
