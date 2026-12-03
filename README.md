# Propensity models: which one actually sells more?

Nineteen months of a bank's telephone campaigns. Every model gets the same months
and **the same number of calls**. It picks whoever it likes best, and we count the
sales that really happened.

**The best picker won 1,066 sales. The same model left unretrained won 751.
Dialling at random won 726.**

Which is the whole point: the model that never gets retrained is worth 25 extra
sales out of 3,301 — a rounding error above having no model at all.

📊 **[Side-by-side model card](https://guillower.github.io/propensity-cross-sell/)**

---

## The situation

A bank sells term deposits over the phone. Every month a list of customers lands
on the sales floor and somebody has to decide who gets a call. The constraint is
not information, it is time: nobody can ring everyone.

So the question is never "will this customer buy?" but:

> **Given that we can only make so many calls, who do we ring?**

A propensity model answers that by scoring each customer from 0 to 1 and sorting
the list. Call from the top down until the calls run out.

This project is not an attempt to build the best possible model — there is no
hyperparameter search anywhere in it. It compares **reasonable models under a
realistic protocol**, and asks which choices actually change the sales number.

---

## How the comparison works

Every month from March 2009 to November 2010:

1. Train each contender on the months its policy allows, all strictly earlier
   than the month being scored.
2. Score that month's customers.
3. Take **the same number** from the top of every contender's ranking.
4. Count how many of them actually bought.

Step 3 is what makes it fair. The cut is set at 22% of each month's list, and
**that figure is a comparison device, not a logistics rule**: the months run from
128 to 5,794 customers, so it stands for anywhere between 28 and 1,275 calls.
What matters is only that every contender gets the same number inside a given
month. Over the full period that comes to **2,969 calls each**, against
**3,301 sales** that were there to be won.

Two dimensions race at once:

| | |
|---|---|
| **Architecture** | logistic regression · random forest · LightGBM |
| **Retraining policy** | keep all history · keep 12 months · keep 6 months |

**All three policies retrain every single month** — nineteen fits each. The only
thing that differs is how much history each fit is allowed to keep. By the last
month, "keep all history" is training on 41,060 rows and "keep 6 months" on
1,492.

Two floors run alongside: a model trained once on 2008 and never touched, and
random dialling.

---

## The result

![Leaderboard](reports/figures/09_leaderboard.png)

| Contender | Sales | Of all available |
|---|---|---|
| Logistic regression · keep all history | **1,066** | 32.3% |
| Random forest · keep all history | 1,065 | 32.3% |
| Random forest · keep 12 months | 1,062 | 32.2% |
| Logistic regression · keep 12 months | 1,060 | 32.1% |
| Random forest · keep 6 months | 1,040 | 31.5% |
| Logistic regression · keep 6 months | 1,029 | 31.2% |
| LightGBM · keep 6 months | 979 | 29.7% |
| LightGBM · keep all history | 977 | 29.6% |
| LightGBM · keep 12 months | 966 | 29.3% |
| *Frozen 2008 model* | *751* | *22.8%* |
| *Calling at random* | *726* | *22.0%* |

### Which choice actually moved the number

Nine of those contenders form a 3 × 3 grid: three architectures against three
retraining windows. Averaging a row isolates the architecture, averaging a
column isolates the window, and the two are then measured the same way.

| retrained monthly, keeping | all history | 12 months | 6 months | **row mean** |
|---|---|---|---|---|
| Logistic regression | 1,066 | 1,060 | 1,029 | 1,051.67 |
| Random forest | 1,065 | 1,062 | 1,040 | **1,055.67** |
| LightGBM | 977 | 966 | 979 | **974.00** |
| **column mean** | **1,036.00** | 1,029.33 | **1,016.00** | |

**Architecture** — best row mean against worst:

```
Random forest   (1,065 + 1,062 + 1,040) / 3 = 1,055.67
LightGBM        (  977 +   966 +   979) / 3 =   974.00
                                       gap  =      81.67   ->  +82
```

**Window** — best column mean against worst:

```
keep all history  (1,066 + 1,065 + 977) / 3 = 1,036.00
keep 6 months     (1,029 + 1,040 + 979) / 3 = 1,016.00
                                       gap  =     20.00   ->  +20
```

**Retraining at all** — best row mean against the frozen 2008 model:

```
1,055.67 - 751 = 304.67   ->  +305
```

| What you change | Sales it is worth |
|---|---|
| Retraining at all, versus not | **+305** |
| Picking the right architecture | +82 |
| Picking the right window | +20 |

```
 82 / 20  =  4.1x    architecture over window
305 / 82  =  3.7x    retraining over architecture
305 / 20  = 15.2x    retraining over window
```

The ordering is **retraining ≫ architecture > window**, and it is readable
straight off the grid without any arithmetic: moving between rows costs you
eighty-odd sales, moving between columns costs you twenty, and every row sits
three hundred above the frozen model.

![Cumulative sales](reports/figures/10_cumulative_sales.png)

### Why the window came last here, and where it would not

The window finishing last is a property of **these variables**, not a general
rule, and it is the result least likely to carry over.

What the model gets to look at is a customer's age, job, marital status,
education, and whether they hold a mortgage or a loan, plus the campaign history
and a handful of macro indicators. None of those is an amount, and almost none of
them drifts in meaning: "retired" meant the same thing in 2008 as in 2010, and a
split on it keeps working. Old rows are not wrong, they are simply inert — rules
keyed on a high euribor never fire for a 2010 customer, so they sit in the model
unused rather than firing wrongly.

Monetary variables behave differently. A split learned as `income > €3,000`
keeps firing years later while €3,000 steadily stops meaning what it meant, so
the rule is not left unused, it is left **used wrongly**. The same goes for
balances, instalments and outstanding debt. On a dataset with those columns, old
rows would be actively misleading and the ranking of these three gaps could
easily invert.

Two fixes, which combine rather than compete: shorten the window, or strip the
unit off the variable by replacing the absolute amount with its percentile within
its own period. Someone in the 70th percentile of income for their month is in the
70th in 2023 and in 2026, however the euro figure moves, so the split stops
expiring and no history has to be thrown away.

---

## Three things worth sitting with

**The simplest model wins.** Logistic regression takes it by a single sale. Scored
instead the usual way — one 2008 model held fixed through 2010 — it looks like
pure chance (AUC 0.498) against random forest's 0.687, because it extrapolated a
euribor it had never seen. Retrain monthly and the data is never out of range.
*An architecture ranking from a one-shot benchmark does not survive a retraining
schedule.*

**Throwing away old data costs almost nothing** — here. The 12-month window
finishes within 0.6% of keeping everything, on **3,173 rows instead of 41,060**,
for the reason above: with no monetary variable, old rows go inert rather than
wrong.

**The stale model is barely better than no model.** 751 sales against 726 for
random dialling — two years of drift leave a 3.5% edge over a coin flip. That is
the number to quote when someone asks why monitoring is worth building.

---

## What the data does, and why it is this hard

[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro,
Cortez and Rita, 2014). Real telephone campaigns from a Portuguese bank:
**41,188 contacts, May 2008 to November 2010**, 20 variables, 11.27% overall
conversion, CC BY 4.0.

It suits this question because it straddles the 2008 crash, so the world genuinely
changes halfway through — starting with the target itself.

![History](reports/figures/01_history.png)

Conversion goes from under 4% to over 50%, and it rises **within every segment**,
not merely because the later campaigns call customers who were contacted before.
Among customers never contacted at all it still goes from 4.9% to 21.3%. The
dataset does not document what changed: the euribor collapsing from 5% to 0.6%
makes a fixed-rate term deposit far more attractive, but a change of product or
script would look exactly the same.

### One variable had to go first

`duration` is the length of the call in seconds — the most predictive column in
the dataset, and worthless. You only know it **after** the call, and a call
lasting 0 seconds never ends in a sale. The model would be using the answer to
predict the question.

| Model | AUC (random split) |
|---|---|
| Gradient boosting **without** `duration` | 0.804 |
| Gradient boosting **with** `duration` | 0.951 |

Fifteen points of AUC that evaporate the moment the model has to decide who to
ring tomorrow morning. Excluded in `src/features.py`.

---

## The benchmark everyone uses picks the wrong model

Worth seeing on its own, because it is the reason the architecture ranking above
is surprising.

**A random split is uninformative here.** It shuffles 2008 rows in with 2010 rows,
so the model trains on the future and is scored on the past. All seven
architectures come out between 0.796 and 0.804 — indistinguishable.

![Model comparison](reports/figures/02_model_comparison.png)

Scored out of time instead, they fan out from 0.498 to 0.687 and the ordering
reverses. The cause is in the data: the **highest** euribor in 2009–2010 is 1.81,
below the **lowest** one in 2008, which is 3.05. Not one value in common.

| Variable | Range in 2008 | Range in 2009–10 | KS |
|---|---|---|---|
| `euribor3m` | 3.05 – 5.04 | 0.63 – 1.81 | 1.000 |
| `emp_var_rate` | −0.20 – 1.40 | −3.40 – −1.10 | 1.000 |
| `nr_employed` | 5,176 – 5,228 | 4,964 – 5,099 | 1.000 |

A KS of 1.000 means total separation. And as the race shows, this whole effect is
an artefact of not retraining — which is precisely why a benchmark that never
retrains should not be used to pick a production model.

---

## How well does a single ranking separate buyers?

One model, the 2008 one, scored across all of 2009–2010 — the detail behind a
single row of the race.

### Reading the chart

Sort the 13,498 test customers by score, highest first, and cut the list into ten
equal groups of about 1,350. D1 is the tenth the model rates most likely to buy,
D10 the least.

**Top panel.** Average conversion across the test set is 24.5%. Each bar is that
group's conversion divided by the 24.5%. D1 at 1.69 means it buys 1.69 times more
often than average; D10 at 0.35, about a third as often. The dotted line at 1.0 is
what every bar would look like if the model were worthless. All that matters is
that the bars fall left to right.

**Bottom panel.** Call the groups in order and track the sales collected. The
dashed line is the same thing without a model: call a random 20% of the list, get
20% of the sales, hence a straight diagonal. The shaded gap is the model's value.

![Lift chart](reports/figures/03_lift_chart.png)

| Metric | Random forest | Logistic baseline |
|---|---|---|
| AUC | 0.687 | 0.499 |
| Log loss | 0.690 | 1.787 |
| Brier | 0.211 | 0.244 |
| Capture in the top 22% | **37.5%** | 30.2% |
| Lift in the top 22% | **1.70** | 1.37 |

---

## What it adds up to

A propensity model is not a thing you build, it is a thing you run. Measured in
sales rather than AUC, the ranking of what matters is not the one the modelling
literature implies:

1. **Retrain.** Worth +305 sales. Nothing else comes close.
2. **The architecture barely matters** once you do. +82 sales between the best and
   worst of three reasonable choices, and the simplest one wins.
3. **The window matters even less.** +20 sales, and the lean option trains on
   thirteen times less data.
4. **A one-shot benchmark will mislead you** about all three.

---

## Layout

```
src/
  data.py            loading and time-axis reconstruction
  features.py        feature selection, leakage exclusion
  model.py           the seven architectures
  metrics.py         AUC, log loss, lift, top-k capture
  thresholds.py      turning a ranking into a call list
  drift.py           PSI and KS
  sales_race.py      the main experiment: architectures x policies, in sales
  compare_models.py  random split against temporal split
  pipeline.py        single-model backtest, lift and drift detail
  plots.py           figures
  plot_race.py       leaderboard and cumulative sales
  dashboard.py       side-by-side model card in HTML
docs/
  index.html         the model card, served by GitHub Pages
reports/
  sales_race.csv     backtest.csv       metrics.json
  model_comparison.csv   initial_lift.csv   feature_drift.csv   importances.csv
  figures/
```

## Reproducing

```bash
pip install -r requirements.txt
python src/sales_race.py       # the race — slowest, ~15 min
python src/compare_models.py   # random split against temporal
python src/pipeline.py         # single-model backtest and drift
python src/plots.py            # figures
python src/plot_race.py        # leaderboard and cumulative sales
python src/dashboard.py        # model card -> docs/index.html
```

The data downloads itself on first run. Fixed seed (1234) throughout.

---

## Known limits

- **Small months.** Thirteen of the nineteen scored months hold fewer than 350
  customers, so between 28 and 77 calls. Month-level differences are noisy; only
  the totals across the period are worth reading.
- **The gaps between the top contenders are inside the noise.** 1,066 against
  1,065 is not evidence that logistic regression beats random forest. The
  defensible claim is that they are indistinguishable, which is itself the
  finding. The gap against the floors is a different matter, and large.
- **The jump in base rate is not purely natural drift.** The bank changes its
  contact strategy between 2008 and 2010, not just its economic context, and the
  dataset does not document the change.
- **No hyperparameter tuning.** Deliberately. Every architecture runs with
  sensible defaults, and the comparison is between reasonable choices rather than
  optimised ones.
- **The SVM RBF is an approximation.** An exact kernel does not scale to 27,000
  rows; Nyström with 500 components plus a calibrated LinearSVC is used instead.
  It appears in the architecture comparison but not in the race, for runtime.
- **The window result does not generalise.** It holds for a dataset with no
  monetary customer variables. With amounts, a rolling window would most likely
  earn its keep.
- **The models are poorly calibrated.** They rank well but their probabilities
  are compressed toward the middle: in the top decile the model predicts 63%
  where 79% actually buy. Fine for sorting a list, not usable as-is in an
  expected-value rule without recalibration.

---

## Credits

Data: S. Moro, P. Cortez and P. Rita, *A Data-Driven Approach to Predict the
Success of Bank Telemarketing*, Decision Support Systems, 2014. UCI Machine
Learning Repository, CC BY 4.0.

Personal project on public data. It contains no data, code or results belonging to
any employer.
