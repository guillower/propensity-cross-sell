# Propensity modelling: temporal validation, thresholds and retraining

**The frozen model ends with an AUC of 0.502 — a coin flip. The same model,
retrained every quarter, reaches 0.78.**

That gap is what this repository is about. Everything below builds the machinery
to measure it honestly on public data: pick an architecture, turn its scores into
a decision, watch the data move underneath it, and retrain.

📊 **[Side-by-side model card](https://guillower.github.io/propensity-cross-sell/)**
— the whole comparison on one page.

---

## The situation

A bank sells term deposits over the phone. Every month a list of customers lands
on the sales floor and somebody has to decide who gets a call.

The constraint is not information, it is time. The team can make a fixed number
of calls — here, enough to cover **22% of the list**. The other 78% never hear
from anyone. So the question is never "will this customer buy?" but:

> **Of these 13,000 people, which 3,000 do we ring?**

A propensity model answers that by scoring each customer from 0 to 1 and sorting
the list. Call from the top down until the calls run out.

That is the easy part, and it is where most tutorials stop. The hard part is that
a model goes into production and then stays there for years while the portfolio,
the economy and the campaign all change around it. This project measures what
that costs.

**Three questions, in order:**

1. Which model should go into production — and does the usual way of choosing one
   even work here?
2. Where exactly do we cut the ranked list, and does that cut stay valid?
3. How fast does the whole thing rot, and can we see it coming before sales drop?

---

## The data

[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro,
Cortez and Rita, 2014). Real telephone campaigns run by a Portuguese bank.

| | |
|---|---|
| Contacts | 41,188 |
| Period | May 2008 – November 2010 |
| Variables | 20 (customer, campaign history, macro) |
| Overall conversion | 11.27% |
| Licence | CC BY 4.0 |

The reason this dataset suits the question is its timing: it straddles the 2008
financial crash, so the world genuinely changes halfway through. Which shows up
immediately in the target itself.

**The 2010 portfolio looks nothing like the 2008 one**:

![History](reports/figures/01_history.png)

Conversion goes from under 4% to over 50%, and it rises **within every segment**,
not merely because the later campaigns call customers who were contacted before.
Among customers never contacted at all it still goes from 4.9% to 21.3%. The
dataset does not document what changed: the euribor collapsing from 5% to 0.6%
makes a fixed-rate term deposit far more attractive, but a change of product or
script would look exactly the same. Either way, any threshold calibrated in 2008
is meaningless two years later.

---

## First decision: `duration` stays out

Before any modelling, one variable has to go.

`duration` is the length of the call in seconds. It is the most predictive column
in the dataset and it is worthless: you only know it **after** the call, and a
call lasting 0 seconds never ends in a sale. The model would be using the answer
to predict the question.

| Model | AUC (random split) |
|---|---|
| Gradient boosting **without** `duration` | 0.804 |
| Gradient boosting **with** `duration` | 0.951 |

Fifteen points of AUC that evaporate the moment the model has to decide who to
ring tomorrow morning. Excluded in `src/features.py`.

---

## Question 1: which model, and does the usual benchmark work?

Seven architectures, scored two ways. The point of running both is to show that
the standard way of choosing a model gives the wrong answer here.

**The random split, which is how this dataset is usually benchmarked, is useless.**
It shuffles 2008 rows in with 2010 rows, so the model trains on the future and is
scored on the past, and all seven come out between 0.796 and 0.804 —
indistinguishable. Only the temporal split — train on 2008, test on 2009–2010 —
reflects what a deployed model actually faces.

![Model comparison](reports/figures/02_model_comparison.png)

Out of time the seven fan out from 0.498 to 0.687 and the ordering reverses.
Random forest and the SVM hold up at 0.687; LightGBM falls to 0.576 and the
linear models to chance.

The cause is in the data. The economic variables in the test period sit entirely
outside the range the model trained on: the **highest** euribor in 2009–2010 is
1.81, below the **lowest** one in 2008, which is 3.05. Not one value in common.

| Variable | Range in 2008 | Range in 2009–10 | KS |
|---|---|---|---|
| `euribor3m` | 3.05 – 5.04 | 0.63 – 1.81 | 1.000 |
| `emp_var_rate` | −0.20 – 1.40 | −3.40 – −1.10 | 1.000 |
| `nr_employed` | 5,176 – 5,228 | 4,964 – 5,099 | 1.000 |

A KS of 1.000 is the formal measure of that: total separation, the 2008 crisis
splitting the dataset in two. Asked about a euribor of 1, a linear model extends
its line past anything it has seen and inverts the ordering; a tree stops at its
last known split and degrades more gently.

**Production model: random forest.** Same temporal AUC as the SVM, four times
faster to train, and with interpretable importances, which matters when the model
has to be explained to the business.

---

## Does it actually sort the list?

Trained on 2008, scored on the 13,498 contacts from 2009–2010.

| Metric | Random forest | Logistic baseline |
|---|---|---|
| AUC | 0.687 | 0.499 |
| Log loss | 0.690 | 1.787 |
| Brier | 0.211 | 0.244 |
| Capture in the top 22% | **37.5%** | 30.2% |
| Lift in the top 22% | **1.70** | 1.37 |

### How to read the chart below

Sort all 13,498 test customers by the score the model gives them, highest first,
and cut the list into ten equal groups of about 1,350. D1 is the tenth the model
rates most likely to buy, D10 the tenth it rates least likely.

**Top panel.** The average conversion across the whole test set is 24.5%. Each
bar is that group's own conversion divided by the 24.5%. D1 at 1.69 means the
group buys 1.69 times more often than average; D10 at 0.35, about a third as
often. The dotted line at 1.0 is what every bar would look like if the model were
worthless, since a random tenth of the list converts at the average. What matters
is only that the bars fall from left to right: when they do, the model has ranked
correctly.

**Bottom panel.** Now call the groups in that order — D1 first, then D2, and so
on — and track how many of the sales you have collected along the way. The dashed
line is the same exercise without a model: call a random 20% of the list and you
get 20% of the sales, which is why it is a straight diagonal. The shaded gap
between the two is what the model is worth. The marked point is the one this
project runs at: the team has capacity for the top 22% of the list, and calling it
collects **37.5%** of all the sales that were available.

![Lift chart](reports/figures/03_lift_chart.png)

---

## Question 2: where do you cut the list?

The model hands you a score between 0 and 1 for every customer. At some point that
has to become a yes or a no, and the number that separates them is the
**threshold**: call everyone above it, skip everyone below.

Nobody uses the textbook 0.5. The threshold comes from one of two places
(`src/thresholds.py`):

- **Capacity.** The team can make N calls. Sort the list, walk down to position N,
  and whatever score that customer has is the threshold. Here N is the top 22%,
  which in 2008 put the cut at a score of **0.059**.
- **Expected value.** Calling is worth it while `p × margin > cost`. At €5 a call
  and €50 of margin, the break-even is 0.10.

Either way you end up with a number. The temptation is to write that number into
the pipeline and move on, and that is exactly the trap.

### What the chart below shows

A threshold is a line drawn through a distribution of scores. **Leave the line
where it is and let the distribution move, and the line no longer means what it
meant.** The chart tracks one thing per quarter: what share of the portfolio ends
up above the cut.

- The **orange line** is the 2008 threshold of 0.059, never touched again. In
  2009Q2 it lets through 28% of the list. By 2010Q2 the model is handing out
  higher scores to everyone, so the same 0.059 lets through **97%** — the
  pipeline would be telling a team with 3,000 calls to ring almost 13,000 people.
- The **blue line** is the same cut recomputed on each quarter's own scores. It
  sits flat at 22% because that is how it is defined: walk down this quarter's
  list to position N.
- The **dotted line at 22%** is what the team can actually deliver.

The orange line is the failure. Not because the model got worse — this chart says
nothing about accuracy — but because a number that encoded "the top 22%" in 2008
silently stopped encoding it.

![Threshold and capacity](reports/figures/05_threshold_capacity.png)

The threshold set in 2008 selects anywhere between **28.4% and 96.9%** of the
portfolio depending on the quarter. Recalculated each quarter it stays pinned at
22.0–22.3%.

---

## Question 3: how fast does it rot?

Eight quarters, 2009Q1 to 2010Q4. At the close of each one we know who actually
bought, so the quarter can be scored after the fact and then folded into training
for the next. Two policies run side by side:

- **Frozen**: the 2008 model, never touched. What most deployed models really are.
- **Retrained**: retrained before each quarter on everything that came before it,
  with the threshold recalculated on that quarter.

![Backtest AUC](reports/figures/04_backtest_auc.png)

| | Frozen | Retrained |
|---|---|---|
| Mean AUC | 0.502 | **0.657** |
| Mean capture in the top 22% | 22.0% | **31.5%** |
| Total profit, same budget | €30,190 | **€35,340** |

Retraining wins in 6 of the 8 quarters. In 2009Q1 the two coincide because there
is no new history to retrain on yet; in 2009Q2 the frozen model wins, and that is
the only case.

The profit comparison is at **equal budget**: both policies contact 22% of the
portfolio, so what is being compared is who they pick, not how many people they
call. Without equalising the budget the fixed threshold "wins" purely by calling
more people, which is not an option when the constraint is team capacity.

Note what the frozen line means. An AUC of 0.502 is not a weakened model, it is
**no model**: the ranking it produces is indistinguishable from shuffling the list.
Every call made off it is a call made at random.

---

## Seeing it coming

The backtest above is only possible after the fact — you need to know who bought.
In production that answer arrives months late. So the useful question is whether
anything warns you earlier.

PSI compares the distribution of today's scores against the training period, and
it needs no outcomes at all: it can be computed on day one of the quarter.
Industry convention is below 0.10 stable, 0.10–0.25 watch, above 0.25 review.

![Drift](reports/figures/06_drift.png)

**All eight quarters land in the review band**, between 1.8 and 8.7 — up to
thirty-five times the alarm level. The signal was there from the start of every
single quarter, long before anyone could have noticed the sales.

---

## Would dropping the old data help?

If the 2008 portfolio no longer exists, training on it ought to get in the way.
That is the obvious hypothesis after everything above, so the pipeline tests it
with a third policy: a **rolling window** that keeps only the last 4 quarters.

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
campaign?" — still hold in 2010. And the ones that did expire, the high-euribor
rules, never fire for a 2010 customer: they sit in the model unused. Old data
poisons nothing; **what failed was the old model, not the old data**.

This lines up with the permutation importances: the macro variables, the ones that
shift most between periods, score zero importance within the test set. They break
the model through the jump between periods, not by being present.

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

## What the project ends up saying

A propensity model is not a thing you build, it is a thing you run. The three
failures measured here are all invisible to the usual build-and-score workflow:

- **The benchmark picks the wrong model.** A random split rates all seven
  architectures identically. Out of time they differ by 0.19 of AUC.
- **The threshold expires before the model does.** A number that meant "the top
  22%" came to mean "97% of the list", with no error anywhere.
- **The model degrades to chance and nothing in the pipeline says so.** AUC 0.502
  after two years. Drift flagged it from the first quarter.

None of these are exotic. They are what happens to any scoring model left alone
long enough.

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

- **Small quarters.** From 2009Q3 onward the quarters hold between 264 and 1,215
  contacts. The metrics for those periods are noisy and should be read as a trend,
  not as a point measurement.
- **The jump in base rate is not purely natural drift.** Between 2008 and 2010 the
  bank changes its contact strategy, not just its economic context. The dataset
  does not document that change, so there is no way to separate how much of the
  deterioration is drift and how much is a change of campaign.
- **Cost and margin are assumptions.** €5 and €50 are reasonable values to
  illustrate the calculation, not bank figures. They are parameterised in
  `src/pipeline.py`.
- **The SVM RBF is an approximation.** An exact kernel does not scale to 27,000
  rows; Nyström with 500 components plus a calibrated LinearSVC is used instead,
  which is the usual practice.
- **No hyperparameter tuning.** The seven models run with sensible defaults. A
  sweep could shift the ordering, though it is unlikely to close the 0.19 gap
  between linear models and trees under temporal validation.
- **The tie between windows does not generalise.** It is a result of this dataset,
  which has no monetary customer variables. With amounts, the result would most
  likely change.
- **The model is poorly calibrated.** It ranks well but its probabilities are
  compressed toward the middle: in the top decile it predicts 63% where 79%
  actually buy. Fine for sorting a list, not usable as-is in an expected-value
  rule without recalibration.

---

## Credits

Data: S. Moro, P. Cortez and P. Rita, *A Data-Driven Approach to Predict the
Success of Bank Telemarketing*, Decision Support Systems, 2014. UCI Machine
Learning Repository, CC BY 4.0.

Personal project on public data. It contains no data, code or results belonging to
any employer.
