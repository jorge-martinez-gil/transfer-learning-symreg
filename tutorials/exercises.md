# Exercises

Graded exercises for using this repository in NLP, evolutionary computation and
machine-learning courses. They progress from warm-up to open-ended. Each one is
solvable with the `tlsymreg` Python API; the canonical Java engine can be used
for the same tasks where noted.

> Tip: start from the matching tutorial script and modify it.

## A. Warm-up (≈15 min each)

1. **Read a formula.** Run `01_quickstart.py`. Copy the printed `Python` formula
   and evaluate it by hand for a word pair whose four base measures are
   `a=0.9, b=0.8, c=0.7, d=0.6`. Check your answer with
   `tlsymreg.expression.Formula(genes).to_python()` + Python `eval`.

2. **Metric intuition.** For the RG-65 model, compute Pearson, Spearman and MSE
   with `tlsymreg.metrics.all_metrics`. Explain *why* a model can have high
   Pearson but poor MSE. (Hint: the model optimises correlation, not scale.)

3. **Seeds and variance.** Run `evolve(rg, seed=s)` for `s in range(5)`. Report
   the mean and standard deviation of the best Pearson. Is the method stable?

## B. Core (≈30–45 min each)

4. **Transfer gain.** Using `transfer_experiment`, build the full 4×4 table of
   `transfer_gain` for every ordered (source, target) pair. Which target
   benefits most from transfer? Which source is the best "donor"?

5. **Negative transfer.** Find a (source, target) pair where the warm-started
   run ends up *worse* than the cold-start run, if any. Propose an explanation
   in terms of how each benchmark defines "similarity".

6. **Budget vs. quality.** Fix a target and plot best Pearson vs.
   `max_generations` for cold-start and warm-start. How many generations does
   transfer "save" to reach the cold-start plateau?

7. **Complexity vs. accuracy.** For 20 random seeds, scatter-plot `formula.size()`
   against best Pearson. Is there a complexity sweet spot, or does bigger always
   mean better?

## C. Advanced / open-ended

8. **New operator.** Add a unary squashing operator (e.g. a logistic) to the
   operator alphabet in `expression.py`, retrain on WS-353, and report whether
   it helps. Discuss the interpretability cost.

9. **New base measures.** The model currently uses four base measures (a, b, c,
   d). Extend `data.py` and the encoding to expose a fifth measure (column 5 in
   the data files) and measure the effect.

10. **Bring your own benchmark.** Format a new word- or sentence-similarity
    dataset to match `data/` (gold in column 0, base measures in columns 1–4),
    register it in `DATASETS`, and evaluate transfer *into* it from RG-65.

11. **Compare with a baseline.** Pick the single best base measure (a, b, c or d)
    as a trivial baseline and compare its Pearson against the evolved formula on
    each benchmark. By how much does symbolic regression beat the best single
    measure?

## Solutions

Worked solutions are intentionally not shipped, so the exercises stay useful for
graded coursework. Instructors can request a solution key by opening a
[discussion](https://github.com/jorge-martinez-gil/transfer-learning-symreg/discussions).
