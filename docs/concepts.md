# Concepts — a lecture-ready guide

This guide explains the ideas behind the repository for students and
practitioners in **natural language processing**, **evolutionary computation**
and **machine learning**. It is self-contained and can be used directly as
lecture notes or a lab handout. Every concept is tied to something you can run
in this repository (see [`../tutorials/`](../tutorials/)).

**Contents**

1. [Semantic similarity](#1-semantic-similarity)
2. [Symbolic regression](#2-symbolic-regression)
3. [Genetic programming and grammatical evolution](#3-genetic-programming-and-grammatical-evolution)
4. [The model in this repository](#4-the-model-in-this-repository)
5. [Transfer learning](#5-transfer-learning)
6. [Negative transfer](#6-negative-transfer)
7. [Evaluation metrics](#7-evaluation-metrics)
8. [Reproducibility practice](#8-reproducibility-practice)
9. [Worked walk-through](#9-worked-walk-through)

---

## 1. Semantic similarity

**Semantic similarity** quantifies how alike two pieces of text are in meaning.
For two words such as *car* and *automobile*, a similarity measure returns a
number (here normalised to `[0, 1]`) that should agree with human intuition.

A crucial distinction:

- **Similarity** — *car* and *automobile* are similar (near-synonyms).
- **Relatedness** — *car* and *road* are related but not similar.

Benchmarks differ in which notion they capture, which matters greatly for
transfer (see §6). The four benchmarks here are:

| Benchmark | Pairs | Captures | Reference |
|-----------|------:|----------|-----------|
| RG-65 | 65 | similarity | Rubenstein & Goodenough (1965) |
| MC-30 | 30 | similarity (subset of RG) | Miller & Charles (1991) |
| SimLex-999 | 999 | *genuine* similarity (penalises mere relatedness) | Hill et al. (2015) |
| WS-353 | 353 | similarity **and** relatedness mixed | Finkelstein et al. (2001) |

Classic approaches to producing a similarity score include **lexical/string**
overlap (e.g. Jaccard, edit distance), **knowledge-based** measures over
ontologies like WordNet, and **distributional/embedding** measures (word2vec,
GloVe, BERT). Each yields a base score; this repository treats several such base
scores as *ingredients* and learns how to **combine** them.

## 2. Symbolic regression

**Regression** fits a function that maps inputs to a numeric output. Ordinary
regression fixes the functional *form* (e.g. linear) and fits coefficients.
**Symbolic regression (SR)** instead searches over the *space of functional
forms themselves* — it discovers both the structure and the constants of an
expression such as

```
max( (b + d) * c , a )
```

The pay-off is **interpretability**: the result is a short formula a human can
read, audit and reason about, rather than a vector of millions of weights. This
is why SR is a flagship method in **interpretable machine learning** and
**scientific discovery**.

SR is a hard combinatorial search (the space of expressions is enormous and
discontinuous), so it is typically driven by **evolutionary computation**.

## 3. Genetic programming and grammatical evolution

**Evolutionary computation** optimises a population of candidate solutions by
repeatedly applying *selection*, *recombination (crossover)* and *mutation*,
keeping the fitter candidates each generation.

- **Genetic programming (GP)** evolves programs/expressions, classically as
  trees, so the search operates directly on expression structure.
- **Grammatical evolution (GE)** evolves a **linear integer chromosome** that a
  formal grammar *decodes* into an expression. This separates the search space
  (integers) from the solution space (expressions).

This repository uses a **GE-style fixed-length integer encoding**: each
candidate is a vector of 15 integer genes that a fixed grammar turns into an
arithmetic expression over the base measures. A standard generational genetic
algorithm (tournament selection, uniform crossover, point mutation, elitism)
does the searching.

The core GA loop:

```
initialise a population of random chromosomes
repeat for each generation:
    evaluate fitness of each chromosome      # decode -> expression -> Pearson
    keep the best (elitism)
    while population not full:
        parents <- tournament selection (size 5)
        child   <- uniform crossover(parents)
        mutate child
    population <- new population
```

## 4. The model in this repository

**Chromosome.** 15 integer genes laid out as operands (`A`) and operators (`B`):

```
A B A B A B A B A B A B A A A
0 1 2 3 4 5 6 7 8 9 ...     14
```

**Operand alphabet:** `a, b, c, d, 1, 0, 0.333, 0.666`, where `a, b, c, d` are
the four base similarity measures of a word pair. **Operator alphabet:**
`+  -  *  /  max  min  pow`.

**Decoding.** Genes 0,2,4,6,8,10,12 pick operands and 1,3,5,7,9,11 pick
operators, yielding a 7-operand / 6-operator infix expression — the
*interpretable core* the repository exports. (Genes 13–14 append two extra
operand tokens to the final operand; in the original encoding this perturbs the
last operand's value. The Python companion reproduces this faithfully but omits
it from the exported symbolic form — see the engine docstring.)

**Fitness.** Decode the chromosome, evaluate the expression for every word pair
(substituting the pair's base measures for `a, b, c, d`), and score the
**Pearson correlation** between the predicted scores and the human gold scores.
Higher is better.

A real evolved model on RG-65 (companion engine, seed 0):

```
max( ((((b + d) * c) * 0.333) / b) , (b / 1) )      ->  Pearson 0.87
```

You can reproduce and export this with `tutorials/01_quickstart.py`.

## 5. Transfer learning

**Transfer learning** reuses knowledge gained on a *source* task to help a
*target* task, instead of learning the target from scratch. In deep learning
this usually means fine-tuning pretrained neural weights — powerful, but heavy.

This repository transfers a **symbolic formula** instead of neural weights. It
implements two modes:

- **Mode 1 — warm-start adaptation.** Evolve a model on the source, then inject
  its best chromosome into the *initial population* of the target run. The target
  search starts from an already-good solution. *Observed (RG-65 → MC-30, mean of
  10 seeds):* the warm-started run is already at ≈0.84 Pearson at generation 1
  (vs ≈0.45 cold) and reaches a strong solution ~1.6× sooner; the gain in the
  *final* optimum is small (+0.001 ± 0.011) and seed/budget-dependent. So the
  dependable benefit here is **faster convergence**, not necessarily a better
  optimum (`tutorials/02_transfer_learning.py`).

- **Mode 2 — cross-corpus generalisation.** Apply the source model to the target
  with **no** further training. This measures how well a learned similarity
  *formula* generalises across corpora. *Observed:* the MC-30 formula scores
  ≈0.87 on RG-65 with zero adaptation (see the cross-corpus heatmap in
  [`figures/`](figures/)).

Why transfer a formula at all? Because it is **cheap** (no GPUs, no large
encoders), **portable** (15 integers), and **inspectable** (you can see exactly
what was reused).

## 6. Negative transfer

Transfer is not free lunch. **Negative transfer** occurs when reusing the source
makes the target *worse* than training from scratch. It typically arises when
the source and target disagree about the underlying concept — for instance a
source that rewards **relatedness** (WS-353) transferred to a target that demands
**genuine similarity** (SimLex-999).

This repository makes negative transfer **measurable**:

```python
res = transfer_experiment(source, target)
res.transfer_gain        # transfer_fitness - target_only_fitness
res.negative_transfer    # True if transfer_gain < 0
```

`tutorials/03_negative_transfer.py` scans every benchmark pair and flags the
negative cases. Studying *when* transfer helps vs. hurts — and *which* formula
components survive transfer — is exactly the kind of question this platform is
built to answer.

## 7. Evaluation metrics

Given predicted scores `ŷ` and human gold scores `y`:

- **Pearson correlation** — strength of the *linear* relationship. This is the
  GA's fitness function and the primary metric in word-similarity research.
- **Spearman correlation** — Pearson on the *ranks*; captures any *monotone*
  relationship and is robust to non-linear rescaling. Often the headline metric
  for ranking quality.
- **Mean squared error (MSE)** — average squared difference. Sensitive to
  *scale*: because the evolved formula optimises correlation, its raw output
  need not lie in `[0, 1]`, so MSE can be large even when correlation is high.
  Use MSE to reason about calibration, not ranking.

All three are available via `tlsymreg.metrics.all_metrics(pred, gold)`.

> **Pitfall.** Never report only MSE for these models; a model can correlate
> almost perfectly yet have large MSE simply because it is unscaled.

## 8. Reproducibility practice

Good empirical ML is reproducible. This repository encourages:

- **Fixed seeds.** `evolve(..., seed=0)` makes a run deterministic. (The original
  Java used an unseeded RNG; the Python companion adds seeding.)
- **Reporting variance.** Evolutionary methods are stochastic — report mean ± std
  over several seeds, not a single lucky run (exercise B3).
- **Stating the budget.** Always report `population_size` and `max_generations`;
  results change with the search budget.
- **Traceable artefacts.** The `results/` tables, the `docs/figures/` plots and
  the exported formulas are all regenerated from code by the same API, so any
  number can be traced back to a command.
- **Honest baselines.** Compare against the single best base measure *and* a
  least-squares linear combination before claiming the formula "wins". One
  command does this: `tlsymreg benchmark`. In our runs the evolved formula beats
  both on all four benchmarks (e.g. WS-353: 0.43 symbolic vs 0.39 linear vs 0.36
  best-single), which is the evidence that the non-linear `max`/`min`/`pow`
  operators earn their keep.

## 9. Worked walk-through

```python
from tlsymreg import data, evolve, GAConfig
from tlsymreg.transfer import transfer_experiment

# (a) Learn a formula on the source benchmark.
rg = data.load("rg")
src = evolve(rg, config=GAConfig(max_generations=120), seed=0)
print(src.formula.to_text())        # human-readable similarity model
print(src.best_fitness)             # Pearson on RG-65

# (b) Transfer it to a target and measure the effect.
mc = data.load("mc")
res = transfer_experiment(rg, mc, config=GAConfig(max_generations=120), seed=0)
print(res.summary())                # gain, cross-corpus, speed-up, negative?
```

From here, work through the [exercises](../tutorials/exercises.md) or plug in
your own benchmark (exercise B10) to evaluate *your* similarity method against
this platform.

---

### Further reading

- Semantic similarity: Mihalcea et al. (2006); Budanitsky & Hirst (2006);
  Pilehvar & Camacho-Collados (2019).
- Symbolic regression & GP: Koza (1992); La Cava et al. (2021).
- Grammatical evolution: Ryan, Collins & O'Neill (1998).
- Transfer learning: Pan & Yang (2010); Weiss, Khoshgoftaar & Wang (2016).
- This work: Martinez-Gil & Chaves-Gonzalez, *J. Intell. Fuzzy Syst.* 45(1),
  37–49 (2023). [DOI: 10.3233/JIFS-230141](https://doi.org/10.3233/JIFS-230141).
