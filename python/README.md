# tlsymreg — Python companion

A faithful, dependency-light Python port of the Java symbolic-regression engine
for **transfer learning of semantic similarity measures**. It makes the method
pip-installable, scriptable and notebook-friendly, and adds a CLI, reproducible
seeding, and formula exporters.

> The Java engine in [`../src/`](../src/) is the **canonical** reference cited by
> the paper. This package is a companion for reuse, teaching and prototyping.
> See [`../docs/concepts.md`](../docs/concepts.md) for the science.

## Install

```bash
cd python
pip install -e .            # core (NumPy only)
pip install -e ".[viz]"     # + Matplotlib for figures
pip install -e ".[test]"    # + pytest
```

## Python API

```python
from tlsymreg import data, evolve, GAConfig, predict_all
from tlsymreg.metrics import all_metrics
from tlsymreg.transfer import transfer_experiment

# 1) Evolve an interpretable model on a benchmark
rg = data.load("rg")
res = evolve(rg, config=GAConfig(max_generations=120), seed=0)
print(res.best_fitness)            # Pearson with human gold
print(res.formula.to_text())       # e.g. max((b + d) * c, a)
print(res.formula.to_latex())      # LaTeX
print(res.formula.to_json())       # text/latex/python/java + size/depth/ops

# 2) Transfer source -> target (Mode 1 + Mode 2)
mc = data.load("mc")
t = transfer_experiment(rg, mc, config=GAConfig(max_generations=120), seed=0)
print(t.summary())                 # gain, cross-corpus, speed-up, negative?
```

## Command-line interface

```bash
tlsymreg list                                   # available benchmarks
tlsymreg train --dataset rg --generations 120   # evolve + export a formula
tlsymreg transfer --source rg --target mc       # transfer experiment
tlsymreg evaluate --dataset rg --genes 1,0,3,2,2,2,6,3,1,4,1,3,4,5,3
tlsymreg benchmark --generations 120            # baselines vs. symbolic, all sets
tlsymreg train --dataset rg --json              # machine-readable output
```

Compare against fair baselines from Python:

```python
from tlsymreg import data, baselines
rg = data.load("rg")
print(baselines.best_single_measure(rg))   # ('d', {'pearson': 0.858, ...})
print(baselines.all_baselines(rg))          # single measures, mean, max, linear
```

## Package layout

| Module | Purpose |
|--------|---------|
| `data` | Load benchmarks; dataset registry |
| `expression` | Gene → expression encoding, parser/evaluator, `Formula` export |
| `ga` | Genetic algorithm (`evolve`, `GAConfig`, `RunResult`) |
| `metrics` | Pearson, Spearman, MSE |
| `transfer` | `transfer_experiment`, transfer gain, negative-transfer, speed-up |
| `baselines` | Single-measure, mean/max/min, linear-combination baselines |
| `benchmark` | One-command baselines-vs-symbolic runner (CSV/LaTeX/JSON) |
| `cli` | The `tlsymreg` command-line tool |

## Faithfulness & differences

The encoding, operator set, precedence, fitness and the two transfer modes mirror
the Java engine. Two deliberate, documented differences: the Python code uses
IEEE-754 floats (Java uses exact rationals; the gap is < 1e-12 and does not
affect correlations) and adds a reproducible RNG `seed`. See the docstrings in
`expression.py` and `ga.py`.

## Tests

```bash
pytest -q      # 23 tests covering encoding, metrics, GA and transfer
```
