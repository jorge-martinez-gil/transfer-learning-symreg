# Results — reproducible benchmark artefacts

Everything in this folder is **generated from code** by the `tlsymreg` Python
companion. No number here is hand-edited.

> **Integrity note.** These are reproductions produced by the Python companion at
> the (reduced) generation counts and single seed stated below — **not** the
> exact figures from the paper, which uses the canonical Java engine. Treat them
> as a runnable illustration; cite the
> [paper](https://doi.org/10.3233/JIFS-230141) for the published results.

## Files

| File | Contents |
|------|----------|
| `benchmark.json` | Everything: baselines, exported formulas, best genes, cross-corpus matrix, transfer summaries |
| `benchmark_baseline.csv` | Per-dataset model quality |
| `benchmark_baseline.tex` | The same table as a LaTeX `tabular` |
| `benchmark_transfer.csv` | Source → target transfer experiments |
| `cross_corpus_matrix.csv` | 4×4 cross-corpus Pearson matrix |
| `comparison.csv` / `comparison.tex` | Baselines vs. symbolic (per dataset) |
| `baselines.csv` | Every baseline (single measures, mean, max, min, linear) |
| `benchmark_comparison.json` | Full baselines + symbolic dump |
| `../docs/figures/convergence_transfer_rg_to_mc.png` | Warm-start convergence |
| `../docs/figures/transfer_heatmap.png` | Cross-corpus generalisation heatmap |
| `../docs/figures/baselines_vs_symbolic.png` | Baselines vs. symbolic bar chart |

## How to reproduce

From the repository root, with the package importable
(`pip install -e python` or `export PYTHONPATH=python/src`) and
`export TLSYMREG_DATA=$PWD/data`:

```bash
# Per-dataset baselines (seed 0)
tlsymreg train --dataset rg     --generations 150 --json
tlsymreg train --dataset mc     --generations 150 --json
tlsymreg train --dataset simlex --generations 60  --json
tlsymreg train --dataset ws353  --generations 60  --json

# Transfer experiments (seed 0)
tlsymreg transfer --source rg --target mc    --generations 120 --json
tlsymreg transfer --source mc --target rg    --generations 120 --json
tlsymreg transfer --source rg --target ws353 --generations 70  --json
```

The figures and combined JSON are produced by the helper scripts referenced in
the repository (single seed, settings as above).

## Baselines vs. symbolic (one command)

```bash
tlsymreg benchmark --generations 120          # evolve fresh + write tables
python python/scripts/run_benchmark.py \       # reuse stored models + draw figure
    --reuse-symbolic results/benchmark.json
```

The evolved symbolic model beats the best single base measure and a least-squares
linear combination on every benchmark (Pearson):

| Dataset | Best single | Mean | Max | Linear | **Symbolic** |
|---------|------------:|-----:|----:|-------:|-------------:|
| RG-65 | 0.858 | 0.852 | 0.855 | 0.868 | **0.872** |
| MC-30 | 0.836 | 0.808 | 0.788 | 0.837 | **0.859** |
| SimLex-999 | 0.601 | 0.619 | 0.596 | 0.621 | **0.624** |
| WS-353 | 0.361 | 0.375 | 0.360 | 0.392 | **0.430** |

Baselines are in-sample (the GA's fitness is in-sample too, so this is
apples-to-apples). The base measures are taken as given; this compares the
*combination* strategy.

## Snapshot of the current results

**Per-dataset models** (Pearson with human gold; companion engine, seed 0):

| Dataset | Pairs | Pearson | Spearman | MSE | Size | Generations |
|---------|------:|--------:|---------:|----:|-----:|------------:|
| RG-65 | 65 | 0.872 | 0.799 | 0.044 | 13 | 150 |
| MC-30 | 30 | 0.859 | 0.803 | 0.192 | 13 | 150 |
| SimLex-999 | 666 | 0.624 | 0.604 | 1.206 | 13 | 60 |
| WS-353 | 348 | 0.430 | 0.407 | 0.356 | 13 | 60 |

**Cross-corpus generalisation** (Pearson; rows = source formula, cols = target):

| source ↓ / target → | RG-65 | MC-30 | SimLex-999 | WS-353 |
|---|---:|---:|---:|---:|
| RG-65 | 0.872 | 0.833 | 0.604 | 0.377 |
| MC-30 | 0.867 | 0.859 | 0.594 | 0.346 |
| SimLex-999 | 0.822 | 0.729 | 0.624 | 0.349 |
| WS-353 | 0.816 | 0.814 | 0.564 | 0.430 |

**Warm-start transfer** (Mode 1), averaged over seeds (see
`transfer_multiseed.json`):

| Source → Target | Seeds | Mean target-only | Mean transfer | Mean gain | % positive | Median speed-up |
|---|---:|---:|---:|---:|---:|---:|
| RG-65 → MC-30 | 10 | 0.864 | 0.865 | +0.001 ± 0.011 | 60% | 1.57× |
| MC-30 → RG-65 | 8 | 0.871 | 0.872 | +0.002 ± 0.002 | 88% | 1.0× |

The dependable benefit of transfer here is **faster convergence**, not a larger
final optimum: the warm-started run starts at ≈0.84 Pearson at generation 1
(inheriting the source model) versus ≈0.45 for the cold start, reaching a strong
solution in far fewer generations. Final-optimum gains are small and
seed/budget-dependent — always report variance over seeds (a single run can show
positive *or* negative transfer).

MSE is computed on the model's raw (unscaled) output, so it can be large even at
high correlation; judge ranking quality by Pearson/Spearman.
