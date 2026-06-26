# Tutorials

Hands-on, **executable** tutorials for transfer learning of semantic similarity
measures with symbolic regression. Every script uses only the public
`tlsymreg` Python API (the [Python companion](../python/) to the reference Java
engine) and runs in seconds to a couple of minutes on a laptop — no GPU, no
neural networks.

## Setup

```bash
cd python
pip install -e .          # installs the `tlsymreg` package and `tlsymreg` CLI
cd ..
python tutorials/01_quickstart.py
```

## The tutorials

| # | File | What you learn | Runtime* |
|---|------|----------------|----------|
| 1 | [`01_quickstart.py`](01_quickstart.py) | Evolve an interpretable similarity formula on RG-65 and export it to text / LaTeX / Python / Java | ~6 s |
| 2 | [`02_transfer_learning.py`](02_transfer_learning.py) | Warm-start a target (MC-30) from a source (RG-65); measure transfer gain, cross-corpus generalisation and convergence speed-up | ~20 s |
| 3 | [`03_negative_transfer.py`](03_negative_transfer.py) | Scan all benchmark pairs and detect **negative transfer** | ~3 min |
| — | [`01_quickstart.ipynb`](01_quickstart.ipynb) | The quickstart as a Jupyter notebook | — |
| — | [`exercises.md`](exercises.md) | Graded exercises for classroom / self-study | — |

*Indicative, single CPU core, default generation counts.*

## What "real results" look like

The figures and tables in [`../results/`](../results/) and
[`../docs/figures/`](../docs/figures/) were produced by these exact APIs and are
fully reproducible (fixed seed `0`). A representative run:

**Per-dataset models** (Pearson correlation with human judgements; companion
engine, settings noted):

| Dataset | Pairs | Pearson | Spearman | Formula size | Generations |
|---------|------:|--------:|---------:|-------------:|------------:|
| RG-65 | 65 | 0.872 | 0.799 | 13 | 150 |
| MC-30 | 30 | 0.859 | 0.803 | 13 | 150 |
| SimLex-999 | 666 | 0.624 | 0.604 | 13 | 60 |
| WS-353 | 348 | 0.430 | 0.407 | 13 | 60 |

**Warm-start transfer** (Mode 1), averaged over multiple seeds:

| Source → Target | Seeds | Mean target-only | Mean transfer | Mean gain | % seeds positive | Median speed-up |
|-----------------|------:|-----------------:|--------------:|----------:|-----------------:|----------------:|
| RG-65 → MC-30 | 10 | 0.864 | 0.865 | +0.001 ± 0.011 | 60% | 1.57× |
| MC-30 → RG-65 | 8 | 0.871 | 0.872 | +0.002 ± 0.002 | 88% | 1.0× |

The robust effect is on **convergence, not the final optimum**: at generation 1
the warm-started run is already at ≈0.84 Pearson (it inherits the source model),
versus ≈0.45 for the cold start — so it reaches a strong solution far sooner
(median ~1.6× fewer generations). Final-optimum gains are small and depend on the
search budget and seed (see the variance band below).

![Warm-start convergence](../docs/figures/convergence_transfer_rg_to_mc.png)

> **Scientific integrity note.** These are *reproductions* produced by the
> Python companion at the stated (reduced) generation counts, averaged over the
> seeds shown — they are **not** the exact figures reported in the paper, which
> uses the canonical Java engine and the protocol described there. Numbers vary
> with generations, seed and population size. Treat them as a runnable
> illustration of the method, and cite the
> [paper](https://doi.org/10.3233/JIFS-230141) for the published results.
