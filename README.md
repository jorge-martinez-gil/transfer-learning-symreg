# Transfer Learning for Semantic Similarity Measures Based on Symbolic Regression

[![DOI:10.3233/JIFS-230141](https://img.shields.io/badge/DOI-10.3233%2FJIFS--230141-blue)](https://doi.org/10.3233/JIFS-230141)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Language: Java](https://img.shields.io/badge/Language-Java-orange.svg)](https://www.java.com)
[![Python package](https://img.shields.io/badge/Python-tlsymreg-blue.svg)](python/)
[![Tests](https://img.shields.io/badge/tests-23%20passing-brightgreen.svg)](python/tests/)

> **Learn interpretable formulas for semantic similarity, then transfer them
> across datasets — using symbolic regression and evolutionary computation
> instead of heavy neural fine-tuning.**

This is the open platform and reference implementation for the paper:

> **"Transfer learning for semantic similarity measures based on symbolic regression"**
> Jorge Martinez-Gil, Jose Manuel Chaves-Gonzalez
> *Journal of Intelligent & Fuzzy Systems* 45(1): 37–49 (2023) · [DOI: 10.3233/JIFS-230141](https://doi.org/10.3233/JIFS-230141)

**Keywords:** transfer learning semantic similarity · symbolic regression semantic
similarity · evolutionary computation semantic similarity · grammatical evolution ·
semantic textual similarity benchmark · automatic similarity measure learning ·
interpretable semantic similarity · negative transfer.

---

## 🌟 What problem does this solve?

Semantic similarity measures how alike two pieces of text are in meaning. State-
of-the-art neural measures are accurate but **opaque and expensive to retrain**.
This project takes a different route:

1. **Learn** a compact, **human-readable formula** that combines several base
   similarity measures (Jaccard, cosine, edit-distance variants, …) via
   **symbolic regression** — a genetic algorithm searching the space of
   arithmetic expressions.
2. **Transfer** the learned formula to a new dataset by transplanting its
   chromosome, instead of fine-tuning millions of neural weights.

The result is **interpretable**, runs on a CPU in seconds, and lets you study
*when, how and why* a similarity formula transfers across corpora — including
**negative transfer**.

![Transfer Learning Pipeline](transfer.png "Transfer Learning Pipeline")

### Why combine transfer learning and symbolic regression?

- **Interpretable:** the model is a short formula you can read, audit and publish
  — not a black box.
- **Cheap & portable:** transfer a 15-integer chromosome, not a neural encoder.
  No GPU required.
- **Insightful:** because the model is transparent, you can see exactly which
  components transfer well and diagnose negative transfer.

---

## ⚡ Two ways to use it

| | Canonical Java engine | Python companion (`tlsymreg`) |
|---|---|---|
| Location | [`src/`](src/) | [`python/`](python/) |
| Best for | Reproducing the paper's results | Learning, scripting, notebooks, CLI |
| Install | JDK 8+ | `pip install -e python` |

### Java (canonical)

```bash
javac -d bin src/symregression/*.java
java -cp bin symregression.GA
```

### Python (companion) — 30-second quickstart

```bash
cd python && pip install -e .          # NumPy-only core
```

```python
from tlsymreg import data, evolve, GAConfig
res = evolve(data.load("rg"), config=GAConfig(max_generations=120), seed=0)
print(res.best_fitness)        # Pearson with human judgements, e.g. 0.87
print(res.formula.to_text())   # e.g. max((((b + d) * c) * 0.333) / b, b / 1)
```

…or from the command line:

```bash
tlsymreg train --dataset rg --generations 120
tlsymreg transfer --source rg --target mc
tlsymreg benchmark                 # baselines vs. symbolic, all datasets
```

### Reproducible environment (Docker / Make)

```bash
docker build -t tlsymreg .         # bundles the Java engine + Python companion
docker run --rm tlsymreg tlsymreg benchmark
# or, locally:
make install && make test && make bench
```

---

## 🎓 Tutorials & learning

Executable, classroom-ready material — see [`tutorials/`](tutorials/):

- **[Tutorial 1 — Quickstart](tutorials/01_quickstart.py)**: evolve and export an
  interpretable similarity formula. ([notebook](tutorials/01_quickstart.ipynb))
- **[Tutorial 2 — Transfer learning](tutorials/02_transfer_learning.py)**:
  warm-start a target from a source; measure transfer gain and speed-up.
- **[Tutorial 3 — Negative transfer](tutorials/03_negative_transfer.py)**: detect
  when transfer hurts.
- **[Exercises](tutorials/exercises.md)** for NLP / evolutionary-computation / ML
  courses.

Conceptual docs: **[Concepts (lecture-ready)](docs/concepts.md)** ·
**[Glossary](docs/glossary.md)** · **[FAQ](docs/faq.md)** ·
**[Troubleshooting](docs/troubleshooting.md)**.

---

## 📊 Reproducible results

All tables and figures are **generated from code** (single seed; see
[`results/README.md`](results/README.md) for commands and the integrity note —
these are companion reproductions, not the paper's exact figures).

**Per-dataset interpretable models** (Pearson with human gold):

| Dataset | Pairs | Pearson | Spearman | Formula size |
|---------|------:|--------:|---------:|-------------:|
| RG-65 | 65 | 0.872 | 0.799 | 13 |
| MC-30 | 30 | 0.859 | 0.803 | 13 |
| SimLex-999 | 666 | 0.624 | 0.604 | 13 |
| WS-353 | 348 | 0.430 | 0.407 | 13 |

**Does symbolic regression beat the simple baselines?** Yes — on every
benchmark the evolved formula beats both the best single base measure and a
least-squares *linear* combination of all four measures (one command:
`tlsymreg benchmark` or `make bench`):

| Dataset | Best single | Linear combo | **Symbolic** |
|---------|------------:|-------------:|-------------:|
| RG-65 | 0.858 | 0.868 | **0.872** |
| MC-30 | 0.836 | 0.837 | **0.859** |
| SimLex-999 | 0.601 | 0.621 | **0.624** |
| WS-353 | 0.361 | 0.392 | **0.430** |

![Baselines vs. symbolic](docs/figures/baselines_vs_symbolic.png)

**Warm-start transfer begins higher and converges faster** (mean ± s.d. over 10
seeds; at generation 1 the warm start is already at ≈0.84 Pearson vs ≈0.45 for
the cold start, reaching a strong solution ~1.6× sooner):

![Warm-start convergence RG-65 → MC-30](docs/figures/convergence_transfer_rg_to_mc.png)

**Cross-corpus generalisation** (apply a source formula to a target, no retraining):

![Cross-corpus transfer heatmap](docs/figures/transfer_heatmap.png)

---

## 🔑 Key contributions

1. **Symbolic regression for similarity** — individuals encode arithmetic
   expressions over base similarity scores `{a, b, c, d}` combined with
   `{+, −, ×, ÷, max, min, pow}`.
2. **Warm-start transfer (Mode 1)** — the fittest source model seeds the target's
   initial population for faster, better adaptation.
3. **Cross-corpus transfer (Mode 2)** — apply a learned formula to another
   benchmark with zero adaptation.
4. **Negative-transfer analysis** — measure transfer gain and flag when transfer
   hurts.
5. **Standard benchmark suite** — RG-65, MC-30, SimLex-999 and WS-353, the
   classic word-similarity evaluation sets.

---

## 🗂️ Repository structure

```
transfer-learning-symreg/
├── src/symregression/      # Canonical Java engine (cited by the paper)
├── python/                 # Python companion package `tlsymreg` (+ tests, CLI)
│   ├── src/tlsymreg/        #   data, expression, ga, metrics, transfer,
│   │                        #   baselines, benchmark, cli
│   └── scripts/             #   run_benchmark.py (one-command benchmark + figure)
├── data/                   # Benchmarks: gold in col 0, base measures cols 1–4
├── tutorials/              # Executable tutorials, notebook, exercises
├── docs/                   # Concepts, glossary, FAQ, troubleshooting, figures
├── results/                # Auto-generated CSV / LaTeX / JSON + reproduction guide
├── Dockerfile, Makefile    # Reproducible environment + common tasks
└── transfer.png            # Pipeline illustration
```

---

## ❓ How do I…

**…run a new transfer experiment?**

```python
from tlsymreg import data, GAConfig
from tlsymreg.transfer import transfer_experiment
res = transfer_experiment(data.load("rg"), data.load("mc"),
                          config=GAConfig(max_generations=120), seed=0)
print(res.summary())   # transfer_gain, cross_corpus, speedup, negative_transfer
```

**…evaluate a new similarity measure?** Format your scores like `data/` (human
gold in column 0, up to four base measures in columns 1–4, values in `[0, 1]`),
register it in `DATASETS` (`python/src/tlsymreg/data.py`), then `data.load("yours")`
and `evolve(...)`. See exercise B10.

**…export a learned formula?**

```python
f = res.transfer.formula
f.to_text(); f.to_latex(); f.to_python(); f.to_java(); f.to_json()
```

**…reproduce the published results?** Use the Java engine
(`java -cp bin symregression.GA`); for the companion reproductions see
[`results/README.md`](results/README.md).

---

## 📊 Benchmark datasets

| Dataset | Pairs | Captures | Reference |
|---------|------:|----------|-----------|
| RG-65 | 65 | similarity | Rubenstein & Goodenough (1965) |
| MC-30 | 30 | similarity | Miller & Charles (1991) |
| SimLex-999 | 999 | genuine similarity | Hill et al. (2015) |
| WS-353 | 353 | similarity + relatedness | Finkelstein et al. (2001) |

All scores are normalised to `[0, 1]` and stored in `data/`. Each row holds
several base similarity scores followed by (here, preceded by) the human gold
value; the loader uses column 0 as gold and columns 1–4 as the variables
`a, b, c, d`.

---

## 📐 Method at a glance

```
Chromosome: [ g0, g1, …, g14 ]  (15 integer genes; grammatical-evolution style)
  ├─ operand genes → {a, b, c, d, 1, 0, 0.333, 0.666}
  └─ operator genes → {+, −, ×, ÷, max, min, pow}

GA: population 25 · max generations 300 · uniform crossover 0.70
    mutation 0.20 · tournament (size 5) + elitism
Fitness: Pearson correlation between the formula output and human judgements
```

See [`docs/concepts.md`](docs/concepts.md) for the full explanation.

---

## 📚 Citation

If you use this code, data preparation, or build upon this work, please cite:

```bibtex
@article{MartinezGil2023transfer,
  author    = {Jorge Martinez-Gil and Jose Manuel Chaves-Gonzalez},
  title     = {Transfer learning for semantic similarity measures based on symbolic regression},
  journal   = {Journal of Intelligent \& Fuzzy Systems},
  volume    = {45},
  number    = {1},
  pages     = {37--49},
  year      = {2023},
  doi       = {10.3233/JIFS-230141},
  url       = {https://doi.org/10.3233/JIFS-230141}
}
```

---

## 🤝 Contributing

Contributions that add datasets, baselines, visualisations or tutorials are very
welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and the
[issue templates](.github/ISSUE_TEMPLATE/). Please follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## 🔗 Related work

- **Semantic similarity & NLP:** Mihalcea et al. (2006); Budanitsky & Hirst
  (2006); Pilehvar & Camacho-Collados (2019).
- **Symbolic regression & genetic programming:** Koza (1992); La Cava et al.
  (2021).
- **Transfer learning:** Pan & Yang (2010); Weiss et al. (2016).

## 📄 License

Released under the [MIT License](LICENSE).
