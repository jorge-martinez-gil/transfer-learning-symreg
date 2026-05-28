# Transfer Learning for Semantic Similarity Measures Based on Symbolic Regression

[![DOI:10.3233/JIFS-230141](https://img.shields.io/badge/DOI-10.3233%2FJIFS--230141-blue)](https://doi.org/10.3233/JIFS-230141)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Java](https://img.shields.io/badge/Language-Java-orange.svg)](https://www.java.com)

> **Published in** *Journal of Intelligent & Fuzzy Systems*, Vol. 45, No. 1, pp. 37–49, 2023.

---

## 🌟 Overview

This repository contains the reference implementation for the paper:

> **"Transfer learning for semantic similarity measures based on symbolic regression"**  
> Jorge Martinez-Gil, Jose Manuel Chaves-Gonzalez  
> *J. Intell. Fuzzy Syst.* 45(1): 37–49 (2023) · [DOI: 10.3233/JIFS-230141](https://doi.org/10.3233/JIFS-230141)

We propose a novel **transfer learning strategy** for semantic similarity that avoids the prohibitive cost of retraining from scratch. The core idea is to evolve compact, interpretable similarity models via **symbolic regression** (a genetic algorithm) on a *source* dataset, then transplant the best-found individual directly into the initial population of a *target* problem. This brings two concrete benefits:

- **Accelerated convergence** — the transplanted individual acts as a warm-start seed, dramatically reducing the generations needed to reach high fitness on a new dataset.
- **Knowledge reuse without neural overhead** — instead of fine-tuning large neural encoders, we transfer a lightweight symbolic expression, making the approach applicable even in resource-constrained settings.

![Transfer Learning Pipeline](transfer.png "Transfer Learning Pipeline")

---

## 🔑 Key Contributions

1. **Symbolic regression for similarity**: Individuals encode mathematical expressions over several fundamental similarity scores (Jaccard, cosine, edit-distance variants, etc.), combined through operators `{+, −, ×, ÷, max, min, pow}`.
2. **Warm-start transfer**: The fittest symbolic model learned on a source corpus is injected into the initial population of any target corpus, enabling fast adaptation.
3. **Two transfer modes**:
   - *Mode 1* — faster convergence: the transplanted gene accelerates training on a new dataset.
   - *Mode 2* — cross-corpus generalisation: train on one benchmark, validate directly on another.
4. **Evaluation on four established benchmarks**: RG-65, MC-30, SimLex-999, and WS-353 — the standard evaluation suite for word-similarity research.

---

## 🗂️ Repository Structure

```
transfer-learning-symreg/
├── src/symregression/
│   ├── GA.java            # Entry point — runs training + transfer scenarios
│   ├── Algorithm.java     # Genetic operators (crossover, mutation, tournament selection)
│   ├── Model.java         # Symbolic expression evaluator & fitness bookkeeping
│   ├── FitnessCalc.java   # Fitness function (Pearson-based correlation with human judgements)
│   ├── Individual.java    # Chromosome representation (15-gene integer encoding)
│   ├── Population.java    # Population management
│   ├── Pair.java          # Data pair utilities
│   └── BigRational.java   # Exact rational arithmetic for expression evaluation
├── data/
│   ├── rg.txt             # Rubenstein & Goodenough (RG-65) benchmark
│   ├── mc.txt             # Miller & Charles (MC-30) benchmark
│   ├── simlex.txt         # SimLex-999 benchmark
│   └── ws353.txt          # WordSimilarity-353 benchmark
└── bin/                   # Compiled class files
```

---

## ⚙️ Requirements & Setup

- **Java 8+** (standard JDK, no external dependencies)

**Compile:**
```bash
javac -d bin src/symregression/*.java
```

**Run:**
```bash
java -cp bin symregression.GA
```

---

## 🚀 Usage & Reproducibility

`GA.java` demonstrates three scenarios out of the box:

```java
// 1. Train a symbolic model on RG-65 (source domain)
loadData("data/rg.txt");
Population myPop = initializePopulation(25);
evolvePopulation(myPop);
int[] transferGene = Model.getBestTrainingSolution();

// 2. Mode 1 — Transplant gene to MC-30 to accelerate training
loadData("data/mc.txt");
Population myPop2 = initializePopulation(25, transferGene);
evolvePopulation(myPop2);

// 3. Mode 2 — Train on RG-65, validate directly on MC-30 (cross-corpus transfer)
loadData("data/rg.txt", "data/mc.txt");
Population myPop3 = initializePopulation(25, transferGene);
evolvePopulation(myPop3);
```

Each run prints per-generation training and validation fitness, allowing easy comparison of convergence speed with and without the transferred seed.

---

## 📊 Benchmark Datasets

| Dataset | Pairs | Reference |
|---------|-------|-----------|
| RG-65 | 65 | Rubenstein & Goodenough (1965) |
| MC-30 | 30 | Miller & Charles (1991) |
| SimLex-999 | 999 | Hill et al. (2015) |
| WS-353 | 353 | Finkelstein et al. (2001) |

All datasets are normalised to [0, 1] and stored in `data/`. Each row contains the scores from several base similarity measures followed by the human-annotated ground-truth value.

---

## 📐 Method at a Glance

```
Chromosome: [ g0, g1, …, g14 ]  (15 integer genes)
  ├─ Genes 0–7   → operands  ∈ {a, b, c, d, 1, 0, 0.333, 0.666}
  └─ Genes 8–14  → operators ∈ {+, −, ×, ÷, max, min, pow}

GA parameters:
  Population size : 25
  Max generations : 300
  Crossover rate  : 0.70  (uniform crossover)
  Mutation rate   : 0.20
  Selection       : tournament (size 5) + elitism
```

The symbolic expression encoded by each individual is evaluated using exact rational arithmetic (`BigRational`), then scored by computing the Pearson correlation between predicted and human-judged similarity values.

---

## 📚 Citation

If you use this code or build upon this work, please cite:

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

## 🔗 Related Work

This work sits at the intersection of three active research areas:

- **Semantic similarity & NLP**: Mihalcea et al. (2006), Budanitsky & Hirst (2006), Pilehvar & Camacho-Collados (2019)
- **Symbolic regression & genetic programming**: Koza (1992), La Cava et al. (2021)
- **Transfer learning**: Pan & Yang (2010), Weiss et al. (2016)

---

## 📄 License

This project is released under the [MIT License](LICENSE).