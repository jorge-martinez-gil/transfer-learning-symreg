# Frequently Asked Questions

### What problem does this repository solve?

It learns **interpretable formulas** for **semantic similarity** by combining
several base similarity measures, and it studies **when, how and why** such
formulas **transfer** across datasets — without retraining large neural models.

### Why combine transfer learning with symbolic regression?

Because it gives you the reuse benefits of transfer learning while keeping the
result **transparent and cheap**. Instead of fine-tuning millions of neural
weights, you transfer a 15-integer chromosome that decodes into a short, readable
formula. It runs on a CPU in seconds.

### Is this a neural / embedding method?

No. The model is a symbolic arithmetic expression over base similarity scores,
evolved by a genetic algorithm. You can feed it scores produced by *any* upstream
method (lexical, ontology-based, or neural embeddings) as the base measures.

### What are the variables `a, b, c, d`?

The four base similarity measures of a word pair (columns 1–4 of each data file).
Column 0 is the human gold score. The paper combines measures such as Jaccard,
cosine and edit-distance variants; the data files store their normalised scores.

### Java or Python — which should I use?

The **Java** engine in `src/` is the canonical reference implementation used in
the paper. The **Python** package in `python/` (`tlsymreg`) is a faithful
companion that is easier to install, scriptable, notebook-friendly, and adds a
CLI, seeding and exporters. Use Python to learn and prototype; cite the paper for
published numbers.

### Do the Python results match the paper exactly?

Not necessarily. The companion uses floating-point arithmetic (the Java uses
exact rationals) and the tutorials use reduced generation counts and a single
seed for speed. Results also depend on `population_size`, `max_generations` and
the RNG seed. The companion is a runnable *illustration*; the paper reports the
canonical results.

### How do I reproduce the figures and tables?

They are generated from code. See [`../results/README.md`](../results/README.md)
for the exact commands; the artefacts land in `results/` and `docs/figures/`.

### How do I run a transfer experiment on my own dataset?

Format it like the files in `data/` (gold in column 0, base measures in columns
1–4, comma-separated, values in `[0, 1]`), register it in `DATASETS`
(`python/src/tlsymreg/data.py`), then call
`transfer_experiment(source, your_dataset)`. See exercise B10.

### How do I export a learned formula?

```python
f = result.formula
f.to_text(); f.to_latex(); f.to_python(); f.to_java(); f.to_json()
```

### Why is MSE large when correlation is high?

The formula optimises *correlation*, so its raw output is not constrained to
`[0, 1]`. MSE penalises scale, so it can be large even for an excellent ranker.
Judge ranking quality by Pearson/Spearman, not MSE.

### How does it compare to simple baselines?

Run `tlsymreg benchmark` (or `make bench`). It computes each base measure on its
own, their mean/max/min, and a least-squares linear combination, then the evolved
symbolic model. In our runs the symbolic model beats all of them on every
benchmark — modestly on the easy sets, more clearly on the hard WS-353 (0.43 vs
0.39 linear). Baselines are in-sample, matching the GA's in-sample fitness.

### What is "negative transfer" and how do I detect it?

It is when warm-starting from a source makes the target *worse* than training
from scratch. Check `res.negative_transfer` / `res.transfer_gain` from
`transfer_experiment`, or run `tutorials/03_negative_transfer.py`.

### Is the method deterministic?

In Python, yes when you pass a fixed `seed`. Evolutionary search is otherwise
stochastic; report mean ± std across seeds.

### How do I cite this work?

See the **Citation** section of the [main README](../README.md). Please cite the
*Journal of Intelligent & Fuzzy Systems* (2023) paper.

### How can I contribute?

See [`../CONTRIBUTING.md`](../CONTRIBUTING.md). New datasets, baselines,
visualisations and tutorials are especially welcome.
