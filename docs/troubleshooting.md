# Troubleshooting

Common issues and fixes. If none of these help, open an
[issue](https://github.com/jorge-martinez-gil/transfer-learning-symreg/issues)
using the bug-report template.

## Installation (Python)

**`pip install -e .` fails / wrong directory.**
Run it from inside the `python/` folder (where `pyproject.toml` lives):

```bash
cd python
pip install -e .
```

**`ModuleNotFoundError: No module named 'tlsymreg'`.**
Either install the package (above) or set `PYTHONPATH` to the source dir:

```bash
export PYTHONPATH=python/src   # Windows: set PYTHONPATH=python\src
```

**`numpy` not found.** `pip install numpy`. For the optional plotting in the
results scripts: `pip install matplotlib` (or `pip install -e ".[viz]"`).

## Data loading

**`FileNotFoundError: Could not locate the data/ directory`.**
The loader searches upward from the package for a `data/` folder. If you moved
things, point it explicitly:

```bash
export TLSYMREG_DATA=/path/to/transfer-learning-symreg/data
```

or in code: `data.load("rg", data_dir="/path/to/data")`.

**A dataset has fewer rows than expected.** Rows that do not have 8 or 9
comma-separated columns, or whose first five columns are not numeric, are skipped
(this mirrors the Java loader). RG-65 → 65 rows, MC-30 → 30, WS-353 → 348,
SimLex-999 → 666 usable rows.

## Running experiments

**It is slow on SimLex-999 / WS-353.** These are the largest benchmarks and pure
Python evaluation is the bottleneck. Reduce `max_generations` or
`population_size` while prototyping, and use the canonical Java engine for large
sweeps. Fitness is cached per chromosome, so duplicate candidates are free.

**Results change between runs.** Evolutionary search is stochastic. Pass a fixed
`seed` for determinism, and report mean ± std across several seeds for
publication.

**`RuntimeWarning: overflow encountered`.** Harmless. Some pathological
chromosomes produce huge intermediate values; the engine treats those as
undefined (fitness 0), exactly like the reference Java code.

## Formula export

**`to_text()` raises on hand-made genes.** Genes must be 15 integers. Operand
genes are taken mod 8 and operator genes mod 7, so any integers are accepted, but
the list length must be exactly 15.

**The exported formula looks shorter than 15 genes.** Intentional: the exported
*symbolic core* covers genes 0–12 (a well-formed 7-operand / 6-operator
expression). Genes 13–14 only perturb the final operand during numeric
evaluation and are documented in the engine, not shown in the symbolic form.

## Java engine

**`javac: command not found`.** Install a JDK (Java 8+). Compile and run from the
repository root:

```bash
javac -d bin src/symregression/*.java
java -cp bin symregression.GA
```

**Different numbers than the Python companion.** Expected: the Java engine uses
exact rational arithmetic and an unseeded RNG. The two implementations agree on
the method, not bit-for-bit on a single stochastic run.
