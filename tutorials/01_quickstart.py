"""Tutorial 1 -- Quickstart: evolve an interpretable similarity formula.

Goal
----
Discover, on the RG-65 word-similarity benchmark, a *symbolic* formula that
combines four base similarity measures (a, b, c, d) so that its output
correlates with human similarity judgements -- then read the formula in plain
maths, LaTeX and Python.

Run
---
    cd python && pip install -e .          # once
    python ../tutorials/01_quickstart.py

Everything here uses only the public ``tlsymreg`` API.
"""

from tlsymreg import GAConfig, data, evolve, predict_all
from tlsymreg.metrics import all_metrics


def main() -> None:
    # 1) Load a benchmark. Column 0 is the human gold score; columns 1-4 are the
    #    base measures exposed to the model as the variables a, b, c, d.
    rg = data.load("rg")
    print(f"Loaded {rg.name}: {len(rg)} word pairs "
          f"(gold range {rg.gold.min():.2f}..{rg.gold.max():.2f})")

    # 2) Evolve a symbolic model. Fitness = Pearson(model output, human gold).
    #    A fixed seed makes the run fully reproducible.
    cfg = GAConfig(max_generations=120, population_size=25)
    result = evolve(rg, config=cfg, seed=0)

    # 3) Inspect the result.
    metrics = all_metrics(predict_all(result.best_genes, rg), rg.gold)
    print(f"\nBest training Pearson : {result.best_fitness:.4f}")
    print(f"Spearman / MSE        : {metrics['spearman']:.4f} / {metrics['mse']:.4f}")
    print(f"Unique evaluations    : {result.evaluations}  "
          f"(runtime {result.runtime_s:.1f}s)")

    # 4) The evolved model is a transparent formula -- not a black box.
    f = result.formula
    print("\nEvolved formula (interpretable symbolic core):")
    print(f"  text   : {f.to_text()}")
    print(f"  LaTeX  : {f.to_latex()}")
    print(f"  Python : {f.to_python()}")
    print(f"  Java   : {f.to_java()}")
    print(f"  size={f.size()} depth={f.depth()} operators={f.operators_used()}")

    # 5) The chromosome (15 integer genes) is the portable artefact you can
    #    transfer to another dataset -- see tutorial 2.
    print(f"\nChromosome (transfer this!): {result.best_genes}")


if __name__ == "__main__":
    main()
