#!/usr/bin/env python3
"""One-command benchmark: baselines vs. evolved symbolic models, with figure.

Examples
--------
    # Reuse the already-evolved symbolic models stored in results/benchmark.json
    # (fast, consistent with the rest of the repo) and draw the comparison figure:
    python python/scripts/run_benchmark.py --reuse-symbolic results/benchmark.json

    # Or evolve everything fresh (slower for the large corpora):
    python python/scripts/run_benchmark.py --evolve --generations 120

Outputs: results/comparison.csv, results/comparison.tex, results/baselines.csv,
results/benchmark_comparison.json and docs/figures/baselines_vs_symbolic.png.
"""

from __future__ import annotations

import argparse
import json
import os

from tlsymreg import baselines as bl
from tlsymreg import benchmark, data
from tlsymreg.ga import GAConfig, evolve, predict_all
from tlsymreg.metrics import all_metrics

NAMES = {"rg": "RG-65", "mc": "MC-30", "simlex": "SimLex-999", "ws353": "WS-353"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="rg,mc,simlex,ws353")
    ap.add_argument("--reuse-symbolic", default=None,
                    help="path to a benchmark.json with stored symbolic models")
    ap.add_argument("--evolve", action="store_true",
                    help="evolve symbolic models fresh instead of reusing")
    ap.add_argument("--generations", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--fig", default="docs/figures/baselines_vs_symbolic.png")
    args = ap.parse_args()
    keys = args.datasets.split(",")

    stored = {}
    if args.reuse_symbolic and not args.evolve:
        with open(args.reuse_symbolic) as f:
            stored = json.load(f).get("baseline", {})

    result = {"generations": args.generations, "seed": args.seed,
              "baselines": {}, "symbolic": {}, "comparison": {}}
    for k in keys:
        ds = data.load(k)
        result["baselines"][k] = bl.all_baselines(ds)
        best_name, best = bl.best_single_measure(ds)
        if args.evolve or k not in stored:
            r = evolve(ds, config=GAConfig(max_generations=args.generations), seed=args.seed)
            sym = all_metrics(predict_all(r.best_genes, ds), ds.gold)
        else:
            sym = {"pearson": stored[k]["pearson"], "spearman": stored[k]["spearman"],
                   "mse": stored[k]["mse"]}
        result["symbolic"][k] = sym
        result["comparison"][k] = {
            "pairs": len(ds), "best_single_measure": best_name,
            "best_single_pearson": round(best["pearson"], 4),
            "mean_pearson": round(result["baselines"][k]["mean"]["pearson"], 4),
            "max_pearson": round(result["baselines"][k]["max"]["pearson"], 4),
            "linear_pearson": round(result["baselines"][k]["linear"]["pearson"], 4),
            "symbolic_pearson": round(sym["pearson"], 4),
        }

    benchmark._write_tables(result, args.out, keys)
    print("Wrote tables to", args.out)
    for k in keys:
        c = result["comparison"][k]
        print(f"  {NAMES[k]:<12} best_single={c['best_single_pearson']:.3f} "
              f"linear={c['linear_pearson']:.3f} symbolic={c['symbolic_pearson']:.3f}")

    _figure(result, keys, args.fig)
    print("Wrote figure to", args.fig)


def _figure(result, keys, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    methods = [("best_single_pearson", "Best single measure"),
               ("linear_pearson", "Linear combination"),
               ("symbolic_pearson", "Symbolic (evolved)")]
    x = np.arange(len(keys))
    width = 0.26
    colors = ["#9ecae1", "#6baed6", "#ff7f0e"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for i, (field, label) in enumerate(methods):
        vals = [result["comparison"][k][field] for k in keys]
        ax.bar(x + (i - 1) * width, vals, width, label=label, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[k] for k in keys])
    ax.set_ylabel("Pearson correlation with human gold")
    ax.set_ylim(0, 1)
    ax.set_title("Does symbolic regression beat the simple baselines?")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    for i, (field, _) in enumerate(methods):
        for j, k in enumerate(keys):
            v = result["comparison"][k][field]
            ax.text(x[j] + (i - 1) * width, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


if __name__ == "__main__":
    main()
