"""Command-line interface for tlsymreg.

Examples
--------
    tlsymreg list
    tlsymreg train --dataset rg --generations 100 --seed 0
    tlsymreg transfer --source rg --target mc --generations 100
    tlsymreg evaluate --dataset rg --genes 0,2,1,3,4,0,2,1,4,5,6,0,2,4,5
    tlsymreg benchmark --generations 120
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__, data
from .ga import GAConfig, evolve
from .metrics import all_metrics
from .transfer import transfer_experiment


def _add_ga_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--generations", type=int, default=300, help="max generations")
    p.add_argument("--population", type=int, default=25, help="population size")
    p.add_argument("--crossover", type=float, default=0.7, help="crossover rate")
    p.add_argument("--mutation", type=float, default=0.2, help="mutation rate")
    p.add_argument("--tournament", type=int, default=5, help="tournament size")
    p.add_argument("--seed", type=int, default=0, help="RNG seed")
    p.add_argument("--data-dir", default=None, help="path to the data/ folder")


def _config(args: argparse.Namespace) -> GAConfig:
    return GAConfig(
        population_size=args.population,
        max_generations=args.generations,
        crossover_rate=args.crossover,
        mutation_rate=args.mutation,
        tournament_size=args.tournament,
    )


def cmd_list(args: argparse.Namespace) -> int:
    print(f"{'key':<8} {'name':<12} {'pairs':>6}  reference")
    print("-" * 56)
    for key, meta in data.DATASETS.items():
        print(f"{key:<8} {meta['name']:<12} {meta['pairs']:>6}  {meta['reference']}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .ga import predict_all
    ds = data.load(args.dataset, args.data_dir)
    result = evolve(ds, config=_config(args), seed=args.seed, verbose=args.verbose)
    preds = predict_all(result.best_genes, ds)
    metrics = all_metrics(preds, ds.gold)
    out = {
        "dataset": ds.key,
        "pairs": len(ds),
        "best_fitness_pearson": round(result.best_fitness, 4),
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "generations": result.generations,
        "evaluations": result.evaluations,
        "runtime_s": round(result.runtime_s, 3),
        "formula": result.formula.to_json(),
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        f = result.formula
        print(f"Dataset      : {ds.name} ({len(ds)} pairs)")
        print(f"Best Pearson : {result.best_fitness:.4f}")
        print(f"Spearman/MSE : {metrics['spearman']:.4f} / {metrics['mse']:.4f}")
        print(f"Runtime      : {result.runtime_s:.2f}s "
              f"({result.evaluations} unique evaluations)")
        print(f"Formula      : {f.to_text()}")
        print(f"  LaTeX      : {f.to_latex()}")
        print(f"  Python     : {f.to_python()}")
        print(f"  size/depth : {f.size()}/{f.depth()}  ops={f.operators_used()}")
    return 0


def cmd_transfer(args: argparse.Namespace) -> int:
    source = data.load(args.source, args.data_dir)
    target = data.load(args.target, args.data_dir)
    res = transfer_experiment(source, target, config=_config(args), seed=args.seed)
    summary = res.summary()
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Transfer {source.name} -> {target.name}")
        print("-" * 40)
        for k, v in summary.items():
            print(f"  {k:<22}: {v}")
        if res.negative_transfer:
            print("  ** NEGATIVE TRANSFER detected **")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    ds = data.load(args.dataset, args.data_dir)
    genes = [int(x) for x in args.genes.split(",")]
    from .expression import Formula
    from .ga import predict_all
    preds = predict_all(genes, ds)
    metrics = all_metrics(preds, ds.gold)
    f = Formula(genes)
    out = {
        "dataset": ds.key,
        "genes": genes,
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "formula": f.to_text(),
    }
    print(json.dumps(out, indent=2) if args.json else
          f"{ds.name}: Pearson={metrics['pearson']:.4f} "
          f"Spearman={metrics['spearman']:.4f} MSE={metrics['mse']:.4f}\n"
          f"Formula: {f.to_text()}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from . import benchmark
    keys = args.datasets.split(",") if args.datasets else None
    res = benchmark.run(
        keys=keys, generations=args.generations, seed=args.seed,
        data_dir=args.data_dir, out_dir=args.out,
        evolve_symbolic=not args.no_symbolic,
    )
    hdr = f"{'dataset':<8}{'best_single':>12}{'mean':>8}{'max':>8}{'linear':>8}{'symbolic':>10}"
    print(hdr); print("-" * len(hdr))
    for k, c in res["comparison"].items():
        sym = f"{c['symbolic_pearson']:.3f}" if c["symbolic_pearson"] is not None else "  --"
        print(f"{k:<8}{c['best_single_pearson']:>12.3f}{c['mean_pearson']:>8.3f}"
              f"{c['max_pearson']:>8.3f}{c['linear_pearson']:>8.3f}{sym:>10}")
    if args.out:
        print(f"\nWrote comparison.csv / comparison.tex / baselines.csv to {args.out}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tlsymreg",
        description="Transfer learning for semantic similarity via symbolic "
                    "regression (Python companion).",
    )
    p.add_argument("--version", action="version", version=f"tlsymreg {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list available benchmarks")
    p_list.set_defaults(func=cmd_list)

    p_train = sub.add_parser("train", help="evolve a model on one benchmark")
    p_train.add_argument("--dataset", required=True, help="benchmark key (e.g. rg)")
    p_train.add_argument("--json", action="store_true", help="emit JSON")
    p_train.add_argument("--verbose", action="store_true", help="per-generation log")
    _add_ga_args(p_train)
    p_train.set_defaults(func=cmd_train)

    p_xfer = sub.add_parser("transfer", help="source -> target transfer experiment")
    p_xfer.add_argument("--source", required=True, help="source benchmark key")
    p_xfer.add_argument("--target", required=True, help="target benchmark key")
    p_xfer.add_argument("--json", action="store_true", help="emit JSON")
    _add_ga_args(p_xfer)
    p_xfer.set_defaults(func=cmd_transfer)

    p_eval = sub.add_parser("evaluate", help="evaluate a given chromosome")
    p_eval.add_argument("--dataset", required=True, help="benchmark key")
    p_eval.add_argument("--genes", required=True, help="15 comma-separated ints")
    p_eval.add_argument("--json", action="store_true", help="emit JSON")
    p_eval.add_argument("--data-dir", default=None, help="path to the data/ folder")
    p_eval.set_defaults(func=cmd_evaluate)

    p_bench = sub.add_parser("benchmark",
                             help="run baselines vs. symbolic across all benchmarks")
    p_bench.add_argument("--datasets", default=None,
                         help="comma-separated keys (default: all)")
    p_bench.add_argument("--generations", type=int, default=120)
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument("--out", default="results", help="output directory")
    p_bench.add_argument("--no-symbolic", action="store_true",
                         help="baselines only (skip evolving the symbolic model)")
    p_bench.add_argument("--data-dir", default=None, help="path to the data/ folder")
    p_bench.set_defaults(func=cmd_benchmark)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
