"""Tutorial 2 -- Transfer learning: warm-start a target from a source model.

Goal
----
Reproduce the paper's central idea: evolve a similarity formula on a *source*
benchmark (RG-65), then transplant its best chromosome into the initial
population of a *target* benchmark (MC-30).  We compare three things:

  * target-only   -- evolve on MC-30 from scratch (cold start);
  * transfer      -- evolve on MC-30 warm-started with the RG-65 model;
  * cross-corpus  -- apply the RG-65 model to MC-30 with *no* further training.

Run
---
    python ../tutorials/02_transfer_learning.py
"""

from tlsymreg import GAConfig, data
from tlsymreg.transfer import generations_to_threshold, transfer_experiment


def main() -> None:
    source = data.load("rg")   # RG-65  -> source domain
    target = data.load("mc")   # MC-30  -> target domain
    cfg = GAConfig(max_generations=120, population_size=25)

    # One call runs all four steps (train source, target-only, transfer, cross).
    res = transfer_experiment(source, target, config=cfg, seed=0)

    print(f"Source model trained on {source.name}: "
          f"source Pearson = {res.source_fitness:.4f}\n")

    print(f"Target = {target.name}")
    print(f"  cross-corpus (no adaptation) : {res.cross_corpus_fitness:.4f}")
    print(f"  target-only  (cold start)    : {res.target_only.best_fitness:.4f}")
    print(f"  transfer     (warm start)    : {res.transfer.best_fitness:.4f}")
    print(f"  transfer gain                : {res.transfer_gain:+.4f}")
    print(f"  negative transfer?           : {res.negative_transfer}")

    speed = res.speedup()
    if speed:
        print(f"  convergence speed-up         : {speed:.2f}x faster to reach "
              f"99% of the cold-start fitness")

    # Show the warm start: at generation 1, how good is each run already?
    g_thr = 0.99 * res.target_only.best_fitness
    print("\nGenerations to reach 99% of cold-start fitness:")
    print(f"  target-only : {generations_to_threshold(res.target_only.train_history, g_thr)}")
    print(f"  transfer    : {generations_to_threshold(res.transfer.train_history, g_thr)}")

    print("\nNote: this is ONE seed. Transfer is stochastic — the *final* gain can\n"
          "be positive or negative on any single run. Average over several seeds\n"
          "(e.g. seed=0..9) before drawing conclusions. The dependable effect is\n"
          "the warm start: it begins near the source's cross-corpus score and\n"
          "reaches a strong solution in far fewer generations.")


if __name__ == "__main__":
    main()
