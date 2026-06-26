"""Tutorial 3 -- Detecting negative transfer.

Goal
----
Transfer is not always helpful.  When the source and target benchmarks disagree
about what "similarity" means, transplanting a source model can *hurt* the
target run -- this is **negative transfer**.  This tutorial scans every ordered
pair of benchmarks and flags the pairs where warm-starting ends up worse than
training from scratch.

Run
---
    python ../tutorials/03_negative_transfer.py

Note: SimLex-999 measures *genuine similarity* (cat/dog are dissimilar) whereas
WS-353 mixes similarity with *relatedness* (cat/dog are related).  Such
definitional mismatches are exactly where negative transfer tends to appear.
"""

from itertools import permutations

from tlsymreg import GAConfig, data
from tlsymreg.transfer import transfer_experiment

# Smaller settings keep the full 4x4 scan quick; raise for sharper estimates.
KEYS = ["rg", "mc", "simlex", "ws353"]
GENS = {"rg": 80, "mc": 80, "simlex": 50, "ws353": 50}


def main() -> None:
    ds = {k: data.load(k) for k in KEYS}
    print(f"{'source':>8} -> {'target':<8} {'target_only':>11} {'transfer':>9} "
          f"{'gain':>8}  negative?")
    print("-" * 60)
    negatives = []
    for s, t in permutations(KEYS, 2):
        cfg = GAConfig(max_generations=GENS[t])
        res = transfer_experiment(ds[s], ds[t], config=cfg, seed=0)
        flag = "  <-- NEGATIVE" if res.negative_transfer else ""
        if res.negative_transfer:
            negatives.append((s, t, res.transfer_gain))
        print(f"{ds[s].name:>10} {ds[t].name:<10} "
              f"{res.target_only.best_fitness:>9.4f} {res.transfer.best_fitness:>9.4f} "
              f"{res.transfer_gain:>+8.4f}{flag}")

    print("\nNegative-transfer pairs:",
          ", ".join(f"{s}->{t} ({g:+.3f})" for s, t, g in negatives) or "none")


if __name__ == "__main__":
    main()
