"""Dataset loading for the word-similarity benchmarks.

Each data file (``data/*.txt``) holds one word pair per line as comma-separated
values.  Column 0 is the human-annotated gold similarity (normalised to [0, 1]);
columns 1-4 are the four base similarity measures used as variables ``a, b, c,
d``; any remaining columns are additional measures not used by the model.

A :class:`Dataset` exposes:

* ``gold``        -- NumPy array of human similarity scores (the target).
* ``operands``    -- list of 4-tuples of *string* tokens (one per pair), fed to
                     the expression evaluator exactly as the Java engine
                     substitutes them.
* ``operands_f``  -- the same base measures as a float ``(n, 4)`` NumPy array,
                     convenient for baselines and plotting.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

#: Canonical dataset names mapped to their data-file names and metadata.
DATASETS: Dict[str, Dict[str, object]] = {
    "rg": {"file": "rg.txt", "pairs": 65,
           "reference": "Rubenstein & Goodenough (1965)", "name": "RG-65"},
    "mc": {"file": "mc.txt", "pairs": 30,
           "reference": "Miller & Charles (1991)", "name": "MC-30"},
    "simlex": {"file": "simlex.txt", "pairs": 999,
               "reference": "Hill et al. (2015)", "name": "SimLex-999"},
    "ws353": {"file": "ws353.txt", "pairs": 353,
              "reference": "Finkelstein et al. (2001)", "name": "WS-353"},
}


@dataclass
class Dataset:
    """A loaded word-similarity benchmark."""

    key: str
    gold: np.ndarray
    operands: List[Tuple[str, str, str, str]]
    operands_f: np.ndarray = field(repr=False)
    path: Path = field(repr=False, default=None)

    @property
    def name(self) -> str:
        return str(DATASETS.get(self.key, {}).get("name", self.key))

    @property
    def reference(self) -> str:
        return str(DATASETS.get(self.key, {}).get("reference", ""))

    def __len__(self) -> int:
        return len(self.operands)


def find_data_dir() -> Path:
    """Locate the repository ``data/`` directory.

    Resolution order: ``$TLSYMREG_DATA`` env var, then a ``data/`` folder found
    by walking up from this file, then ``./data`` relative to the CWD.
    """
    env = os.environ.get("TLSYMREG_DATA")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data" / "rg.txt"
        if candidate.exists():
            return parent / "data"
    cwd = Path.cwd() / "data"
    if cwd.exists():
        return cwd
    raise FileNotFoundError(
        "Could not locate the data/ directory. Set the TLSYMREG_DATA "
        "environment variable to the folder containing rg.txt, mc.txt, etc."
    )


def load_file(path: os.PathLike | str) -> Dataset:
    """Load a single data file into a :class:`Dataset`."""
    path = Path(path)
    gold: List[float] = []
    operands: List[Tuple[str, str, str, str]] = []
    operands_f: List[List[float]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            cols = [c.strip() for c in line.split(",")]
            # Mirror the Java filter: only rows with 8 or 9 columns are used.
            if len(cols) not in (8, 9):
                continue
            try:
                g = float(cols[0])
                vals = [float(cols[i]) for i in range(1, 5)]
            except ValueError:
                continue
            gold.append(g)
            # Float-roundtripped string tokens mirror Java's String.valueOf().
            operands.append(tuple(repr(v) for v in vals))  # type: ignore[arg-type]
            operands_f.append(vals)
    key = _infer_key(path)
    return Dataset(
        key=key,
        gold=np.asarray(gold, dtype=float),
        operands=operands,
        operands_f=np.asarray(operands_f, dtype=float),
        path=path,
    )


def _infer_key(path: Path) -> str:
    stem = path.stem.lower()
    for key, meta in DATASETS.items():
        if Path(str(meta["file"])).stem == stem or key == stem:
            return key
    return stem


def load(name: str, data_dir: os.PathLike | str | None = None) -> Dataset:
    """Load a benchmark by canonical name (e.g. ``"rg"``, ``"simlex"``)."""
    key = name.lower()
    if key not in DATASETS:
        raise KeyError(
            f"Unknown dataset {name!r}. Available: {', '.join(DATASETS)}"
        )
    base = Path(data_dir) if data_dir is not None else find_data_dir()
    return load_file(base / str(DATASETS[key]["file"]))


def load_all(data_dir: os.PathLike | str | None = None) -> Dict[str, Dataset]:
    """Load every registered benchmark into a ``{name: Dataset}`` dict."""
    base = Path(data_dir) if data_dir is not None else find_data_dir()
    return {key: load(key, base) for key in DATASETS}
