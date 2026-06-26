# Contributing

Thanks for your interest in improving **transfer-learning-symreg**! The goal of
this project is to be the default open platform for studying *when, how and why*
symbolic-regression-based semantic-similarity formulas transfer across datasets.
Contributions that increase its scientific usefulness, reproducibility and
educational value are very welcome.

## Ways to contribute

- **New benchmark datasets** — add a standard word/sentence similarity dataset in
  the `data/` format and register it. High impact.
- **New baselines** — lexical, ontology-based, embedding-based or hybrid
  similarity baselines for fair comparison.
- **Visualisations** — publication-quality figures explaining formulas, transfer
  paths, convergence or dataset similarity.
- **Tutorials & docs** — runnable examples, lecture material, translations.
- **Engine features** — new operators, statistical significance testing,
  multi-seed runners, export formats.
- **Bug reports & fixes** — see the issue templates.

## Project layout

```
src/                 Java reference engine (canonical; cited by the paper)
python/              Python companion package `tlsymreg` (+ tests)
data/                Benchmark datasets (gold in column 0, base measures 1-4)
tutorials/           Executable tutorials, notebook, exercises
docs/                Concepts, glossary, FAQ, troubleshooting, figures
results/             Auto-generated tables and benchmark JSON/CSV/LaTeX
```

## Development setup (Python)

```bash
cd python
pip install -e ".[test]"
pytest -q                      # all tests should pass
```

Please keep the package dependency-light (NumPy required; Matplotlib optional).

## Adding a dataset

1. Create `data/<name>.txt`: one word pair per line, comma-separated, gold score
   in column 0 and base measures in columns 1–4, all in `[0, 1]`.
2. Register it in `DATASETS` in `python/src/tlsymreg/data.py` (key, file, pairs,
   reference, display name).
3. Add a row to the dataset table in the README and a test asserting the row
   count.
4. If the dataset has a license, note it and link the source.

## Coding guidelines

- **Faithfulness first.** The Python companion must reproduce the Java engine's
  behaviour. Document any deliberate deviation (e.g. seeding) in a docstring.
- **No fabricated results.** Every number in docs must be reproducible from code
  with a stated seed and budget. Label companion reproductions as such; never
  present them as the paper's exact figures.
- Add a unit test for any new behaviour; keep `pytest` green.
- Follow PEP 8; prefer clear names and short functions. Keep public APIs stable.

## Pull requests

1. Fork and create a feature branch.
2. Make focused commits with clear messages.
3. Ensure tests pass and docs are updated.
4. Open a PR using the template; describe motivation, approach and how you
   validated it (commands + outputs).

## Reporting issues

Use the [bug report](.github/ISSUE_TEMPLATE/bug_report.md) or
[feature request](.github/ISSUE_TEMPLATE/feature_request.md) templates. For
research questions or dataset proposals, open a Discussion.

## Code of conduct

By participating you agree to abide by our
[Code of Conduct](CODE_OF_CONDUCT.md).

## License

Contributions are accepted under the project's [MIT License](LICENSE).
