# Research

Experiments and investigations for this year's end-to-end machine learning pipeline. Each topic gets its own folder, created by the issue that asks for it.s

## Conventions

- **One folder per topic:** `research/<topic>/`, named the same as your branch (`research/<topic>`).
- **The README is the report.** Each folder's `README.md` covers the question, what you did, how to run it, the results, and your recommendation.
- **Use the main environment.** Run code with `uv run` from the repo root, like the sandbox projects, and add packages with `uv add`.
- **Don't import from `archive/`.** Copy or rewrite what you need, as CONTRIBUTING says.
- **No data or weights in Git.** Write them to `research/<topic>/data/` or `outputs/`, which are both ignored, and put the command that recreates them in your README.
- **Make it reproducible.** Fix random seeds and give the exact commands in your README.
- **Move reusable code.** If something is useful beyond the experiment, move it into `src/exo_ml/` in a separate PR, with tests.

Designs, specs and protocols go in [`docs/2026-27-plans/`](../docs/), not here.
