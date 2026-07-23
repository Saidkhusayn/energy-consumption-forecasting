# Contributing

## Local Setup

Follow the root README quick start, place the approved source files in `data/raw/`, and run:

```bash
energy-analysis
energy-train-baselines
energy-select-model
energy-train-stronger
energy-predict-next-day
python -m pytest
```

## Working Agreement

- Ask any coding agent to read `AGENTS.md` before it changes the repository.
- Branch from the latest shared branch. Use a short name such as `feat/weather-analysis` or `fix/payment-columns`.
- Keep data preparation in `src/energy_analysis/`. Notebooks should focus on exploration, charts, and interpretation.
- Add or update tests when changing column contracts, interval rules, features, or segment definitions.
- Do not stage raw or processed CSVs. Review `git status --short` before every commit.
- Execute changed notebooks from top to bottom and check their saved figures before requesting review.
- Regenerate and visually inspect tracked model reports when model behavior changes.
- Never select or tune a candidate using the final holdout.
- Never expand the locked stronger-model search after seeing its results.
- Treat June-December 2024 as a reused audit in any model added after the baseline phase.

## Commits

Use Conventional Commits with a concise, imperative description:

```text
fix: normalize payment date columns
feat: add holiday comparison features
refactor: isolate balance preparation
docs: explain weather data source
test: cover duplicate reading intervals
```

Keep each commit to one logical change. Avoid mixing formatting or unrelated cleanup with analysis behavior.

## Adding an Analysis

1. Add reusable preparation logic and tests under `src/energy_analysis/`.
2. Write compact outputs to `data/processed/` through the main CLI.
3. Add a numbered notebook under `notebooks/`.
4. State the metric, unit, filters, and important limitations near the chart.
5. Save reviewed figures in `notebooks/figures/` when they are useful in code review.
6. Update the data dictionary or analysis methods when a contract changes.
