# testUQ

Scripts that check UQ results from a workflow run against reference results.
Used by the SimCenter tool CI (e.g. quoFEM `.github/workflows/build.yml`) and
intended for the backend CI too.

## compareDakotaTab.py

```
python compareDakotaTab.py <reference/dakotaTab.out> <run/dakotaTab.out> [--rtol 1e-5] [--atol 1e-8] [--stat-rtol 0.01] [--strict]
```

- Matches columns by name (ignores `%eval_id`, `interface`, `idx`), checks the same
  number of samples, then compares sample by sample.
- If samples differ beyond `--rtol` (reference results were made on a Mac, other
  platforms may differ in the last digits or more), it falls back to comparing each
  column's mean and std within `--stat-rtol` and passes with a warning.
  Use `--strict` to require a sample-by-sample match.
- Exit code: 0 pass, 1 fail, 2 file could not be read. Standard library only.

## compareUQResults.py

```
python compareUQResults.py <reference/runSave.json> <run.json> [--rtol 1e-5] [--atol 1e-8] [--stat-rtol 0.01] [--strict]
```

Compares the `uqResults` object the tool's results tab saves after a run (or a file
holding just that object). Independent of UQ engine and method, so it covers every
results widget (sampling, reliability, sensitivity, calibration, Bayesian, surrogate, ...).

- `resultType` must match; a run whose results were not processed (`NONE` / missing) fails.
- `summary` entries matched by `name`; `spreadsheet` compared column by column
  (headings, rows, `Run #` ignored); all other keys compared by walking both trees
  (same keys, list lengths, strings, bools; numbers within tolerance).
- Skipped: `general` (copy of dakota.out text), `ElapsedTime`.
- Numbers beyond `--rtol` fall back to `--stat-rtol` (summary values, spreadsheet column
  mean/std) and pass with a warning; `--strict` disables this.
- Exit code: 0 pass, 1 fail, 2 file could not be read. Standard library only.
