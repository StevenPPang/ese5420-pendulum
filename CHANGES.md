# Changes: random forest and MLP comparison at 40 training trajectories

## New files (no existing file was changed)
| File | What it is |
|---|---|
| `pendulum_il/compare.py` | RF and MLP pipelines with the design's fixed parameters, their 8-setting grids, the new RF/MLP seed stream, grouped CV on a given fold assignment, joint paired bootstrap |
| `run_compare.py` | One run of degree-1 ridge, CV-chosen ridge, RF and MLP: CV per seed on the ridge folds, then refit, test MSE and batched closed loop on the shared test sets; writes the results files, then calls `make_paper_numbers.py` |
| `make_paper_numbers.py` | Reads `results/compare.json` and `results/check_gym.json`; writes `paper/numbers.tex` (all macros of the numbers interface) and `paper/fig_prelim.pdf` |
| `test_compare.py` | 14 tests (seed streams, reproduction of the committed ridge numbers, design grids, same folds, whole-trajectory folds, leakage guards, clipping, batching, bootstrap, numbers interface, formats, MSE format rules) |
| `CHANGES.md` | This file |

`sim.py`, `data.py`, `stats.py`, `baseline.py`, `run_baseline.py` and everything in `results/` are unchanged.

## How to run
```
python -m pytest -q                  # 29 tests: 11 existing + 14 comparison + 4 rerun check
python run_compare.py --quick        # chain check, about 30 s: writes results_quick/ and paper_quick/ (not results)
python run_compare.py                # full design: writes results/compare*.{json,csv,txt}, paper/numbers.tex, paper/fig_prelim.pdf
python make_paper_numbers.py         # optional: rewrite paper/ from results/ (add --mse-style decimals for 4 decimal places)
```
The full run writes `results/compare.json`, `results/compare_per_seed.csv`, `results/compare_cv_table.csv`,
`results/compare_log.txt` (command, start time, package versions, platform, per-seed lines, run time),
`paper/numbers.tex` and `paper/fig_prelim.pdf`. It does not touch `results/results.json` or the other baseline files.
The quick run writes only to `results_quick/` and `paper_quick/`, and its `numbers.tex` says it is a quick run.

Estimated full run time: about 7 min on a 16-core machine (measured fit and rollout times at full size); allow
up to about 20 min on a 4-core laptop, since the forest fits run on all cores.

## Design points in the code
- Data, folds, test sets, clipping and success test come from the existing functions. For each training seed I copy
  the generator just before `cross_validate` draws its folds, so RF and MLP are cross-validated on exactly the
  ridge folds (a test checks the fold array and that the ridge CV rows are reproduced from it).
- RF and MLP random states come from a new child (index 5) of the master seed, one child per training seed;
  children 0-4 (check, test trajectories, test starts, training, bootstrap) are untouched. The test
  `test_ridge_numbers_reproduce_committed_results` reruns the full ridge part and matches
  `results/results.json` per seed and in the summary (relative tolerance 1e-9), bootstrap intervals included.
- `select()` receives training data only; the test sets are used after every method's setting is fixed for that
  seed. A test runs the pipeline with two different test sets and checks that CV results and choices are identical.
- The MLP scaler is inside the Pipeline, so it is refit on the training folds only.
- Predictions are clipped to +/-2 in CV and in evaluation; the closed loop makes one predict call per time step
  over all starts.
- Forest prediction is switched to one job after fitting: parallel prediction adds the trees in thread order and
  changed the last digits between identical runs. With one job, two `--quick` runs give identical results.
- Paired differences (method minus CV-chosen ridge) use one set of resampled seeds for all methods. The ridge
  bootstrap intervals use the same stream, in the same order, as `run_baseline.py`.
- MLP fits that stop at `max_iter` are counted in `compare_per_seed.csv` (`mlp_cv_not_converged`,
  `mlp_refit_not_converged`).

## Number format
- MSE macros now default to 4 significant figures (each mean, interval bound, CV MSE and difference rounded on its own value; each standard error with the same decimal places as its mean); `--mse-style decimals` gives the earlier 4-decimal output, and only the format changed, not any computed value.

## Known limits
- MSE format: with 4 significant figures an exact zero (for example a paired bound when both methods chose the
  same model in every resample) prints as `0.0000`. A standard error can show fewer than 4 significant figures,
  because it follows its mean's decimal places (`\mseSERidgeOne` is `0.0008`). `numbers.tex` lists the 4-decimal
  reading in a comment wherever the two differ.
- `\simStepErr` and `\simRunErr` are written in plain e-notation (`1.2e-8`), because macro values hold no `$`.
- `\runtimeMin` is the comparison run itself (data, CV, evaluation, bootstrap), without writing the paper files.
- The full run used Python 3.14.5, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2 (as recorded
  in `results/compare_log.txt`). The test suite and `--quick` were also run under Python 3.12. Other versions can
  change the RF and MLP numbers.

## README update
- `README.md` is rewritten for the early draft, so it is now a changed file (the "no existing file was changed" heading above refers to the code).
- File descriptions changed: `check_gym.py` and `run_baseline.py` say what they do instead of "Feedback step" labels; `results/` lists the comparison files; the new scripts, tests and `paper/` files are added.

## Rerun check
- New `check_rerun.py` compares a rerun's `results/` (and optionally `paper/numbers.tex`) with the committed files, ignoring only timing fields, and ends with `RERUN MATCHES THE COMMITTED RUN` or `RERUN DIFFERS: n file(s)`; `test_check_rerun.py` adds 4 tests (29 in total), and the README's "Run it" section now lists the full rerun for Windows and macOS.

## Readability pass (30 Nov 2026)
- Every `.py` file (the seven library modules, the twelve scripts and the eight test files) is rewritten for
  readability only: a header with inputs, outputs and an example command; type hints; docstrings with arguments,
  array shapes and units; descriptive local names; section dividers; and long functions split into named steps
  (`main()` of `run_baseline.py`, `analyze()` of `pendulum_il/relation.py`, `macros()` of `make_draft_numbers.py`).
- Nothing a result depends on changed: no public name, signature, printed line, file format, random draw or order of
  arithmetic. Three internal names went: the alias `rc` in `run_sizes.py` (now `run_compare`) and two unused imports
  (`expert` in `run_compare.py`, `K_LQR` in `run_sizes.py`). A few literals became named constants with the same
  value (`CLIP_TOLERANCE`, `GAIN_STEP`, `ZERO_SUCCESS_ALPHA`, ...).
- Checked on macOS (Python 3.13.3, the pinned packages), before against after: the full test suite gives the same
  outcome (122 passed, 10 xfailed; the ten are the forest reproductions that need the Windows environment); from the
  committed `results/`, steps 12, 13, 15 and 15b write `numbers.tex`, `numbers_analysis.tex`, the five `tab_*.tex`,
  `fig_facts.json` and every figure byte for byte as before; a full run of steps 5 to 13 gives identical result
  files apart from timing fields, and `check_rerun.py` reports that the two runs match. Not rerun on Windows.
- This folder is now the only copy of the code. The copies kept with the baseline checkpoint, the early draft and
  the rerun checks were removed; the git history here holds those versions (`206e2bf` to `40f565c`, `081b19a`,
  `7038485`), and the result files of the macOS rerun are in `../review/rerun-mac/`.
- README: step 15 prints `(220 macros)`, not 216 (the text was out of date; the script's output did not change).

## Interval check as macros (30 Nov 2026)

- The limitations quote how often the 95% interval of the overall correlation contains zero on generated data
  with no relation (183 of 200). That number was typed into the draft by hand; `make_draft_numbers.py` now writes
  it as the macros `intervalCheckHits`, `intervalCheckSets` and `intervalCheckPct` (223 macros in all).
- `test_relation.py`: the loop of that check is now the function `independent_columns_hits`, used by the test and
  by `make_draft_numbers.py`. The test prints and asserts what it did before; no other output file changed.

## Standard error of one success rate as a macro (4 Dec 2026)

- The draft now states the largest binomial standard error of one success rate over the 500 test starts,
  sqrt(0.25 / 500) = 0.022, as the proposal feedback asked. `make_draft_numbers.py` writes it as the macro
  `succSeMax` (224 macros in all). No other output file changed.

## Start check and the highest-MSE models as macros (10 Dec 2026)

- New check for the final paper: the K1 and K2 intervals when every bootstrap resample also draws the 500 test
  starts with replacement (the same draw for every model), with success recounted from `sizes_margins.npz`.
  `make_draft_numbers.py` computes it in `_put_start_check` with the resampling arrays of
  `pendulum_il.relation.draw_indices` and writes the macros `startCheckKOneLo`, `startCheckKOneHi`,
  `startCheckKTwoLo` and `startCheckKTwoHi` (K1: -0.86 to -0.81; K2: -0.51 to +0.31). Before the check the function
  computes both intervals with the starts fixed and requires the ends stored in `relation.json`. Test MSE is not
  recomputed: the errors per test trajectory were not saved.
- Two macros say how typical the model with the highest test MSE is: `topMseCount` (25, one tenth of all fitted
  models, those with the highest test MSE) and `topMseZero` (22 of them have zero success).
- 230 macros in all. No result file and no other output file changed.
