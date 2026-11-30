# Low imitation error, unstable controller? A pendulum imitation-learning study

ESE 5420 final project (Topic 14), analysis stage.

Question: when models imitate an LQR pendulum expert, does lower test torque MSE go with higher closed-loop success?

Results of this stage. I fit five models (degree-1 ridge, ridge chosen by cross-validation, wide-grid ridge, random
forest, MLP) at five training sizes (10, 20, 40, 80 and 160 trajectories), on ten training sets per size, and test
every fitted model on the same fixed test sets (100 expert trajectories, 20000 pairs, for test torque MSE; 500 starts
for closed-loop success). The six confirmatory lines of `results/relation_log.txt` print the following. Intervals
are approximate 95% percentile intervals from a bootstrap over training sets. A negative rho means that a lower
value goes with higher success. D is rho(test MSE, success) minus rho(rival, success); D > 0 would mean that the
rival orders success better.
- K1: rank correlation of test MSE with success, four models of the proposal (no wide-grid ridge), sizes 10, 20, 80
  and 160, 160 points: rho = -0.840 (-0.863 to -0.815).
- K2: the forest's mean of its per-size rank correlations of test MSE with success, sizes 20, 80 and 160 (the sizes
  where that correlation is defined and estimable), 30 points: rho = -0.093 (-0.484 to +0.325).
- K3, rival near-upright MSE: four models of the proposal, sizes 10, 20, 80 and 160, 160 points: D = -0.092 (-0.154
  to -0.038), read as "test MSE better".
- K3, rival gain error: same points: D = -0.061 (-0.113 to -0.015), read as "test MSE better".
- K4, rival near-upright MSE: forest, sizes 20, 80 and 160, 30 points: D = +0.304 (-0.247 to +0.793), read as "tie".
- K4, rival gain error: same points: D = +0.233 (-0.362 to +0.779), read as "tie".

The same log then has 12 exploratory lines. The per-size numbers are in `results/summary_by_size.csv` (per size and
model) and `results/sizes_points.csv` (one row per fitted model).

## Files
| File | What it is |
|---|---|
| `pendulum_il/sim.py` | Pendulum-v1 dynamics, LQR gain, clipped expert, batched rollout, success test |
| `pendulum_il/data.py` | One master seed split into independent streams; expert-stabilized starts (rejection sampling); datasets |
| `pendulum_il/baseline.py` | Ridge + polynomial pipeline, 8-setting grid, 5-fold CV grouped by trajectory |
| `pendulum_il/compare.py` | Random forest and MLP pipelines, their 8-setting grids, their seed stream, grouped CV on given folds, joint paired bootstrap |
| `pendulum_il/stats.py` | Standard error, binomial SE, bootstrap and paired bootstrap, zero-success upper bound |
| `pendulum_il/sizes.py` | Helpers of the size run: seed streams, the wide ridge grid, ridge CV with counted warnings, closed-loop margins at several angle tolerances, and the near-upright probe diagnostics of a fitted model |
| `pendulum_il/relation.py` | Rank correlations between closed-loop success and test MSE (and the near-upright rivals) over every fitted model, with a bootstrap over training sets stratified by size, the predictor comparison D, the confirmatory statistics K1 to K4, the 2 x 2 counts of linear stability against success, and the per-size summaries |
| `check_gym.py` | Checks the simulator against Gymnasium (one-step agreement, outcome agreement) and the expert's coverage |
| `run_baseline.py` | Ridge baseline: test sets, 10 seeds x 40 trajectories, CV, test MSE, closed loop, figure |
| `run_compare.py` | Degree-1 ridge, CV-chosen ridge, random forest and MLP on the same folds and test sets; writes the comparison files, then calls `make_paper_numbers.py` |
| `make_paper_numbers.py` | Reads `results/compare.json` and `results/check_gym.json`; writes `paper/numbers.tex` and `paper/fig_prelim.pdf` |
| `pilot_ridge_grid.py` | Pilot of the wide ridge grid W: grouped five-fold CV MSE of every setting of W on 3 pilot training sets per size; `--candidate` uses the candidate grid; it builds and reads no test set |
| `run_sizes.py` | Size run: five models (ridge degree 1, CV ridge, wide-grid ridge, random forest, MLP) at 10, 20, 40, 80 and 160 training trajectories, 10 training sets per size, one row per fitted model (250 rows); `--quick` is a chain check that writes only to `results_quick/` |
| `analyze_relation.py` | Relation between test torque MSE and closed-loop success over every fitted model of the size run; writes `relation.json`, `relation_table.csv`, `summary_by_size.csv` and `relation_log.txt` next to its input |
| `make_figures.py` | Draws the four figures of the analysis from the result files of one run; writes them and `fig_facts.json` to `paper/` |
| `make_draft_numbers.py` | Writes the numbers and tables of the analysis-stage draft from the result files of one run: `paper/numbers_analysis.tex` (LaTeX macros) and the table bodies `paper/tab_methods.tex`, `tab_relation.tex`, `tab_paired.tex`, `tab_persize.tex`, `tab_wide.tex`. It stops with an error if a sentence of the draft that it guards no longer holds (for example "ties at 10 trajectories, beyond the error bar from 20 on"). Added on 30 Nov 2026, after the committed session; it computes nothing new except the share of test pairs at rest |
| `make_print_figures.py` | Draws the four figures again at the size they have in the paper (5.5 in wide, fonts 7.5 to 8.5 pt on paper), from the same `sizes_points.csv` and with the helpers of `make_figures.py`; writes `paper/fig_*_print.pdf` and `.png`. The per-seed and tolerance figures are one row of five panels. Added on 30 Nov 2026 because the slide-format figures, shrunk to fit the page, had labels near 5 pt |
| `test_print_figures.py` | 5 checks of `make_print_figures.py` (files, nothing cut off, page width, repeatable, stops if a point lies under the in-plot legend) |
| `test_draft_numbers.py` | 16 checks of `make_draft_numbers.py` (rounding, macro names, K1 to K4 against `relation_table.csv`, the baseline in every table); not part of the 111 tests of step 4 |
| `test_pendulum_il.py` | 11 correctness tests for the simulator, the expert, the folds and the error bars |
| `test_compare.py` | 14 tests for the comparison, including reproduction of the committed ridge numbers |
| `test_sizes.py` | 35 tests of the size run (with `SIZES_ALL_SEEDS=1`, as in step 4): the committed size-40 models reproduce on all ten seeds, seed streams and disjoint training sets, margins, probe diagnostics, leakage guards for the wide ridge grid, a repeatable quick run, the pilot, and clipping |
| `test_relation.py` | 20 tests of the relation analysis on generated data, plus one check against the committed size-40 per-seed values |
| `test_figures.py` | 10 checks of `make_figures.py` on the real result files and on a reduced copy (2 training sets, 2 sizes) |
| `compare_results.py` | Compares two `results.json` files with a relative tolerance |
| `check_rerun.py` | Checks a whole rerun (every result file in `results/`, `paper/numbers.tex` and `paper/fig_facts.json`) against the committed files, ignoring timing fields and input hashes |
| `test_check_rerun.py` | 21 tests for `check_rerun.py` |
| `results/` | Baseline run: `check_gym.json`, `results.json`, `per_seed.csv`, `cv_table.csv`, `run_log.txt`; comparison run: `compare.json`, `compare_per_seed.csv`, `compare_cv_table.csv`, `compare_log.txt`; size run, pilot and relation analysis: see "What the files are" below |
| `paper/numbers.tex` | LaTeX macros with every number the early draft quotes |
| `paper/fig_prelim.pdf` | Preliminary figure for the early draft |
| `paper/fig_relation.pdf`, `paper/fig_rivals.pdf`, `paper/fig_seeds.pdf`, `paper/fig_tolerance.pdf` | The four figures of the analysis as vector PDF, each with a 150 dpi PNG preview of the same name (`.png`) |
| `paper/fig_facts.json` | Every count and range a figure caption needs, written by `make_figures.py` |
| `baseline.txt`, `baseline.png` | The baseline write-up and its figure (A: MSE vs success; B: CV curve) |

The six test files hold 11 + 14 + 35 + 20 + 10 + 21 = 111 tests; step 4 runs them all.

## Run it
Tested with Python 3.14.5 on Windows 11; package versions are pinned in `requirements.txt`, which also pins pandas
(3.1.1). Start in a fresh clone, or in this folder while `results/` and `paper/` still hold the committed files.
Step 3 keeps a copy of those files; do it once, before anything is rerun (if `results_committed/` already exists,
the copy command would put a second copy inside it).

The steps run in the order of my last full session. Every number of the paper comes from one such session: the
tests, the simulator check, the baseline, the comparison, the pilot, the size run, the analysis and the figures,
with the same code.

Windows (PowerShell, in the project folder):
```
python -m venv .venv                                         # 1
.venv\Scripts\python -m pip install -r requirements.txt      # 2
Copy-Item -Recurse results results_committed                 # 3
Copy-Item -Recurse paper paper_committed
$env:SIZES_ALL_SEEDS = "1"                                   # 4
.venv\Scripts\python -m pytest -q -rxs
Remove-Item Env:SIZES_ALL_SEEDS
.venv\Scripts\python check_gym.py                            # 5
.venv\Scripts\python run_baseline.py                         # 6
.venv\Scripts\python run_compare.py                          # 7
.venv\Scripts\python pilot_ridge_grid.py --candidate         # 8
.venv\Scripts\python pilot_ridge_grid.py                     # 9
.venv\Scripts\python run_sizes.py --quick                    # 10
.venv\Scripts\python run_sizes.py                            # 11
.venv\Scripts\python analyze_relation.py                     # 12
.venv\Scripts\python make_figures.py                         # 13
.venv\Scripts\python check_rerun.py results_committed results --paper-old paper_committed --paper-new paper   # 14
```

macOS (Terminal, in the project folder):
```
python3 -m venv .venv                                        # 1
.venv/bin/python -m pip install -r requirements.txt          # 2
cp -R results results_committed                              # 3
cp -R paper paper_committed
SIZES_ALL_SEEDS=1 .venv/bin/python -m pytest -q -rxs         # 4
.venv/bin/python check_gym.py                                # 5
.venv/bin/python run_baseline.py                             # 6
.venv/bin/python run_compare.py                              # 7
.venv/bin/python pilot_ridge_grid.py --candidate             # 8
.venv/bin/python pilot_ridge_grid.py                         # 9
.venv/bin/python run_sizes.py --quick                        # 10
.venv/bin/python run_sizes.py                                # 11
.venv/bin/python analyze_relation.py                         # 12
.venv/bin/python make_figures.py                             # 13
.venv/bin/python check_rerun.py results_committed results --paper-old paper_committed --paper-new paper       # 14
```

What each step prints when all is well, and how long it took in my last full session (Windows 11, Python 3.14.5,
27 Nov 2026). That session began with step 4, in an environment equal to `requirements.txt`. It started at
13:45:32 and ended at 14:32:41, 47 min 9 s in all, most of it the size run (step 11):
1. Creates `.venv/`; prints nothing.
2. pip's install messages, ending with `Successfully installed ...`.
3. Copies `results/` to `results_committed/` and `paper/` to `paper_committed/`; prints nothing.
4. All six test files, with the committed size-40 reproduction on all ten seeds (`SIZES_ALL_SEEDS=1`). The last
   line is `111 passed`; about 8 minutes.
5. The Gymnasium check as JSON, ending with `"expert_success_fraction_se": 0.005366563145999495` and `}`;
   writes `results/check_gym.json`.
6. The baseline lines (test sets, one line per seed, summary per method, expert gain, diagnostics), ending with
   `runtime 2.9 s`; writes the baseline files in `results/` and `baseline.png`.
7. The command, sizes and versions, one line per seed, the summary per method and the paired differences, then
   `runtime 237.9 s (4.0 min)` and `wrote ...paper\numbers.tex (77 macros) and ...paper\fig_prelim.pdf`; writes
   `results/compare*` and `paper/`; 240 s in all.
8. The pilot of the wide ridge grid on the candidate grid (45 settings): the best setting per size, then
   `rule: extend W once (degree, alpha)`, then
   `W_EXTEND in pendulum_il/sizes.py is {'degree': True, 'alpha': True}, as the rule asks; next: python pilot_ridge_grid.py`
   and `runtime 35.9 s`. It writes `results/pilot_ridge_grid_first.csv` and
   `results/pilot_ridge_grid_first_log.txt`.
9. The same on the extended grid (72 settings): one line per pilot set, the best setting per size, then
   `rule: still on an edge after the extension (degree, alpha): W stays; the paper says so` and `runtime 100.8 s`;
   writes `results/pilot_ridge_grid.csv` and `results/pilot_ridge_grid_log.txt`. This grid is the one the size
   run uses.
10. A short run of the whole size-run chain; it writes only to `results_quick/`. It ends with
    `points: 20; ill-conditioning warnings (ridge, CV + refit): 0; MLP fits at the iteration limit: 2` and
    `runtime 51.1 s (0.9 min)`. Its numbers are not results; do not quote them.
11. The size run: the command, design, versions, then one line per training set (50 lines, 14.8 to 81.7 s each),
    `test pairs inside the probe boxes: {'primary': 0.8109, 'large': 0.83595, 'small': 0.7854} of 20000`,
    `points: 250; ill-conditioning warnings (ridge, CV + refit): 0; MLP fits at the iteration limit: 0` and
    `runtime 1891.5 s (31.5 min)`; writes the five size-run files in `results/`; 1894 s in all.
12. The relation analysis: 18 headline lines, the six confirmatory lines (`K1 [confirmatory] ...` to
    `K4 [confirmatory] ...`) first, then 12 lines marked `[exploratory]`; writes `relation.json`,
    `relation_table.csv`, `summary_by_size.csv` and `relation_log.txt` in `results/`; 7 s.
13. The figures: `wrote 4 figures (PDF + PNG) and fig_facts.json to ...\paper from 250 points`, then one line per
    figure with its gap to the canvas edge, the last one
    `fig_tolerance: gap to the canvas edge (pt) left 4.0, bottom 2.8, right 5.4, top 5.9`. It writes
    `fig_relation`, `fig_rivals`, `fig_seeds` and `fig_tolerance` (`.pdf` and `.png` each) and `fig_facts.json`
    in `paper/`. From the start of step 12 (14:32:31) to the end of the session (14:32:41) took 10 s.
14. A correct rerun prints one line per file, all `same`, then the `Ignored` line and the verdict:
    ```
    results.json                same
    compare.json                same
    check_gym.json              same
    per_seed.csv                same
    cv_table.csv                same
    compare_per_seed.csv        same
    compare_cv_table.csv        same
    sizes_points.csv            same
    sizes_cv_table.csv          same
    sizes.json                  same
    sizes_margins.npz           same
    pilot_ridge_grid_first.csv  same
    pilot_ridge_grid.csv        same
    relation.json               same
    relation_table.csv          same
    summary_by_size.csv         same
    numbers.tex                 same
    fig_facts.json              same
    Ignored (timing and input hashes, relative tolerance 1e-09 for numbers): results.json: runtime_s; compare.json: per_seed[*]/seconds_cv, per_seed[*]/seconds_total, runtime_s, settings/started; compare_per_seed.csv: seconds_cv, seconds_total; sizes_points.csv: seconds; sizes.json: runtime_s, settings/started; relation.json: settings/input_sha256, settings/started; numbers.tex: \runtimeMin; fig_facts.json: input/sha256, input/sha256_crlf, input/sha256_lf, relation_json/input_sha256_in_relation_json
    RERUN MATCHES THE COMMITTED RUN
    ```
    and exits with code 0. The steps were walked in a fresh clone on 27 Nov 2026 and ended in the verdict line
    above.

The draft of the analysis stage (`../paper/draft.pdf`) is built from these files in two more steps, which are not
part of the session above and change no result file. Step 16 needs the manuscript folder (`../paper` with
`main.tex`, `refs.bib` and `build_pdf.sh`), which is kept outside this repository:
```
.venv/bin/python make_draft_numbers.py                        # 15: numbers_analysis.tex and five table bodies in paper/
.venv/bin/python make_print_figures.py                        # 15b: the four figures at the size of the page
cd ../paper && bash build_pdf.sh                              # 16: copies them and the four figures, runs pdflatex and bibtex
```
Step 15 prints `wrote .../numbers_analysis.tex (223 macros) and 5 table bodies: ...`; step 16 ends with
`wrote draft.pdf; errors, undefined references or overfull lines in the final pass: 0`.

`check_rerun.py` compares every computed value: numbers in the JSON files and CSVs within a relative tolerance of
1e-9 (raw floats may differ in the last digits), the arrays `m_theta` and `m_omega` of `sizes_margins.npz`
element by element with the same tolerance (by value, not by file hash, because the zip container stores write
times), all other values and every `\newcommand` value in `numbers.tex` exactly. It ignores timing and input hashes. Timing: the
JSON keys `runtime_s`, `started` and any key starting with `seconds`, the CSV columns starting with `seconds` (`seconds`
in `sizes_points.csv`, `seconds_cv` and `seconds_total` in `compare_per_seed.csv`), the macro `\runtimeMin` and the
comment lines of `numbers.tex`. Input hashes: every JSON key and CSV
column whose name contains `sha256`, in every file, so a hash that a later result file stores is ignored too and
is named in the `Ignored` line. In the committed files these are `settings/input_sha256` in `relation.json` and
`input/sha256`, `input/sha256_lf`, `input/sha256_crlf` and `relation_json/input_sha256_in_relation_json` in
`fig_facts.json`, all hashes of `sizes_points.csv`, which changes with every run because of the `seconds` column;
`sizes_points.csv` itself is compared cell by cell. Log files are not compared. A file missing on either side is reported as `MISSING` with
its path and counts as a difference. If anything else differs, the file's line shows how many values differ, the
first five (old -> new) and the largest relative difference, |old - new| / max(|old|, |new|), with its place (for
a CSV: the row, its key columns such as size, seed and model, and the column). The last line is then
`RERUN DIFFERS: n file(s)` with exit code 1. The recorded versions in `compare.json` and `sizes.json`
(`settings/versions/...`) are compared too, so a rerun under another Python version shows up there.

The random forest numbers reproduce exactly only in the pinned environment on the same platform (Windows 11,
Python 3.14.5). On another platform (for example macOS or Linux) forest numbers move by about 1% and the
high-degree `ridge_wide` numbers by about 1e-6 relative. The largest relative difference in each file's line tells
such a move (about 1e-2 on forest rows, about 1e-6 on high-degree ridge rows) from a real difference. The forest
fits use all CPU cores, so the comparison and the size run take longer on a machine with fewer cores.

`run_compare.py` calls `make_paper_numbers.py` at the end, so step 7 also writes `paper/numbers.tex` and
`paper/fig_prelim.pdf`. Running `make_paper_numbers.py` by itself rewrites `paper/` from the files in `results/`.
`run_compare.py --quick` is a short check of the whole chain; it writes only to `results_quick/` and `paper_quick/`.

Every file in `results/` and `paper/` comes from one run of the commands above with this code. The master seed is
20261109. `test_compare.py` also checks that the ridge part of the comparison reproduces `results/results.json`.
`compare_results.py old/results.json new/results.json` still compares a single `results.json`; for a whole rerun use
`check_rerun.py`.

## What the files are
Size run (`run_sizes.py`), pilot (`pilot_ridge_grid.py`) and relation analysis (`analyze_relation.py`), all in
`results/`. MSE is in N^2 m^2; success is a fraction (the paper prints %).
- `sizes_points.csv`: one row per fitted model, 5 sizes x 10 training sets x 5 models = 250 rows; chosen setting,
  CV MSE, test MSE, success at four angle tolerances and the near-upright diagnostics on three probe boxes;
  `seconds` is wall time.
- `sizes_cv_table.csv`: one row per (size, seed, family, setting): mean CV MSE, its SE over folds, warnings.
- `sizes.json`: settings, grids (the frozen wide grid included), seed streams, package versions, start time, run
  time, expert acceptance counts and the expert's success rate on the 500 test starts at each angle tolerance.
- `sizes_log.txt`: the size-run log (command, versions, one line per training set, run time).
- `sizes_margins.npz`: float32 arrays `m_theta` and `m_omega` of shape (250, 500), in the row order of
  `sizes_points.csv`.
- `pilot_ridge_grid_first.csv`, `pilot_ridge_grid_first_log.txt`: the pilot on the candidate grid.
- `pilot_ridge_grid.csv`, `pilot_ridge_grid_log.txt`: the pilot on the extended grid the size run uses.
- `relation.json`: every rank correlation with its interval, number of points and share of undefined resamples,
  every predictor comparison D, the 2 x 2 counts, the probe-box sensitivity, settings and the sha256 of the
  `sizes_points.csv` it read.
- `relation_table.csv`: the same as a flat table, one row per statistic.
- `summary_by_size.csv`: per size and model, mean, SE and bootstrap interval of test MSE and success, paired
  differences, and the zero-success bound where it applies.
- `relation_log.txt`: the analysis log (command, versions, input hash, the headline lines).
