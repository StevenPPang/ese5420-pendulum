# Low imitation error, unstable controller? A pendulum imitation-learning study

ESE 5420 final project (Topic 14), early draft.

Question: when models imitate an LQR pendulum expert, does lower test torque MSE go with higher closed-loop success?

Result so far (10 training seeds, 40 trajectories each; test torque MSE on 100 expert test trajectories, 20000
pairs; closed-loop success on 500 test starts; mean +/- SE over seeds, 95% bootstrap interval in parentheses):
degree-1 ridge, MSE 0.1408 +/- 0.0008 (0.1395-0.1424), success 0.000 +/- 0.000 (0.000-0.000); ridge chosen by
cross-validation, MSE 0.0465 +/- 0.0016 (0.0437-0.0495), success 0.000 +/- 0.000 (0.000-0.000); random forest,
MSE 0.0125 +/- 0.0010 (0.0108-0.0147), success 0.434 +/- 0.118 (0.213-0.651); MLP, MSE 0.0004 +/- 0.0002
(0.0001-0.0007), success 0.959 +/- 0.005 (0.951-0.969); the paper prints MSE to 4 significant figures (MLP
0.0003514). Across the four methods, lower MSE goes with equal or higher success (both ridge models have zero
success),
but within the random forest a similar MSE can give very different outcomes (seed 4: MSE 0.0096, success 0.652;
seed 8: MSE 0.0102, success 0.000). `results/compare_log.txt` has the per-seed lines and paired differences;
`baseline.txt` has the baseline write-up.

## Files
| File | What it is |
|---|---|
| `pendulum_il/sim.py` | Pendulum-v1 dynamics, LQR gain, clipped expert, batched rollout, success test |
| `pendulum_il/data.py` | One master seed split into independent streams; expert-stabilized starts (rejection sampling); datasets |
| `pendulum_il/baseline.py` | Ridge + polynomial pipeline, 8-setting grid, 5-fold CV grouped by trajectory |
| `pendulum_il/compare.py` | Random forest and MLP pipelines, their 8-setting grids, their seed stream, grouped CV on given folds, joint paired bootstrap |
| `pendulum_il/stats.py` | Standard error, binomial SE, bootstrap and paired bootstrap, zero-success upper bound |
| `check_gym.py` | Checks the simulator against Gymnasium (one-step agreement, outcome agreement) and the expert's coverage |
| `run_baseline.py` | Ridge baseline: test sets, 10 seeds x 40 trajectories, CV, test MSE, closed loop, figure |
| `run_compare.py` | Degree-1 ridge, CV-chosen ridge, random forest and MLP on the same folds and test sets; writes the comparison files, then calls `make_paper_numbers.py` |
| `make_paper_numbers.py` | Reads `results/compare.json` and `results/check_gym.json`; writes `paper/numbers.tex` and `paper/fig_prelim.pdf` |
| `test_pendulum_il.py` | 11 correctness tests for the simulator, data, baseline and statistics |
| `test_compare.py` | 14 tests for the comparison, including reproduction of the committed ridge numbers |
| `compare_results.py` | Compares two `results.json` files with a relative tolerance |
| `check_rerun.py` | Checks a whole rerun (`results/` and `paper/numbers.tex`) against the committed files, ignoring timing fields |
| `test_check_rerun.py` | 4 tests for `check_rerun.py` |
| `results/` | Baseline run: `check_gym.json`, `results.json`, `per_seed.csv`, `cv_table.csv`, `run_log.txt`; comparison run: `compare.json`, `compare_per_seed.csv`, `compare_cv_table.csv`, `compare_log.txt` |
| `paper/numbers.tex` | LaTeX macros with every number the draft quotes |
| `paper/fig_prelim.pdf` | Preliminary figure for the draft |
| `baseline.txt`, `baseline.png` | The baseline write-up and its figure (A: MSE vs success; B: CV curve) |

## Run it
Tested with Python 3.14.5; package versions are pinned in `requirements.txt`. Start in a fresh clone, or in this
folder while `results/` and `paper/` still hold the committed files. Step 3 keeps a copy of those files; do it once,
before anything is rerun (if `results_committed/` already exists, the copy command would put a second copy inside it).

Windows (PowerShell, in the project folder):
```
python -m venv .venv                                         # 1
.venv\Scripts\python -m pip install -r requirements.txt      # 2
Copy-Item -Recurse results results_committed                 # 3
Copy-Item -Recurse paper paper_committed
.venv\Scripts\python -m pytest -q                            # 4
.venv\Scripts\python check_gym.py                            # 5
.venv\Scripts\python run_baseline.py                         # 6
.venv\Scripts\python run_compare.py                          # 7
.venv\Scripts\python check_rerun.py results_committed results --paper-old paper_committed --paper-new paper   # 8
```

macOS (Terminal, in the project folder):
```
python3 -m venv .venv                                        # 1
.venv/bin/python -m pip install -r requirements.txt          # 2
cp -R results results_committed                              # 3
cp -R paper paper_committed
.venv/bin/python -m pytest -q                                # 4
.venv/bin/python check_gym.py                                # 5
.venv/bin/python run_baseline.py                             # 6
.venv/bin/python run_compare.py                              # 7
.venv/bin/python check_rerun.py results_committed results --paper-old paper_committed --paper-new paper       # 8
```

What each step prints when all is well, and how long it took on my machine (Windows 11, Python 3.14.5,
16 logical processors):
1. Creates `.venv/`; prints nothing.
2. pip's install messages, ending with `Successfully installed ...`.
3. Copies `results/` to `results_committed/` and `paper/` to `paper_committed/`; prints nothing.
4. `29 passed` (11 + 14 + 4 tests); about 19 s.
5. The Gymnasium check as JSON; writes `results/check_gym.json`.
6. The baseline lines (test sets, one line per seed, summary per method, expert gain, diagnostics), ending with
   `runtime ... s`; writes the baseline files in `results/` and `baseline.png`; about 3 s.
7. The command, sizes and versions, one line per seed, the summary per method and the paired differences, then
   `runtime ... s (... min)` and `wrote paper/numbers.tex (77 macros) and paper/fig_prelim.pdf`; writes
   `results/compare*` and `paper/`; about 4 min (231.8 s in the committed run, 22-24 s per seed).
8. One line per file, all `same`:
   ```
   results.json          same
   compare.json          same
   check_gym.json        same
   per_seed.csv          same
   cv_table.csv          same
   compare_per_seed.csv  same
   compare_cv_table.csv  same
   numbers.tex           same
   Ignored (timing, relative tolerance 1e-09 for numbers): results.json: runtime_s; compare.json: per_seed[*]/seconds_cv, per_seed[*]/seconds_total, runtime_s, settings/started; compare_per_seed.csv: seconds_cv, seconds_total; numbers.tex: \runtimeMin
   RERUN MATCHES THE COMMITTED RUN
   ```
   and exit code 0.

`check_rerun.py` compares every computed value: numbers in the JSON files and CSVs within a relative tolerance of
1e-9 (raw floats may differ in the last digits), all other values and every `\newcommand` value in `numbers.tex`
exactly. It ignores only timing: the JSON keys `runtime_s`, `started` and any key starting with `seconds`, the CSV
columns `seconds_cv` and `seconds_total`, the macro `\runtimeMin` and the comment lines of `numbers.tex`. If
anything else differs, the file's line shows how many values differ and the first five (old -> new), and the last
line is `RERUN DIFFERS: n file(s)` with exit code 1. The recorded versions in `compare.json`
(`settings/versions/...`) are compared too, so a rerun under another Python version shows up there.

Other package versions or another platform (for example the Mac instead of this Windows PC) may change the random
forest and MLP numbers slightly; `check_rerun.py` then shows exactly which values moved. The forest fits use all
CPU cores, so the comparison takes longer on a machine with fewer cores.

`run_compare.py` calls `make_paper_numbers.py` at the end, so step 7 also writes `paper/numbers.tex` and
`paper/fig_prelim.pdf`. Running `make_paper_numbers.py` by itself rewrites `paper/` from the files in `results/`.
`run_compare.py --quick` is a short check of the whole chain; it writes only to `results_quick/` and `paper_quick/`.

Every file in `results/` and `paper/` comes from one run of the commands above with this code. The master seed is
20261109. `test_compare.py` also checks that the ridge part of the comparison reproduces `results/results.json`.
`compare_results.py old/results.json new/results.json` still compares a single `results.json`; for a whole rerun use
`check_rerun.py`.
