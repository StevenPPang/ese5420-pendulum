# Low imitation error, unstable controller? A pendulum imitation-learning study

ESE 5420 final project (Topic 14), early draft.

Question: when models imitate an LQR pendulum expert, does lower test torque MSE go with higher closed-loop success?

Result so far (10 training seeds, 40 trajectories each; test torque MSE on 100 expert test trajectories, 20000
pairs; closed-loop success on 500 test starts; mean +/- SE over seeds, 95% bootstrap interval in parentheses):
degree-1 ridge, MSE 0.1408 +/- 0.0008 (0.1395-0.1424), success 0.000 +/- 0.000 (0.000-0.000); ridge chosen by
cross-validation, MSE 0.0465 +/- 0.0016 (0.0437-0.0495), success 0.000 +/- 0.000 (0.000-0.000); random forest,
MSE 0.0125 +/- 0.0010 (0.0108-0.0147), success 0.434 +/- 0.118 (0.213-0.651); MLP, MSE 0.0004 +/- 0.0002
(0.0001-0.0007), success 0.959 +/- 0.005 (0.951-0.969). Across the four methods, lower MSE goes with higher success,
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
| `results/` | Baseline run: `check_gym.json`, `results.json`, `per_seed.csv`, `cv_table.csv`, `run_log.txt`; comparison run: `compare.json`, `compare_per_seed.csv`, `compare_cv_table.csv`, `compare_log.txt` |
| `paper/numbers.tex` | LaTeX macros with every number the draft quotes |
| `paper/fig_prelim.pdf` | Preliminary figure for the draft |
| `baseline.txt`, `baseline.png` | The baseline write-up and its figure (A: MSE vs success; B: CV curve) |

## Run it
Tested with Python 3.14.5; package versions are pinned in `requirements.txt`.
```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python
cp -r results results_committed                          # keep the committed numbers to check the rerun against
.venv/bin/python -m pytest -q                            # 25 passed
.venv/bin/python check_gym.py                            # writes results/check_gym.json
.venv/bin/python run_baseline.py                         # writes the baseline files in results/ and baseline.png
.venv/bin/python compare_results.py results_committed/results.json results/results.json
.venv/bin/python run_compare.py                          # writes results/compare*, then paper/ (about 4 min)
```
`run_compare.py` calls `make_paper_numbers.py` at the end, so the last command also writes `paper/numbers.tex` and
`paper/fig_prelim.pdf`. Running `make_paper_numbers.py` by itself rewrites `paper/` from the files in `results/`.
`run_compare.py --quick` is a short check of the whole chain; it writes only to `results_quick/` and `paper_quick/`.

Every file in `results/` and `paper/` comes from one run of the commands above with this code. The master seed is
20261109. `compare_results.py` checks a rerun: with the same seed and package versions it prints
`0 field(s) differ` (raw floats may differ in the last digits; the comparison uses a 1e-9 relative tolerance).
`test_compare.py` also checks that the ridge part of the comparison reproduces `results/results.json`. Other package
versions can change the random forest and MLP numbers.

Run time on my machine (Windows 11, Python 3.14.5): tests 18.9 s, `run_baseline.py` 2.8 s, `run_compare.py`
228.4 s (3.8 min, 22-25 s per seed). The random forest fits use all CPU cores, so the comparison takes longer on a
machine with fewer cores.
