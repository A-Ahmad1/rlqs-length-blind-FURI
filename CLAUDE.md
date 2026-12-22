# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

FURI research code: a length-blind RL scheduler ("new"/Proposed, 2^N states) compared with PDGRL, the cμ rule, softmax and a coin flip, for N queues sharing one server with ON/OFF links. README.md covers the model and options, USAGE.md is the short guide, and RESULTS.md holds the published results (with PNGs in `results/`).

## Commands

There is no build, linter or test suite. Code is checked by running simulations.

```bash
pip install -r requirements.txt
python3 queueing_rl.py --new                                  # one sweep of one algorithm (--new/--pdgrl/--cmu/--softmax/--coin)
python3 load_params.py --system_params=<file.yaml>            # only check yaml files
./local_sim.sh --num_runs=1 --include_algos=new,coin \
    --system_params=params/system/slow_busy_queue.yaml \
    --learning_params=params/learning/quick.yaml              # quick end-to-end run (~30 s)
python3 visualize.py                                          # plots the newest local_sim_*/ folder
./local_sim.sh --help                                         # man page (man/local_sim.sh.1)
```

A full sweep with default settings takes about 25 s on 12 cores, and 20 seeds of new+pdgrl take about 14 min. `params/learning/quick.yaml` gives noisy results, so only use it to check that things run.

**Verifying a change:** results are deterministic for a given code, parameters and `--numba_seed`. So a refactor or feature that shouldn't change the results is checked by running the old and new code in scratch copies and comparing the output CSVs byte for byte with `cmp`. Timing comparisons use full-length runs (default learning params) with nothing else running.

## Architecture

- **Parameters are compile-time constants.** `load_params.py` parses `--system_params`/`--learning_params` with `parse_known_args` *at import time*. `queueing_rl.py` turns them into module globals (`N_queue`, `KMAX`, `RHO_VALS`, …), and the `@njit` functions treat those as constants. Spawned worker processes re-import the module, so they get the same values. Parameters can't change while the program runs. A new parameter needs a default and a check in `load_params.py`, plus a line in `simulation_params.txt` (written in `main`).
- **One shared simulation loop.** `simulate(algo, …)` in `queueing_rl.py` runs every algorithm (selected by the int constants `NEW, PDGRL, CMU, SOFTMAX, COIN`): first-visit Monte Carlo training for `num_episodes - 1` episodes, then one final ε = 0 episode of `KMAX` slots that measures the backlog. NEW and PDGRL differ only in their state index, plus PDGRL's LCQ fallback outside buffer U. CMU and COIN skip training. Algorithm-specific choices live in their own functions (`cmu_action`, `coin_action`, `softmax_action`, `softmax_update`).
- **Results pipeline.** Each `worker_<algo>(i, rho, numba_seed, store_qtable)` returns `i, {name: value}`. `main` gathers these into `results` (one row per ρ), rewrites `checkpoint.npz` atomically (temp file + `os.replace`) after every ρ, and at the end writes one CSV per entry of `CSV_FILES`. A value with several numbers per ρ becomes columns `name_0, name_1, …`. Then the checkpoint is deleted. To add a tracked result, return it from the workers and add it to `CSV_FILES`. The q-table (`--store_qtable=ON`, new/softmax only) has its own long-format writer, `save_qtable_csv`.
- **Seeds.** Each ρ gets its own seed from `SeedSequence([numba_seed, i])`, so the results don't depend on the number of workers.
- **`local_sim.sh`** validates its options and YAML before creating `local_sim_<time>/`, copies the code and YAML into that folder, and runs the copies sequentially (one seed × algorithm at a time, each run parallel over ρ). Editing the code during a run doesn't affect it.
- **`visualize.py`** reads every finished `<ALGO>_simulation_*/` in a sim folder, and stops if runs have different parameters (ignoring `numba_seed` and `num_workers`) or a duplicate seed. The `_detailed` plots (8/9 capacity marks) are made only for 2 queues with varying links. With saved q-tables it also makes `q_heatmaps/<algo>/`, `n_heatmaps/<algo>/` and `compare_lb_tables/`, all from `summarize_q_tables`. The functions in `LENGTH_BLIND` repeat the action rules of `choose_action`/`softmax_action`, so change them together. Its man page is `man/visualize.py.1`.
- **Queue numbering.** Queues start at 0 everywhere, and bit i of a "new"/softmax state index is queue i (state 6 = binary 110 = queues 1 and 2).
- **Scale limits.** new/softmax tables are 2^N × N. PDGRL's is (U+1)^N × 2^N, which numba can't allocate at 11 queues with U = 20.

## Working conventions (from the project owner)

- Keep code simple and readable. Avoid dense or clever abstractions.
- When asked for a proposal or discussion, don't build. For a "full build proposal", build and test in a scratch copy, show the diff and results, and apply to the repo only after approval.
- Never commit or push. The owner commits.
- No backwards compatibility: assume every run folder was made by the current code. If a change needs new runs, say so instead of adding code for old formats.
- Never delete files a user might want to keep (results, plots) without asking. Warn and ask y/N, with `--yes` to skip the question. Routine cleanup, like `checkpoint.npz`, is fine.
- Simulation output (`local_sim_*/`, `*_simulation_*/`) is git-ignored. Published figures are copied into `results/` by hand.
