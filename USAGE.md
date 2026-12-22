# Usage

## 1. Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run a simulation

```bash
./local_sim.sh
```

This runs the proposed algorithm and PDGRL with 20 different seeds, and saves everything in a new `local_sim_<time>/` folder.

| Option | What it does | Default |
|---|---|---|
| `--num_runs=5` | Number of seeds | 20 |
| `--first_seed=2000` | First seed. Each run after that adds 1 | 1049 |
| `--include_algos=new,softmax` | Algorithms to run (commas, no spaces) | `new,pdgrl` |
| `--system_params=<file>` | The queues to simulate | 2 identical queues |
| `--learning_params=<file>` | The learning settings | See `load_params.py` |
| `--store_qtable=ON` | Also save what `new` and `softmax` learned | `OFF` |
| `--help` | Opens the manual page | |

For example:

```bash
./local_sim.sh --num_runs=5 --system_params=params/system/unequal_loads.yaml --include_algos=new,pdgrl,softmax,coin
```

## 3. Plot the results

```bash
python3 visualize.py
```

This plots the newest simulation, and saves the plots and a table in `local_sim_<time>/visualizations/`.

| Option | What it does | Default |
|---|---|---|
| `--show_algos=new,pdgrl` | Algorithms to show | All that were run |
| `--x_axis=0.1,0.9` | Range of ρ to show | The whole sweep |
| `--compare_to=cmu` | Baseline of the difference plot (`none` to skip it) | `pdgrl` |
| `--error_bars=sd` | `ci95` (95% confidence interval) or `sd` (standard deviation) | `ci95` |
| `--sim_folder=<dir>` | The simulation to plot | The newest |
| `--save_to=<dir>` | Where to save | `visualizations/` in the simulation folder |
| `--q_heatmaps=OFF` | Heatmaps of the learned policy (`ON` or `OFF`) | `ON` |
| `--n_heatmaps=OFF` | Heatmaps of the visit counts (`ON` or `OFF`) | `ON` |
| `--compare_lb_tables=OFF` | Tables comparing `new` and `softmax` (`ON` or `OFF`) | `ON` |
| `--num_vis_rhos=5` | How many ρ values get heatmaps and tables | 10 |
| `--yes` | Answer yes to every question | |
| `--help` | Opens the manual page | |

The heatmaps and comparison tables show what `new` and `softmax` learned. They need a simulation that was run with `--store_qtable=ON`:

```bash
./local_sim.sh --include_algos=new,softmax --store_qtable=ON
```

## Algorithms

| Name | How it picks a queue |
|---|---|
| `new` | Proposed: learns a fixed priority order, without seeing queue lengths |
| `softmax` | Proposed: learns a random split (e.g. 80/20), without seeing queue lengths |
| `pdgrl` | Baseline from the literature: learns from the queue lengths |
| `cmu` | cμ rule: always the highest service rate. Optimal when links are always on |
| `coin` | Evenly at random |

## Use your own parameters

Copy a file from `params/system/` and change the values. All four lines are required:

```yaml
name: my_system
prob_success: [0.9, 0.5]   # chance that serving each queue works
load_split: [0.6, 0.4]     # share of the load of each queue
link_uptime: [0.5, 0.5]    # how often each link is on (1 = always)
```

For more queues, add a value to each list.

A learning file (`params/learning/`) needs a name, and only the settings you want to change:

```yaml
name: small_tau
TAU: 0.001
```

## Quick test

Full runs take a while. To check that everything works, use `quick.yaml`, which shortens the training and the final episode:

```bash
./local_sim.sh --num_runs=2 --learning_params=params/learning/quick.yaml
```

The results will be noisy, so don't use them for anything else.
