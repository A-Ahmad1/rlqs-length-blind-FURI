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
| `--help` | Opens the manual page | |

For example:

```bash
./local_sim.sh --num_runs=5 --system_params=params/system/unequal_loads.yaml --include_algos=new,pdgrl,softmax,coin
```

## 3. Plot the results

Open `analysis.ipynb` with a Python kernel and run all the cells. It uses the newest `local_sim_<time>/` folder, and saves the plots there.

To plot an older run, set `SIM_FOLDER` in the first code cell.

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

Full runs take a while. To check that everything works, save this as `params/learning/quick.yaml`:

```yaml
name: quick
num_episodes: 2000
KMAX: 50000
```

```bash
./local_sim.sh --num_runs=2 --learning_params=params/learning/quick.yaml
```

The results will be noisy, so don't use them for anything else.
