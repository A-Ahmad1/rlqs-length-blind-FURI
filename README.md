# Continuation Branch

This branch is a WIP built off main. It goes beyond what was presented at Fulton Forge, and may or may not be completed.

# Reinforcement Learning for Queue Scheduling with a Reduced State Space

Undergraduate research under the Fulton Undergraduate Research Initiative (FURI) at Arizona State University, mentored by Dr. Ahmed Ewaisha.

This project studies a reinforcement learning (RL) scheduler for a single server shared by several queues. The scheduler learns which queue to serve **without knowing how many packets are in each queue**. That shrinks the Q-table from (U+1)<sup>N</sup> states to 2<sup>N</sup>. The code simulates both the proposed algorithm and the PDGRL benchmark from the literature [1], then compares their average backlog across a sweep of system utilizations.

## The problem

- **N queues** share one server. In each time slot, packets arrive at queue *i* according to a Poisson process with rate λ<sub>i</sub>.
- The server picks **one queue to serve** per slot. Service succeeds with probability p<sub>i</sub> (an erasure channel), removing one packet.
- **Links can go down.** In each slot, queue *i*'s link to the server is on with probability c<sub>i</sub> (its uptime), independently of everything else. A queue can't be served while its link is off, but packets still arrive. The scheduler sees which links are on before it acts, while the outcome of a service attempt (p<sub>i</sub>) is hidden until after. Set every `link_uptime` to 1 to keep every link on.
- **Cost:** the total number of packets left in the system after each slot. By Little's Law, minimizing average backlog also minimizes average delay.
- **Utilization ρ** sets how heavily the system is loaded. ρ close to 1 is the heavy-traffic regime.

With every link always on, the optimal policy is known (the cμ rule [2]), so it gives a ground truth for checking whether a learned policy is optimal.

## Algorithms

| | State the agent sees | Q-table size | 2 queues, U = 1000 | 4 queues, U = 1000 |
|---|---|---|---|---|
| **PDGRL** [1] | Length of each queue, truncated at buffer size U (falls back to Longest Connected Queue outside it) | (U+1)<sup>N</sup> | 1,002,001 states | ≈ 1.0 × 10<sup>12</sup> states |
| **Proposed** | Whether each queue is empty or non-empty | 2<sup>N</sup> | 4 states | 16 states |

### State with variable connections

The table above is for links that are always on. With `VARIABLE_CONNECTIONS = True`:

- **PDGRL** also sees one on/off bit per link, so its Q-table grows to (2(U+1))<sup>N</sup> states.
- **Proposed** stays at 2<sup>N</sup> states. The non-empty and connected statuses are truncated into a single bit per queue: 1 means the queue is non-empty **and** connected, and 0 means it is empty **or** disconnected. The agent can't tell which of the two caused a 0.

### Implementation note

The PDGRL algorithm in [1] is *model-based*. It counts observed transitions to estimate P̂(s′ | s, a), solves the estimated MDP with value iteration, and decides once per episode (with probability ε<sub>k</sub>) whether to explore.

This code keeps PDGRL's structure: the truncated state space with buffer size U, the Longest Connected Queue fallback outside it, and exploration that decays as 1/√k. But it learns the Q-table *model-free*, with **first-visit Monte Carlo control**. After each episode it averages the observed discounted returns (γ = 0.95) into Q(s, a), then updates an ε-greedy policy for each state, with ε<sub>k</sub> = ε<sub>0</sub> / (√k + 1). The final episode, which measures the average backlog, uses the learned policy with no exploration (ε = 0). Both algorithms only choose among queues that can be served (non-empty and connected). The proposed algorithm and the PDGRL baseline use the **same** learning loop and differ only in the state space, so the comparison isolates the effect of the state representation.

Why the proposed state works here: the cμ rule serves the non-empty queue with the highest service rate. That decision depends only on *which* queues are non-empty, so the optimal policy is representable with 2<sup>N</sup> states. With random connectivity, the optimal action may depend on queue lengths, and that is what the experiments on this branch will test.

## Simulation defaults

These are the defaults, set in `load_params.py`. Use other values with a yaml file (see [Changing the parameters](#changing-the-parameters)):

| Parameter | Value |
|---|---|
| Number of queues `N_queue` | 2 (the length of `prob_success`) |
| Service success probabilities `prob_success` | p = [0.9, 0.9] |
| Load split across queues `load_split` | [0.5, 0.5] |
| Link uptimes `link_uptime` | c = [0.5, 0.5] (all 1 = always on) |
| Utilization sweep `RHO_VALS` | 100 values from 0.10 to `RHO_MAX` |
| Training episodes `num_episodes` | 20,000 |
| Time slots per training episode `K_time_slots` | 1,000 |
| Time slots in the final (averaging) episode `KMAX` | 1,000,000 |
| Buffer size `BUFFER_SIZE_U` (PDGRL only) | 20 by default; the poster's results use U = 1 and U = 1000 |
| Discount factor `gamma` | 0.95 (`--softmax` uses `SOFTMAX_GAMMA` = 0.99) |
| Softmax temperature `TAU` (`--softmax` only) | 0.003, relative to Q. Smaller is closer to a fixed order, larger is closer to an even split |

`RHO_MAX` is the largest stable utilization. Links that go down reduce the load the server can handle: for every subset S of queues, Σρ<sub>i</sub> over S must stay below 1 − Π(1 − c<sub>i</sub>). It is 0.75 with the defaults above, and 1 when every link is always on.

Each ρ value is independent, so the sweep runs in parallel with `concurrent.futures.ProcessPoolExecutor`, one ρ per CPU core.

## Results

The results from this branch are in [RESULTS.md](RESULTS.md): a baseline against the cμ rule, the 8/9 stability limit when links vary, and the softmax version that goes past it. The rest of this section is about the earlier poster results.

These results are for links that are always on.

<!-- TODO: add the final comparison figure from the current poster, e.g. results/two_queue_comparison.png, and uncomment:
![Average backlog vs. utilization for the proposed algorithm, PDGRL, the cμ rule, and LCQ](results/two_queue_comparison.png)
-->

With 20,000 episodes × 1,000 time slots in the 2-queue system, the proposed algorithm's average backlog matched the optimal cμ rule across the utilization sweep, including heavy traffic (ρ > 0.9). It also stayed below PDGRL (U = 1 and U = 1000) and Longest Connected Queue as ρ approached 1. So, in this setting, per-queue length information was not needed to learn the optimal action.

These results were presented at the FURI Research Expo on December 4th, 2026:

![POSTER PREVIEW](./Ahmad_FURI.png)

[Link to ASU FURI Website](https://forge.engineering.asu.edu/furiproject/computational-analysis-of-an-improved-reinforcement-learning-queueing-algorithm/)

**Limitations.** The proposed algorithm has only been tested on this simplified system, where a known non-RL policy (the cμ rule) is already optimal. Next steps are more complex systems (random connectivity, routing, Markov-modulated arrivals) and a formal proof of delay or throughput optimality.

## Running it

For a short guide, see [USAGE.md](USAGE.md). The details are below.

### Requirements

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Choosing an algorithm

The script contains five algorithms, and each run uses one of them. Choose it with a flag (exactly one is required):

| Flag | Algorithm |
|---|---|
| `--new` | The proposed algorithm |
| `--pdgrl` | The PDGRL baseline |
| `--cmu` | The cμ rule [2]: always serve the available queue with the highest service rate. It learns nothing, and is optimal when every link is always on |
| `--softmax` | A version of the proposed algorithm that learns a random split between the queues (e.g. 80/20) instead of a fixed priority order. It sees the same 2<sup>N</sup> states |
| `--coin` | A coin flip: picks evenly at random among the available queues. It learns nothing, so it shows whether a learned split is better than a random one |

### Changing the parameters

Two yaml files hold the parameters, so you don't have to edit the code:

| Option | Contents | Examples |
|---|---|---|
| `--system_params=<file>` | The queueing system: `name`, `prob_success`, `load_split` and `link_uptime`. All four are required | `params/system/` |
| `--learning_params=<file>` | How the algorithms learn: `name`, plus any of `num_episodes`, `K_time_slots`, `KMAX`, `gamma`, `epsilon`, `BUFFER_SIZE_U`, `TAU` and `SOFTMAX_GAMMA`. Anything left out keeps its default | `params/learning/` |

For example, `params/system/unequal_loads.yaml`:

```yaml
name: unequal_loads
prob_success: [0.9, 0.9]
load_split: [0.6, 0.4]
link_uptime: [0.5, 0.5]
```

Both options work with `queueing_rl.py` and `local_sim.sh`:

```bash
python3 queueing_rl.py --softmax --system_params=params/system/unequal_loads.yaml
./local_sim.sh --system_params=params/system/unequal_loads.yaml --learning_params=params/learning/small_tau.yaml
```

Only the ratios in `load_split` matter, so thirds can be written `[2, 1]`. Write numbers out in full: yaml reads `1e6` as text. A file with a mistake stops the program before it runs anything. Both names and all the values are saved in `simulation_params.txt`.

### Random seed

The simulation is compiled with [Numba](https://numba.pydata.org/), which has its own random number generator. Set its seed with `--numba_seed` (default: 1049):

```bash
python3 queueing_rl.py --new --numba_seed=7
```

Each ρ value gets its own seed, computed from `--numba_seed` and its position in the sweep. Running the same code with the same parameters, seed, and package versions gives the same results, no matter how many workers are used. The seed is saved in `simulation_params.txt`.

### Running locally

```bash
python3 queueing_rl.py --new
python3 queueing_rl.py --pdgrl
```

With the defaults, a full sweep of one algorithm takes about 25 seconds on a 12-core machine. For a quicker test, lower `num_episodes` and `KMAX` with a learning file.

### Running many seeds

`local_sim.sh` runs the proposed algorithm and PDGRL for 20 seeds (1049, 1050, ...), one run after another. Change the number of seeds with `--num_runs`, and choose the algorithms with `--include_algos`, a comma-separated list (no spaces) of `new`, `pdgrl`, `cmu`, `softmax` and `coin`:

```bash
./local_sim.sh
./local_sim.sh --num_runs=5
./local_sim.sh --include_algos=new,pdgrl,softmax
```

To also save the learned q-table and visit counts of `new` and `softmax`, add `--store_qtable=ON`. `visualize.py` then makes heatmaps and tables of them. With more than 10 queues, `local_sim.sh` warns and asks before going ahead, since the table doubles in size with every queue. `--yes` answers yes without asking, e.g. for scripts.

All the runs go in one new folder, `local_sim_<time>/`, along with a copy of the code and yaml files that produced them. With the defaults, 20 seeds take about 14 minutes on a 12-core machine.

To see every option, open the manual page:

```bash
./local_sim.sh --help
```

### Plotting the results

`visualize.py` plots the newest `local_sim_<time>/` folder, averaged over its seeds, with error bars:

```bash
python3 visualize.py
python3 visualize.py --show_algos=pdgrl,softmax --x_axis=0.1,0.7
```

It saves these files in `local_sim_<time>/visualizations/`, replacing files with the same name from the last time:

| File | Contents |
|---|---|
| `backlog.png` | Average total packets vs. ρ |
| `backlog_log.png` | The same, on a log scale |
| `backlog_detailed.png`, `backlog_log_detailed.png` | The same two plots, with lines at 8/9 of capacity and at full capacity, and shading where the proposed algorithm is unstable. Only for 2 queues with links that vary |
| `queue_backlog.png`, `queue_backlog_log.png` | The average packets in each queue vs. ρ, with one panel per algorithm |
| `difference_from_pdgrl.png` | How far each algorithm is from PDGRL, in % |
| `table.csv` | The averages and error bars at every ρ |
| `q_heatmaps/<algo>/rho_*.png` | The learned policy: the chance of serving each queue in each state, with one image per ρ |
| `n_heatmaps/<algo>/rho_*.png` | How many training episodes served each queue in each state |
| `compare_lb_tables/rho_*.csv` | The exact q-values, visit counts, gaps and chances of the length-blind algorithms, side by side. The `README.md` in that folder explains the columns |

The last three need q-tables, so they are only made for `new` and `softmax`, and only if the simulation was run with `--store_qtable=ON`. If some already exist, `visualize.py` prints a WARNING and asks before making more. Answering no skips only that output. It never deletes old ones.

Queues are numbered from 0, and binary digit i of a state is queue i, starting from the right. With 3 queues, state 6 is `110`: queues 1 and 2 can be served, and queue 0 can't.

| Option | What it does | Default |
|---|---|---|
| `--sim_folder=<dir>` | The simulation to plot | The newest |
| `--save_to=<dir>` | Where to save the files | `visualizations/` in the simulation folder |
| `--show_algos=new,pdgrl` | Algorithms to show | All that were run |
| `--compare_to=cmu` | Baseline of the difference plot, or `none` to skip it | `pdgrl` |
| `--x_axis=0.1,0.9` | Range of ρ to show | The whole sweep |
| `--error_bars=sd` | `ci95` (95% confidence interval) or `sd` (standard deviation) | `ci95` |
| `--q_heatmaps=OFF` | `ON` or `OFF`: heatmaps of the learned policy | `ON` |
| `--n_heatmaps=OFF` | `ON` or `OFF`: heatmaps of the visit counts | `ON` |
| `--compare_lb_tables=OFF` | `ON` or `OFF`: tables comparing the length-blind algorithms | `ON` |
| `--num_vis_rhos=5` | How many of the simulated ρ values get heatmaps and tables, evenly spaced | 10 |
| `--yes` | Answer yes to every question, e.g. for scripts | |
| `--help` | Opens the manual page | |

The difference plot always uses 95% confidence intervals.

### Running on an HPC cluster (Slurm)

`sol_script.sh` is the job script used on ASU's Sol supercomputer. It requests 100 CPU cores, one for each ρ value, so the whole sweep runs in parallel:

```bash
#!/bin/bash
#SBATCH -c 100
#SBATCH -t 0-12
#SBATCH --mem=16G

module load mamba/latest
source activate RL_queueing_env

# Pass the algorithm when submitting: sbatch sol_script.sh --new (or --pdgrl)
python3 queueing_rl.py "$@"
```

Submit it with the flag for the algorithm you want:

```bash
sbatch sol_script.sh --new
sbatch sol_script.sh --pdgrl
```

Other options work the same way, e.g. `sbatch sol_script.sh --new --numba_seed=7`.

NOTE: You will need a mamba environment that you name RL_queueing_env containing all the necessary python packages for the queueing_rl.py script. See this page on how to make a mamba environment on ASU Sol: [https://docs.rc.asu.edu/mamba](https://docs.rc.asu.edu/mamba)

### Outputs

Each run creates its own folder in the working directory, `NEW_simulation_<time>/`, `PDGRL_simulation_<time>/`, `CMU_simulation_<time>/`, `SOFTMAX_simulation_<time>/` or `COIN_simulation_<time>/`, where `<time>` is the run's start time. It contains:

| File | Contents |
|---|---|
| `simulation_params.txt` | Every parameter used for the run |
| `packets_vs_rho.csv` | The average total packets at each ρ. Written when the run finishes |
| `queue_packets_vs_rho.csv` | The average packets in each queue at each ρ, numbered from 0. Written when the run finishes |
| `q_table_vs_rho.csv` | Only for `new` and `softmax`, with `--store_qtable=ON`: the learned q-value and visit count of every state and queue, at each ρ. Written when the run finishes |
| `checkpoint.npz` | Only while the run is going, or if it stopped early: every result so far, with `finished` marking the ρ values that are done. Deleted once the csv files are written |

## Acknowledgments

Thank you to Dr. Ahmed Ewaisha for his guidance and mentorship, and to the Fulton Undergraduate Research Initiative for supporting this work. Simulations ran on ASU Research Computing's Sol supercomputer.

## References

1. B. Liu, Q. Xie, and E. Modiano, "Reinforcement learning for optimal control of queueing systems," *2019 57th Annual Allerton Conference on Communication, Control, and Computing (Allerton)*, 2019, pp. 663–670.
2. S. Krishnasamy et al., "On learning the cμ rule in single and parallel server networks," 2018. [arXiv:1802.06723](https://arxiv.org/abs/1802.06723)

## License

[MIT](LICENSE) © 2026 Asfar Ahmad
