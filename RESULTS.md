# Results

## 1. Baseline: links always on

**Both learned schedulers reproduce the optimal cμ rule up to ρ = 0.9.** When every link is always on, the cμ rule (serve the non-empty queue with the highest service rate) is known to be optimal, so it is the ground truth for checking the code.

![Average total packets vs. ρ for the cμ rule, PDGRL and the proposed algorithm](results/baseline_backlog_vs_rho.png)

*Average total packets in the system vs. utilization ρ, up to ρ = 0.9. Each curve is the average of 20 seeds, and the error bars are 95% confidence intervals.*

- **The simulator matches theory.** The exact average backlog of the cμ rule can be calculated for this system. It falls inside the simulation's 95% confidence interval at 94 of the 99 values of ρ below 1, about what is expected from 95% intervals.
- **Up to ρ = 0.9, all three curves agree.** Averaged over those 89 values of ρ, PDGRL is 0.11% above the cμ rule and the proposed algorithm is 0.06% below it. The largest difference at any single ρ is 2.3% for PDGRL and 1.7% for the proposed algorithm.

![Percent difference from the cμ rule up to ρ = 0.9, for PDGRL and the proposed algorithm](results/baseline_difference_from_cmu.png)

*Difference in average total packets from the cμ rule, up to ρ = 0.9. The error bars are 95% confidence intervals of the difference.*

### Beyond ρ = 0.9

Above ρ ≈ 0.92, PDGRL falls behind: its backlog is clearly higher than the cμ rule's from there on. The proposed algorithm shows no consistent gap, although the results are noisier close to ρ = 1.

This is expected with a finite buffer size and a finite amount of training. PDGRL is proven to approach the optimal average backlog as the buffer size U and the number of episodes grow [1]. These runs use U = 20 and 20,000 episodes, which is enough up to ρ = 0.9. Matching the cμ rule at higher loads would take more episodes and a larger U. The two go together, because a larger U also means more states to learn.

The proof is for the model-based PDGRL in [1]. This code uses a model-free version with the same state space, as described in the [README](README.md#implementation-note).

![Average total packets vs. ρ over the full range, on a log scale](results/baseline_full_range_backlog_vs_rho.png)

*The same runs over the full range of ρ, on a log scale.*

![Percent difference from the cμ rule over the full range](results/baseline_full_range_difference_from_cmu.png)

*Difference in average total packets from the cμ rule, over the full range of ρ.*

The last point, ρ = 1, is the edge of the stability region. The backlog has no finite long-run average there, so its value depends on how long the simulation runs and should not be compared with the rest.

### Values

| ρ | cμ, exact | cμ, simulated | PDGRL (U = 20) | Proposed |
|---|---|---|---|---|
| 0.200 | 0.079 | 0.079 ± 0.001 | 0.079 ± 0.001 | 0.079 ± 0.001 |
| 0.400 | 0.241 | 0.241 ± 0.001 | 0.242 ± 0.001 | 0.242 ± 0.001 |
| 0.600 | 0.588 | 0.587 ± 0.003 | 0.588 ± 0.002 | 0.588 ± 0.002 |
| 0.800 | 1.53 | 1.53 ± 0.01 | 1.54 ± 0.01 | 1.53 ± 0.01 |
| 0.900 | 3.07 | 3.04 ± 0.03 | 3.10 ± 0.06 | 3.05 ± 0.05 |
| 0.945 | 5.31 | 5.32 ± 0.12 | 5.68 ± 0.14 | 5.26 ± 0.11 |
| 0.982 | 14.33 | 13.93 ± 0.90 | 22.08 ± 2.38 | 14.46 ± 0.95 |

*Average total packets, ± the 95% confidence interval.*

### Parameters

| Parameter | Value |
|---|---|
| Queues | 2 |
| Service success probabilities | p = [0.9, 0.1] |
| Load split across queues | [0.8, 0.2] |
| Links | always on (`VARIABLE_CONNECTIONS = False`) |
| Utilization | 100 values from 0.1 to 1.0 |
| PDGRL buffer size | U = 20 |
| Training | 20,000 episodes × 1,000 time slots (none for the cμ rule) |
| Measurement | 1 final episode of 1,000,000 time slots, with no exploration |
| Discount factor | 0.95 |
| Seeds | 20 (1049 to 1068) |

### Reproducing it

Run `./local_sim.sh`, then run all the cells of `analysis.ipynb`. It plots up to ρ = 0.9; set `MAX_RHO = None` in its first code cell for the full range. These results used `queueing_rl.py` as of commit `aaa1018`.

## References

1. B. Liu, Q. Xie, and E. Modiano, "Reinforcement learning for optimal control of queueing systems," *2019 57th Annual Allerton Conference on Communication, Control, and Computing (Allerton)*, 2019, pp. 663–670.
