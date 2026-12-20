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

Run `./local_sim.sh --include_algos=new,pdgrl,cmu`, then run all the cells of `analysis.ipynb`. It plots up to ρ = 0.9; set `MAX_RHO = None` in its first code cell for the full range. These results used `queueing_rl.py` as of commit `aaa1018`.

## 2. Links that turn on and off: 8/9 of the capacity region

**The proposed algorithm stays stable up to 8/9 of capacity, and PDGRL stays stable almost up to full capacity.** Each link is now on in a random half of the time slots. Both schedulers see which links are on before choosing a queue.

![Average total packets vs. ρ for PDGRL and the proposed algorithm, with lines at 8/9 of capacity and at full capacity](results/variable_links_backlog_vs_rho_log.png)

*Average total packets in the system vs. utilization ρ, on a log scale. Each curve is the average of 20 seeds, and the error bars are 95% confidence intervals. In the shaded region the proposed algorithm is unstable, so its values depend on how long the simulation runs.*

### Why 8/9

- **Capacity is ρ = 0.75.** Both links are off in a quarter of the time slots, and nothing can be served then. No scheduler can be stable above this load.
- **The proposed algorithm can only learn a priority order.** It sees one bit per queue, so its only real choice is which queue to serve when both can be served. With two queues, that is a fixed priority order.
- **A fixed priority order can lose up to 1/9 of capacity.** For two queues with independent ON/OFF links and unreliable service, the better of the two orders keeps at least 8/9 of the capacity region. The parameters here are the worst case. The queues are identical, so both orders have the same limit, ρ = 8/9 × 0.75 = 0.667.

### What the simulation shows

- **The proposed algorithm's backlog blows up at the predicted limit.** It rises from 163 packets at ρ = 0.665, just below the limit, to 1,630 at ρ = 0.671, just above it.
- **PDGRL passes 8/9 of capacity with no jump.** It averages 7.4 packets at ρ = 0.671 and 40 at ρ = 0.737, because it can use the queue lengths to keep both queues under control.
- **Not seeing queue lengths also costs something below the limit.** The proposed algorithm's backlog is within 5% of PDGRL's up to ρ ≈ 0.34, and 10% higher at ρ = 0.43. By ρ = 0.625 it is more than twice as high.

| ρ | Share of capacity | PDGRL (U = 20) | Proposed |
|---|---|---|---|
| 0.198 | 26.5% | 0.325 ± 0.001 | 0.329 ± 0.001 |
| 0.297 | 39.6% | 0.612 ± 0.001 | 0.632 ± 0.001 |
| 0.428 | 57.1% | 1.27 ± 0.01 | 1.39 ± 0.01 |
| 0.560 | 74.6% | 2.77 ± 0.01 | 3.79 ± 0.02 |
| 0.625 | 83.4% | 4.56 ± 0.04 | 10.1 ± 0.1 |
| 0.665 | 88.6% | 6.84 ± 0.05 | 163 ± 25 |
| 0.671 | 89.5% | 7.37 ± 0.06 | 1,630 ± 248 |
| 0.704 | 93.9% | 12.5 ± 0.1 | 12,678 ± 254 |
| 0.737 | 98.2% | 40.2 ± 1.4 | 23,821 ± 172 |
| 0.743 | 99.1% | 80.2 ± 7.1 | 26,029 ± 163 |

*Average total packets, ± the 95% confidence interval.*

### Why the curve flattens instead of going to infinity

Past ρ = 0.667, the proposed algorithm's true long-run average backlog is infinite, but a simulation of finite length can only show a finite number. The low-priority queue gains packets faster than it loses them, so its length grows in a roughly straight line from 0 to (growth rate × K) over the K time slots of the final episode. The average of that line is half its final height:

> average backlog ≈ growth rate × K / 2

The growth rate is the queue's arrival rate minus the rate at which it can be served, λ<sub>2</sub> − p<sub>2</sub>c<sub>2</sub>(1 − ρ<sub>1</sub>), where ρ<sub>1</sub> = ρ/2 is the load of the high-priority queue. With these parameters it equals 0.675 × (ρ − 0.667) packets per time slot. With K = 1,000,000, the formula matches the simulation:

| ρ | Predicted average | Simulated average |
|---|---|---|
| 0.678 | 3,750 | 3,765 ± 235 |
| 0.711 | 14,830 | 14,894 ± 198 |
| 0.750 | 28,125 | 28,176 ± 227 |

So past the limit, the average rises in a **straight line** with ρ. A log scale shows ratios, and going from 3,750 to 28,125 is less than one factor of 10, so the line looks almost flat after the jump at ρ = 0.667. That is what gives the curve its S shape. The flat part is not a steady state: its height is set by K, and a run 10 times longer would put it about 10 times higher. On a linear scale, the straight line is easy to see:

![Average total packets vs. ρ on a linear scale](results/variable_links_backlog_vs_rho.png)

*The same data on a linear scale.*

PDGRL's value at ρ = 0.75 also depends on the run length, because no scheduler is stable at full capacity.

### Parameters

These are the only differences from section 1:

| Parameter | Value |
|---|---|
| Service success probabilities | p = [0.9, 0.9] |
| Load split across queues | [0.5, 0.5] |
| Links | on with probability [0.5, 0.5] in each time slot (`VARIABLE_CONNECTIONS = True`, `PROB_LINKED`) |
| Utilization | 100 values from 0.1 to 0.75 |

The cμ rule is left out because it is only known to be optimal when every link is always on.

### Reproducing it

Set the parameters above in `queueing_rl.py`, run `./local_sim.sh`, then run all the cells of `analysis.ipynb`.

## References

1. B. Liu, Q. Xie, and E. Modiano, "Reinforcement learning for optimal control of queueing systems," *2019 57th Annual Allerton Conference on Communication, Control, and Computing (Allerton)*, 2019, pp. 663–670.
