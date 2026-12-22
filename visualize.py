# Plots the results of local_sim.sh, averaged over its seeds, with error bars. See --help for the options
import argparse
import subprocess
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, Normalize
from matplotlib.patches import Patch
from scipy import stats

# Drawn in this order. The curves can lie on top of each other, so cmu is a wide gray line
# underneath, and new is dashed on top
STYLE = {
    "cmu": dict(label="cμ rule", color="#b5b5b5", linewidth=7),
    "pdgrl": dict(label="PDGRL", color="#f47230", linewidth=2.5),
    "new": dict(label="Proposed", color="#257de0", linewidth=1.8, linestyle=(0, (4, 3))),
    "softmax": dict(label="Proposed (softmax)", color="#12855a", linewidth=1.8, linestyle="-."),
    "coin": dict(label="Coin flip", color="#8c2d6b", linewidth=1.8, linestyle=":"),
}
# One color per queue, the same in every panel: the Okabe-Ito colorblind-safe palette, without black and yellow
QUEUE_COLORS = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9"]
ERROR_BAR_NAMES = {"ci95": "95% confidence interval", "sd": "± 1 standard deviation"}


##########################################################################
# Loading the runs

# The "name = value" lines of a simulation_params file
def read_parameters(run_folder):
    text = (run_folder / "simulation_params.txt").read_text()
    text = text.split("def compute_lambda_prob_success")[0]
    return dict(line.split(" = ", 1) for line in text.splitlines() if " = " in line)


# Returns {algorithm: backlog}, with one row per seed and one column per rho, the same for each
# queue's backlog (with a third axis for the queue), the rho values, and the parameters.
# Every run must have the same parameters, so different settings are never averaged
def load_runs(sim_folder):
    runs, queue_runs, rho, parameters = {}, {}, None, None
    for algo in STYLE:
        backlog, queue_backlog, seeds = [], [], set()
        for run_folder in sorted(sim_folder.glob(f"{algo.upper()}_simulation_*")):
            result = run_folder / "packets_vs_rho.csv" # only written when the run finishes
            if not result.exists():
                print("Skipping unfinished run:", run_folder.name)
                continue

            run_parameters = read_parameters(run_folder)
            seed = run_parameters.pop("numba_seed")
            run_parameters.pop("num_workers") # doesn't affect the results
            parameters = parameters or run_parameters
            if run_parameters != parameters:
                raise SystemExit(f"{run_folder.name} has different parameters from the other runs")
            if seed in seeds:
                raise SystemExit(f"Two {algo} runs have the same seed ({seed}), so they are not independent")
            seeds.add(seed)

            data = pd.read_csv(result)
            rho = data["rho"].to_numpy()
            backlog.append(data["avg_total_packets"].to_numpy())
            queue_backlog.append(pd.read_csv(run_folder / "queue_packets_vs_rho.csv").drop(columns="rho").to_numpy())
        if backlog:
            runs[algo] = np.array(backlog)
            queue_runs[algo] = np.array(queue_backlog)

    if not runs:
        raise SystemExit(f"No finished runs in {sim_folder}")
    return runs, queue_runs, rho, parameters


# Mean and error bar at each rho. A single seed has no error bars
def summarize(backlog, error_bars):
    num_seeds = len(backlog)
    mean = backlog.mean(axis=0)
    if num_seeds < 2:
        return mean, np.zeros_like(mean)
    sd = backlog.std(axis=0, ddof=1)
    if error_bars == "sd":
        return mean, sd
    return mean, stats.t.ppf(0.975, num_seeds - 1) * sd / np.sqrt(num_seeds)


##########################################################################
# Plots

# A list of numbers in simulation_params.txt, like "[0.5 0.5]"
def read_list(parameters, name):
    return np.array(parameters[name].strip(" []").split(), dtype=float)


# Largest rho at which the better of the two priority orders is stable. The first queue needs its load
# to be below its uptime, and the second queue only gets the time slots the first one leaves free
def priority_limit(parameters):
    uptime, share = read_list(parameters, "PROB_LINKED"), read_list(parameters, "RHO_EACH")
    share = share / share.sum()
    return max(min(uptime[first] / share[first], uptime[second] / (share[second] + uptime[second] * share[first]))
               for first, second in ((0, 1), (1, 0)))


# The 8/9 result is only known for 2 queues with links that vary, so the detailed plots are only made then
def has_capacity_marks(parameters):
    return parameters["VARIABLE_CONNECTIONS"] == "True" and parameters["N_queue"] == "2"


# With 2 queues and links that vary, a fixed priority order (all that "new" can learn) keeps at least
# 8/9 of the capacity region, if it is the better of the two orders
def mark_capacity(ax, rho, algos, parameters):
    capacity = float(parameters["RHO_MAX"])
    for limit, name, linestyle in ((capacity * 8 / 9, "8/9 of capacity", "--"), (capacity, "Full capacity", "-")):
        if rho[0] <= limit <= rho[-1]:
            ax.axvline(limit, color="#555555", linewidth=1.2, linestyle=linestyle, zorder=1,
                       label=f"{name} (ρ = {limit:.3f})")

    unstable_from = max(priority_limit(parameters), rho[0])
    if "new" in algos and unstable_from < rho[-1]:
        ax.axvspan(unstable_from, rho[-1], color="#257de0", alpha=0.12, linewidth=0, zorder=0,
                   label="Proposed (fixed order) is unstable:\nvalues depend on run length")


def with_params_names(title, parameters):
    if "system_params" in parameters: # older runs don't have the names of the yaml files
        title += f"\nSystem: {parameters['system_params']}, learning: {parameters['learning_params']}"
    return title


def style_axes(ax, ylabel):
    ax.set_xlabel("Utilization ρ")
    ax.set_ylabel(ylabel)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def finish_plot(fig, ax, title, ylabel, parameters, file):
    ax.set_title(with_params_names(title, parameters), loc="left", fontsize=11)
    style_axes(ax, ylabel)
    ax.legend(frameon=False, loc="best", handlelength=4)
    fig.savefig(file, dpi=200)
    plt.close(fig)


# detailed: also mark 8/9 of capacity, full capacity, and where "new" is unstable
def plot_backlog(runs, rho, parameters, error_bars, yscale, file, detailed=False):
    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    for algo, backlog in runs.items():
        mean, error = summarize(backlog, error_bars)
        style = STYLE[algo] | {"label": f"{STYLE[algo]['label']}, {len(backlog)} seeds"}
        ax.errorbar(rho, mean, yerr=error, elinewidth=1, capsize=2, **style)
    if detailed:
        mark_capacity(ax, rho, runs, parameters)

    ax.set_yscale(yscale)
    if yscale == "linear":
        ax.set_ylim(bottom=0)
    finish_plot(fig, ax, f"Average total packets vs. ρ (error bars: {ERROR_BAR_NAMES[error_bars]})",
                "Average total packets" + (" (log scale)" if yscale == "log" else ""), parameters, file)


# Each queue's average backlog vs. rho, with one panel per algorithm
def plot_queue_backlog(queue_runs, rho, parameters, error_bars, yscale, file):
    load = read_list(parameters, "RHO_EACH")
    load = 100 * load / load.sum()
    prob_success = read_list(parameters, "PREDETERMINED_PROB_SUCCESS_RET")
    uptime = read_list(parameters, "PROB_LINKED")

    fig, axes = plt.subplots(1, len(queue_runs), figsize=(1 + 3.6 * len(queue_runs), 4.6), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, (algo, backlog) in zip(axes[0], queue_runs.items()):
        for queue in range(backlog.shape[2]):
            mean, error = summarize(backlog[:, :, queue], error_bars)
            ax.errorbar(rho, mean, yerr=error, color=QUEUE_COLORS[queue % len(QUEUE_COLORS)], linewidth=1.8,
                        elinewidth=1, capsize=2, label=f"Queue {queue} (load {load[queue]:.0f}%, "
                        f"p = {prob_success[queue]:g}, uptime {uptime[queue]:g})")
        ax.set_title(f"{STYLE[algo]['label']}, {len(backlog)} seeds", loc="left", fontsize=10)
        ax.set_yscale(yscale)
        style_axes(ax, "Average packets in the queue" + (" (log scale)" if yscale == "log" else ""))
        ax.label_outer() # the y-axis label only on the first panel
    if yscale == "linear":
        axes[0, 0].set_ylim(bottom=0)

    # The queues are the same in every panel, so one legend below them is enough
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", frameon=False,
               ncol=min(backlog.shape[2], 3))
    fig.suptitle(with_params_names(f"Average packets in each queue vs. ρ (error bars: {ERROR_BAR_NAMES[error_bars]})",
                                   parameters), x=0.01, ha="left", fontsize=11)
    fig.savefig(file, dpi=200)
    plt.close(fig)


# How far each algorithm is from the baseline, in %. 0% means the same average backlog
def plot_difference(runs, baseline, baseline_name, rho, parameters, file):
    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    ax.axhline(0, color="#8c8c8c", linewidth=1.5)
    scale = 100 / baseline.mean(axis=0)
    largest = 0
    for algo, backlog in runs.items():
        difference = backlog.mean(axis=0) - baseline.mean(axis=0)
        error = np.zeros_like(difference)
        if min(len(backlog), len(baseline)) > 1:
            # Welch's t interval for the difference of two independent averages
            error = stats.ttest_ind(backlog, baseline, equal_var=False).confidence_interval(0.95).high - difference
        ax.errorbar(rho, difference * scale, yerr=error * scale, elinewidth=0.8, capsize=1.5,
                    **STYLE[algo] | {"linewidth": 1.5})
        largest = max(largest, np.max(np.abs(difference * scale)))

    ylabel = f"Difference from {baseline_name} (%)"
    if largest > 1000: # an unstable algorithm would flatten the rest, so use a log scale above 100%
        ax.set_yscale("symlog", linthresh=100)
        ylabel += "\n(log scale beyond ±100%)"
    finish_plot(fig, ax, f"Average total packets compared to {baseline_name} (error bars: 95% confidence interval)",
                ylabel, parameters, file)


# Saves every rho, and prints every 10th one plus the last
def save_table(runs, rho, error_bars, file):
    table = pd.DataFrame({"rho": rho})
    for algo, backlog in runs.items():
        table[f"{algo} mean"], table[f"{algo} {error_bars}"] = summarize(backlog, error_bars)
    table.to_csv(file, index=False)
    print(table.iloc[sorted({*range(0, len(table), 10), len(table) - 1})].round(3).to_string(index=False))


##########################################################################
# Q-tables of the length-blind algorithms (only saved with --store_qtable=ON)
#
# Arrays here end in [state, queue]. Bit i of the state index is 1 if queue i can be served, so
# state 6 = binary 110 = queues 1 and 2. Queue 0 is the rightmost digit.

# NEW: always the lowest q. Ties go to the lowest queue number, same as choose_action() in queueing_rl.py
def new_chances(q, servable, parameters):
    best = np.where(servable, q, np.inf).argmin(axis=-1)
    return (np.arange(q.shape[-1]) == best[..., None]) & servable


# SOFTMAX: same as softmax_action() in queueing_rl.py, with no exploration. If a queue hasn't been
# tried yet (q = 0), every queue is equally likely
def softmax_chances(q, servable, parameters):
    lowest = lowest_q(q, servable)
    with np.errstate(divide="ignore", invalid="ignore"): # state 0 has no lowest q, and untried queues divide by 0
        weights = np.exp(-(q - lowest) / (float(parameters["TAU"]) * lowest))
        weights = np.where(lowest == 0, 1.0, weights) * servable
        return weights / weights.sum(axis=-1, keepdims=True)


# To add an algorithm: its function returns the chance of serving each queue in the final episode
LENGTH_BLIND = {"new": new_chances, "softmax": softmax_chances}
CHANCE_NOTES = {
    "new": "Proposed always serves one queue per state, so 50% means that half the seeds chose that queue.",
    "softmax": "Softmax can split its service within a seed, but seeds may also favor different queues. "
               "The tables show averages only; see each run's q_table_vs_rho.csv for single seeds.",
}
HEATMAP_COLORS = LinearSegmentedColormap.from_list("blues", ["#d3e5f8", "#5b9bd5", "#08306b"]) # no white, it means "can't be served"
UNTRIED_COLOR = "#a6a6a6"
MAX_QUEUES_CELL_TEXT = 4  # more queues than this: no numbers in the cells
MAX_QUEUES_ROW_LABELS = 6 # more queues than this: no state labels


def binary_state(state, num_queues):
    return format(state, f"0{num_queues}b")


# servable[state, queue]
def servable_queues(num_queues):
    return np.array([[bool(state & 2**i) for i in range(num_queues)] for state in range(2**num_queues)])


# The lowest q among the queues that can be served (inf in state 0)
def lowest_q(q, servable):
    return np.where(servable, q, np.inf).min(axis=-1, keepdims=True)


# {algorithm: its q-table files}, for the length-blind algorithms that saved them
def find_q_tables(sim_folder):
    files = {algo: sorted(sim_folder.glob(f"{algo.upper()}_simulation_*/q_table_vs_rho.csv")) for algo in LENGTH_BLIND}
    return {algo: paths for algo, paths in files.items() if paths}


# q and n (visits) at the chosen rho values only, as arrays [seed, rho, state, queue]
def load_q_tables(files, vis_rhos, num_queues):
    q, n = [], []
    for file in files:
        data = pd.read_csv(file)
        data = data[data["rho"].isin(vis_rhos)]
        shape = (len(vis_rhos), 2**num_queues, num_queues)
        q.append(data[[f"q_{i}" for i in range(num_queues)]].to_numpy().reshape(shape))
        n.append(data[[f"visits_{i}" for i in range(num_queues)]].to_numpy().reshape(shape))
    return np.array(q), np.array(n)


# Average over the seeds in "keep". NaN if there are none
def seed_mean(values, keep):
    count = keep.sum(axis=0)
    total = np.where(keep, values, 0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


# Averages over the seeds, as arrays [rho, state, queue]. NaN = can't be served, or no seed tried it.
# The gap and chance are computed for each seed first, and then averaged
def summarize_q_tables(algo, q, n, parameters):
    servable = servable_queues(q.shape[-1])
    tried = n > 0
    visited = tried.any(axis=-1, keepdims=True) # the seed reached this state
    all_tried = (tried | ~servable).all(axis=-1, keepdims=True) # otherwise, the lowest q is an untried 0
    lowest = lowest_q(q, servable)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = 100 * (q - lowest) / lowest
    chance = 100 * LENGTH_BLIND[algo](q, servable, parameters)

    ever_tried = tried.any(axis=0)
    return {
        "q": seed_mean(q, tried),
        "n": np.where(servable, n.mean(axis=0), np.nan), # 0 if no seed tried it
        "gap_%": np.where(ever_tried, seed_mean(gap, all_tried & servable), np.nan),
        "chance_%": np.where(ever_tried, seed_mean(chance, visited & servable), np.nan),
    }


def format_chance(chance):
    if 0 < chance < 1:
        return "<1%"
    if 99 < chance < 100:
        return ">99%"
    return f"{chance:.0f}%"


def format_gap(gap):
    if np.isnan(gap):
        return "" # no seed tried every queue in this state
    if 0 < gap < 0.01:
        return "+<0.01%"
    return f"+{gap:.2f}%" if 0 < gap < 10 else f"+{gap:.0f}%"


def format_visits(visits):
    return "<1" if visits < 1 else f"{visits:,.0f}"


# One heatmap: a row per state, and a column per queue. The columns go from the highest queue to
# queue 0, so that the cells line up with the digits of the binary state.
# values: [state, queue], NaN if untried. cell_text(state, queue) returns the big and the small text
def plot_heatmap(values, norm, color_label, cell_text, title, caption, parameters, file):
    num_states, num_queues = values.shape
    servable = servable_queues(num_queues)
    untried = servable & np.isnan(values)
    has_text, has_labels = num_queues <= MAX_QUEUES_CELL_TEXT, num_queues <= MAX_QUEUES_ROW_LABELS

    row_height = 0.5 if has_text else 0.2 if has_labels else 8 / num_states # inches
    width = max(8, 3.5 + num_queues)
    fig, ax = plt.subplots(figsize=(width, 2.8 + row_height * num_states), layout="constrained")
    lines = dict(edgecolors="#d0d0d0", linewidth=0.6) if has_labels else {}
    ax.pcolormesh(np.where(untried, 1.0, np.nan)[:, ::-1], cmap=ListedColormap([UNTRIED_COLOR]), **lines)
    mesh = ax.pcolormesh(values[:, ::-1], cmap=HEATMAP_COLORS, norm=norm, **lines)
    fig.colorbar(mesh, ax=ax, label=color_label, aspect=30)

    if has_text:
        for state, queue in np.argwhere(servable & ~untried):
            big, small = cell_text(state, queue)
            x, y = num_queues - queue - 0.5, state + 0.5
            color = "white" if norm(values[state, queue]) > 0.6 else "black"
            ax.text(x, y - (0.14 if small else 0), big, ha="center", va="center", color=color, fontsize=10)
            ax.text(x, y + 0.25, small, ha="center", va="center", color=color, fontsize=7)

    ax.set_xticks(np.arange(num_queues) + 0.5, [f"Queue {i}" for i in reversed(range(num_queues))],
                  fontsize=10 if num_queues <= 8 else 8)
    ax.xaxis.tick_top()
    if has_labels:
        ax.set_yticks(np.arange(num_states) + 0.5, [f"State Index {state}, Binary State {binary_state(state, num_queues)}"
                                                    for state in range(num_states)], fontsize=9 if has_text else 8)
    else:
        ax.set_yticks([])
        ax.set_ylabel(f"State index, 0 (top) to {num_states - 1} (bottom)")
    ax.tick_params(length=0)
    ax.invert_yaxis() # state 0 at the top

    fig.suptitle(with_params_names(title, parameters), x=0.01, ha="left", fontsize=11)
    ax.legend(handles=[Patch(facecolor="white", edgecolor="#808080", label="White: can't be served in this state"),
                       Patch(facecolor=UNTRIED_COLOR, edgecolor="#808080", label="Gray: can be served, but no seed tried it")],
              loc="upper left", bbox_to_anchor=(0, 0), ncol=2, frameon=False, fontsize=8, borderaxespad=0.6)
    fig.supxlabel("\n".join(textwrap.fill(line, int(width * 16)) for line in caption), x=0.01, ha="left", fontsize=8)
    fig.savefig(file, dpi=150)
    plt.close(fig)


# summary: from summarize_q_tables. kind: "q" (chance of serving each queue) or "n" (visit counts)
def plot_heatmaps(kind, algo, summary, num_seeds, vis_rhos, parameters, save_to, tables_command):
    folder = save_to / f"{kind}_heatmaps" / algo
    folder.mkdir(parents=True, exist_ok=True)
    seeds = f"averaged over {num_seeds} seeds" if num_seeds > 1 else "1 seed"
    has_text = int(parameters["N_queue"]) <= MAX_QUEUES_CELL_TEXT

    for r, rho in enumerate(vis_rhos):
        chance, gap, n = summary["chance_%"][r], summary["gap_%"][r], summary["n"][r]
        if kind == "q":
            values, norm, color_label = chance, Normalize(0, 100), "Chance of being served (%)"
            title = "Learned policy: chance of serving each queue"
            caption = [f"Color: chance of serving each queue in the final episode, {seeds}. {CHANCE_NOTES[algo]}"]
            if has_text:
                caption.append("Small text: the gap, i.e. how much higher (worse) the queue's q is than the lowest q in that state, "
                               "averaged over the seeds. If seeds disagree on the best queue, every gap can be above 0.")
            cell_text = lambda state, queue: (format_chance(chance[state, queue]), format_gap(gap[state, queue]))
        else:
            # At most one visit per episode, so this scale fits every rho, and old and new images can be compared
            most_visits = max(int(parameters["num_episodes"]) - 1, 2)
            values, norm, color_label = np.where(n > 0, n, np.nan), LogNorm(1, most_visits, clip=True), "Visits (log scale)"
            title = "Visit counts of each state and queue"
            caption = [f"Color: number of training episodes in which the queue was served in that state, {seeds}. "
                       f"The most possible is {most_visits:,}."]
            cell_text = lambda state, queue: (format_visits(n[state, queue]), "")

        caption.append("Binary state: one digit per queue, 1 = can be served. Queue 0 is the rightmost digit.")
        table = Path("compare_lb_tables") / f"rho_{rho:.3f}.csv"
        if (save_to / table).exists():
            caption.append(f"Exact values: {save_to.resolve().name}/{table}")
        else:
            caption.append(f"For exact values, run: {tables_command}")
        plot_heatmap(values, norm, color_label, cell_text, f"{title}, {STYLE[algo]['label']}, ρ = {rho:.3f}",
                     caption, parameters, folder / f"rho_{rho:.3f}.png")


TABLES_README = """# Length-blind comparison tables

These tables compare what the length-blind algorithms ({algos}) learned. Each file is one utilization ρ, e.g. `rho_0.100.csv` is ρ = 0.100, and has one row for every state and queue.

## Columns

| Column | Meaning |
|---|---|
| `state_index` | The state, from 0 to {last_state} |
| `binary_state` | The same state in binary, one digit per queue: 1 = can be served (it has packets and its link is on), 0 = can't |
| `queue` | The queue this row is about, starting at 0 |
| `servable` | Whether this queue can be served in this state. If not, the rest of the row is blank |
| `<algo> q` | Learned q-value: the expected discounted backlog after serving this queue. Lower is better |
| `<algo> n` | Number of training episodes in which this queue was served in this state |
| `<algo> gap_%` | How much higher (worse) this q is than the lowest q in the state, in %. The best queue has 0 |
| `<algo> chance_%` | Chance of serving this queue in the final episode, which measures the backlog |

**Reading the binary state:** queue 0 is the **rightmost** digit. With 3 queues, state 6 is `0b110`: queues 1 and 2 can be served, and queue 0 can't. The `0b` in front only keeps Excel and pandas from turning `011` into 11.

## How the chance is computed

- **new:** 100% for the queue with the lowest q, and 0% for the others.
- **softmax:** each queue gets the weight exp(-gap / TAU), with the gap as a fraction (1% = 0.01) and TAU = {tau}. Its chance is its weight divided by the total weight of the queues that can be served.

## How the seeds are averaged

Number of seeds: {seeds}.

- The gap and chance are computed **for each seed first, then averaged**. So putting the average q or gap into the formulas above doesn't give exactly the average chance.
- With several seeds, a `new` chance of 65% means that 65% of the seeds chose that queue. In each single seed it is 0% or 100%.
- `n` is averaged over every seed. The others leave some seeds out:
  - `q` leaves out seeds that never tried that queue in that state.
  - `gap_%` leaves out seeds that didn't try every servable queue in that state, since an untried queue has q = 0 and there is no real lowest q to compare to.
  - `chance_%` leaves out seeds that never served any queue in that state.
- If no seed tried a queue, then n = 0, and q, the gap and the chance are blank.
  The other chances in that state then may not add up to 100%, because an untried queue has q = 0, which `new` treats as the best choice.

## Comparing algorithms

Compare the chances directly. Don't compare q or the gaps between algorithms: each one learns its own q-table, and they can use different discount factors (new: {gamma}, softmax: {softmax_gamma}).
"""


# One file per rho, with a row for every (state, queue)
def save_lb_tables(summaries, num_seeds, vis_rhos, parameters, folder):
    folder.mkdir(parents=True, exist_ok=True)
    num_queues = int(parameters["N_queue"])
    servable = servable_queues(num_queues)
    states, queues = np.indices(servable.shape)
    for r, rho in enumerate(vis_rhos):
        table = pd.DataFrame({
            "state_index": states.ravel(),
            "binary_state": ["0b" + binary_state(state, num_queues) for state in states.ravel()],
            "queue": queues.ravel(),
            "servable": np.where(servable.ravel(), "yes", "no"),
        })
        for algo, summary in summaries.items():
            for name, values in summary.items():
                table[f"{algo} {name}"] = values[r].ravel()
        table.to_csv(folder / f"rho_{rho:.3f}.csv", index=False, float_format="%.10g")

    (folder / "README.md").write_text(TABLES_README.format(
        algos=", ".join(summaries), last_state=len(servable) - 1, tau=parameters["TAU"], gamma=parameters["gamma"],
        softmax_gamma=parameters["SOFTMAX_GAMMA"], seeds=", ".join(f"{algo} {num}" for algo, num in num_seeds.items())))


# If there are files already, asks before making more. Only y, Y, n, N or Enter (no) are accepted
def confirm(name, has_files, assume_yes):
    if not has_files:
        return True
    prompt = f"WARNING! {name} are already generated for this data, are you sure you want to make more? [y/N] "
    if assume_yes:
        print(prompt + "\nContinuing because of --yes")
        return True
    while True:
        try:
            answer = input(prompt)
        except EOFError: # no keyboard, e.g. in a script
            print("\nNo answer, so skipping them. Use --yes to make them without asking")
            return False
        if answer in ("y", "Y"):
            return True
        if answer in ("n", "N", ""):
            return False
        prompt = "Please enter y/N: "


# Which of the q-table outputs to make: {"q": algorithms, "n": algorithms, "tables": algorithms}.
# Asks every question here, before anything is plotted
def choose_q_outputs(args, q_files, shown, save_to):
    outputs = {"q": [], "n": [], "tables": []}
    if "ON" not in (args.q_heatmaps, args.n_heatmaps, args.compare_lb_tables):
        return outputs
    if not q_files:
        print("Skipped the q/n-heatmaps and the length-blind tables: this simulation has no saved q-tables. "
              "To save them, run local_sim.sh with new or softmax, and --store_qtable=ON")
        return outputs

    heatmap_algos = [algo for algo in q_files if algo in shown]
    for kind, option in (("q", args.q_heatmaps), ("n", args.n_heatmaps)):
        if option == "ON" and not heatmap_algos:
            print(f"Skipped the {kind}-heatmaps: none of the shown algorithms has a q-table")
        elif option == "ON":
            has_files = any(any((save_to / f"{kind}_heatmaps" / algo).glob("rho_*.png")) for algo in heatmap_algos)
            if confirm(f"{kind}-Heatmaps", has_files, args.yes):
                outputs[kind] = heatmap_algos
    if args.compare_lb_tables == "ON":
        # Every algorithm, even with --show_algos, so that remaking a table can't remove columns from it
        if confirm("Tables", any((save_to / "compare_lb_tables").glob("rho_*.csv")), args.yes):
            outputs["tables"] = list(q_files)
    return outputs


def make_q_outputs(args, outputs, q_files, rho, parameters, sim_folder, save_to):
    needed = [algo for algo in q_files if any(algo in algos for algos in outputs.values())]
    if not needed:
        return
    # Evenly spaced over the simulated rho values, including the first and last
    vis_rhos = rho[np.unique(np.linspace(0, len(rho) - 1, args.num_vis_rhos).round().astype(int))]

    summaries, num_seeds = {}, {}
    for algo in needed:
        q, n = load_q_tables(q_files[algo], vis_rhos, int(parameters["N_queue"]))
        summaries[algo], num_seeds[algo] = summarize_q_tables(algo, q, n, parameters), len(q)

    # The tables come first, since the captions of the heatmaps point to them
    if outputs["tables"]:
        save_lb_tables(summaries, num_seeds, vis_rhos, parameters, save_to / "compare_lb_tables")
    command = f"python3 visualize.py --sim_folder={sim_folder.resolve().name} --compare_lb_tables=ON --num_vis_rhos={args.num_vis_rhos}"
    if args.x_axis != (0, np.inf):
        command += f" --x_axis={args.x_axis[0]:g},{args.x_axis[1]:g}"
    for kind in ("q", "n"):
        for algo in outputs[kind]:
            plot_heatmaps(kind, algo, summaries[algo], num_seeds[algo], vis_rhos, parameters, save_to, command)


##########################################################################
# Command line options

def algo_list(text):
    algos = text.split(",")
    for algo in algos:
        if algo not in STYLE:
            raise argparse.ArgumentTypeError(f"unknown algorithm '{algo}', choose from {','.join(STYLE)}")
    return algos


def x_range(text):
    try:
        start, end = (float(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected <start>,<end> like 0.1,0.9, got '{text}'")
    if start >= end:
        raise argparse.ArgumentTypeError("the start must be below the end")
    return start, end


def positive_int(text):
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"expected a whole number above 0, got '{text}'")
    return int(text)


# Opens the manual page, or prints the short help if that fails (e.g. man isn't installed)
class ShowManual(argparse.Action):
    def __call__(self, parser, *_):
        try:
            opened = subprocess.run(["man", Path(__file__).resolve().parent / "man" / "visualize.py.1"],
                                    stderr=subprocess.DEVNULL).returncode == 0
        except FileNotFoundError:
            opened = False
        if not opened:
            parser.print_help()
        parser.exit()


def newest_sim_folder():
    folders = sorted(path for path in Path(__file__).parent.glob("local_sim_*") if path.is_dir())
    if not folders:
        raise SystemExit("No local_sim_* folder here. Run ./local_sim.sh first, or use --sim_folder")
    return folders[-1]


def main(args):
    sim_folder = args.sim_folder or newest_sim_folder()
    print("Using", sim_folder)
    runs, queue_runs, rho, parameters = load_runs(sim_folder)
    STYLE["pdgrl"]["label"] = f"PDGRL (U = {parameters['BUFFER_SIZE_U']})"

    # The tiny margin keeps the start and end themselves despite rounding
    start, end = args.x_axis
    keep = (rho >= start - 1e-9) & (rho <= end + 1e-9)
    if not keep.any():
        raise SystemExit(f"No data between {start} and {end}. This simulation has rho from {rho[0]:.3f} to {rho[-1]:.3f}")
    rho = rho[keep]
    runs = {algo: backlog[:, keep] for algo, backlog in runs.items()}
    queue_runs = {algo: backlog[:, keep] for algo, backlog in queue_runs.items()}

    shown = args.show_algos or list(runs)
    missing = [algo for algo in shown if algo not in runs]
    if missing:
        raise SystemExit(f"No finished runs of {','.join(missing)} in {sim_folder}. It has {','.join(runs)}")
    shown_runs = {algo: backlog for algo, backlog in runs.items() if algo in shown}
    shown_queue_runs = {algo: backlog for algo, backlog in queue_runs.items() if algo in shown}

    save_to = args.save_to or sim_folder / "visualizations"
    q_files = find_q_tables(sim_folder)
    q_outputs = choose_q_outputs(args, q_files, shown, save_to)

    save_to.mkdir(parents=True, exist_ok=True)
    plot_backlog(shown_runs, rho, parameters, args.error_bars, "linear", save_to / "backlog.png")
    plot_backlog(shown_runs, rho, parameters, args.error_bars, "log", save_to / "backlog_log.png")
    if has_capacity_marks(parameters):
        plot_backlog(shown_runs, rho, parameters, args.error_bars, "linear", save_to / "backlog_detailed.png", detailed=True)
        plot_backlog(shown_runs, rho, parameters, args.error_bars, "log", save_to / "backlog_log_detailed.png", detailed=True)
    plot_queue_backlog(shown_queue_runs, rho, parameters, args.error_bars, "linear", save_to / "queue_backlog.png")
    plot_queue_backlog(shown_queue_runs, rho, parameters, args.error_bars, "log", save_to / "queue_backlog_log.png")
    save_table(shown_runs, rho, args.error_bars, save_to / "table.csv")

    compared = {algo: backlog for algo, backlog in shown_runs.items() if algo != args.compare_to}
    if args.compare_to in runs and compared:
        plot_difference(compared, runs[args.compare_to], STYLE[args.compare_to]["label"], rho, parameters,
                        save_to / f"difference_from_{args.compare_to}.png")
    elif args.compare_to != "none":
        print(f"Skipped the difference plot: it needs runs of {args.compare_to} and of another algorithm")
    make_q_outputs(args, q_outputs, q_files, rho, parameters, sim_folder, save_to)
    print("Saved to", save_to)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the results of local_sim.sh, averaged over its seeds", add_help=False)
    parser.add_argument("-h", "--help", action=ShowManual, nargs=0, help="open the manual page")
    parser.add_argument("--sim_folder", type=Path, help="local_sim_<time> folder to plot (default: the newest)")
    parser.add_argument("--save_to", type=Path, help="where to save (default: visualizations/ in the simulation folder)")
    parser.add_argument("--show_algos", type=algo_list, help="algorithms to show, e.g. new,pdgrl (default: all that were run)")
    parser.add_argument("--compare_to", choices=[*STYLE, "none"], default="pdgrl",
                        help="baseline of the difference plot, none = no difference plot (default: %(default)s)")
    parser.add_argument("--x_axis", type=x_range, default=(0, np.inf), metavar="START,END",
                        help="range of rho to show, e.g. 0.1,0.9 (default: all)")
    parser.add_argument("--error_bars", choices=ERROR_BAR_NAMES, default="ci95",
                        help="95%% confidence interval or standard deviation (default: %(default)s)")
    parser.add_argument("--q_heatmaps", choices=["ON", "OFF"], default="ON",
                        help="heatmaps of the policy that new and softmax learned (default: %(default)s)")
    parser.add_argument("--n_heatmaps", choices=["ON", "OFF"], default="ON",
                        help="heatmaps of the visit counts of new and softmax (default: %(default)s)")
    parser.add_argument("--compare_lb_tables", choices=["ON", "OFF"], default="ON",
                        help="tables comparing the length-blind algorithms, new and softmax (default: %(default)s)")
    parser.add_argument("--num_vis_rhos", type=positive_int, default=10, metavar="NUM",
                        help="how many of the simulated rho values get heatmaps and tables (default: %(default)s)")
    parser.add_argument("--yes", action="store_true", help="answer yes to every question")
    main(parser.parse_args())
