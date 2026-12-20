# Plots the results of local_sim.sh, averaged over its seeds, with error bars. See --help for the options
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
ERROR_BAR_NAMES = {"ci95": "95% confidence interval", "sd": "± 1 standard deviation"}


##########################################################################
# Loading the runs

# The "name = value" lines of a simulation_params file
def read_parameters(run_folder):
    text = (run_folder / "simulation_params.txt").read_text()
    text = text.split("def compute_lambda_prob_success")[0]
    return dict(line.split(" = ", 1) for line in text.splitlines() if " = " in line)


# Returns {algorithm: backlog}, with one row per seed and one column per rho, the rho values,
# and the parameters. Every run must have the same parameters, so different settings are never averaged
def load_runs(sim_folder):
    runs, rho, parameters = {}, None, None
    for algo in STYLE:
        backlog, seeds = [], set()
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
        if backlog:
            runs[algo] = np.array(backlog)

    if not runs:
        raise SystemExit(f"No finished runs in {sim_folder}")
    return runs, rho, parameters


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

# Largest rho at which the better of the two priority orders is stable. The first queue needs its load
# to be below its uptime, and the second queue only gets the time slots the first one leaves free
def priority_limit(parameters):
    uptime, share = (np.array(parameters[name].strip(" []").split(), dtype=float)
                     for name in ("PROB_LINKED", "RHO_EACH"))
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


def finish_plot(fig, ax, title, ylabel, parameters, file):
    if "system_params" in parameters: # older runs don't have the names of the yaml files
        title += f"\nSystem: {parameters['system_params']}, learning: {parameters['learning_params']}"
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("Utilization ρ")
    ax.set_ylabel(ylabel)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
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


def newest_sim_folder():
    folders = sorted(path for path in Path(__file__).parent.glob("local_sim_*") if path.is_dir())
    if not folders:
        raise SystemExit("No local_sim_* folder here. Run ./local_sim.sh first, or use --sim_folder")
    return folders[-1]


def main(args):
    sim_folder = args.sim_folder or newest_sim_folder()
    print("Using", sim_folder)
    runs, rho, parameters = load_runs(sim_folder)
    STYLE["pdgrl"]["label"] = f"PDGRL (U = {parameters['BUFFER_SIZE_U']})"

    # The tiny margin keeps the start and end themselves despite rounding
    start, end = args.x_axis
    keep = (rho >= start - 1e-9) & (rho <= end + 1e-9)
    if not keep.any():
        raise SystemExit(f"No data between {start} and {end}. This simulation has rho from {rho[0]:.3f} to {rho[-1]:.3f}")
    rho = rho[keep]
    runs = {algo: backlog[:, keep] for algo, backlog in runs.items()}

    shown = args.show_algos or list(runs)
    missing = [algo for algo in shown if algo not in runs]
    if missing:
        raise SystemExit(f"No finished runs of {','.join(missing)} in {sim_folder}. It has {','.join(runs)}")
    shown_runs = {algo: backlog for algo, backlog in runs.items() if algo in shown}

    save_to = args.save_to or sim_folder / "visualizations"
    save_to.mkdir(parents=True, exist_ok=True)
    plot_backlog(shown_runs, rho, parameters, args.error_bars, "linear", save_to / "backlog.png")
    plot_backlog(shown_runs, rho, parameters, args.error_bars, "log", save_to / "backlog_log.png")
    if has_capacity_marks(parameters):
        plot_backlog(shown_runs, rho, parameters, args.error_bars, "linear", save_to / "backlog_detailed.png", detailed=True)
        plot_backlog(shown_runs, rho, parameters, args.error_bars, "log", save_to / "backlog_log_detailed.png", detailed=True)
    save_table(shown_runs, rho, args.error_bars, save_to / "table.csv")

    compared = {algo: backlog for algo, backlog in shown_runs.items() if algo != args.compare_to}
    if args.compare_to in runs and compared:
        plot_difference(compared, runs[args.compare_to], STYLE[args.compare_to]["label"], rho, parameters,
                        save_to / f"difference_from_{args.compare_to}.png")
    elif args.compare_to != "none":
        print(f"Skipped the difference plot: it needs runs of {args.compare_to} and of another algorithm")
    print("Saved to", save_to)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the results of local_sim.sh, averaged over its seeds")
    parser.add_argument("--sim_folder", type=Path, help="local_sim_<time> folder to plot (default: the newest)")
    parser.add_argument("--save_to", type=Path, help="where to save (default: visualizations/ in the simulation folder)")
    parser.add_argument("--show_algos", type=algo_list, help="algorithms to show, e.g. new,pdgrl (default: all that were run)")
    parser.add_argument("--compare_to", choices=[*STYLE, "none"], default="pdgrl",
                        help="baseline of the difference plot, none = no difference plot (default: %(default)s)")
    parser.add_argument("--x_axis", type=x_range, default=(0, np.inf), metavar="START,END",
                        help="range of rho to show, e.g. 0.1,0.9 (default: all)")
    parser.add_argument("--error_bars", choices=ERROR_BAR_NAMES, default="ci95",
                        help="95%% confidence interval or standard deviation (default: %(default)s)")
    main(parser.parse_args())
