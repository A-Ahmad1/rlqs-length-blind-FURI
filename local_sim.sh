#!/bin/bash
# Runs the chosen algorithms (default: new and pdgrl) for several seeds, one run after another.
# Everything goes in a new folder next to this script: local_sim_<time>/
#
# Usage:
#     ./local_sim.sh                                      (20 seeds of new and pdgrl)
#     ./local_sim.sh --num_runs=5                         (5 seeds)
#     ./local_sim.sh --first_seed=2000                    (seeds 2000, 2001, ...)
#     ./local_sim.sh --include_algos=new,pdgrl,softmax    (choose the algorithms, no spaces)

set -e # stop if a run fails

NUM_RUNS=20
INCLUDE_ALGOS=new,pdgrl
VALID_ALGOS="new pdgrl cmu softmax coin" # the flags of queueing_rl.py, without the --
FIRST_SEED=1049 # default, the seeds are FIRST_SEED, FIRST_SEED + 1, ...

usage() {
    echo "Usage: ./local_sim.sh [--num_runs=<num>] [--first_seed=<num>] [--include_algos=<algo,algo,...>]   (defaults: $NUM_RUNS, $FIRST_SEED, $INCLUDE_ALGOS)"
    echo "Algorithms: $VALID_ALGOS"
}

# Opens the manual page, or prints the short usage if that fails (e.g. man isn't installed)
show_help() {
    man "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/man/local_sim.sh.1" 2>/dev/null || usage
}

while [ $# -gt 0 ]; do
    case "$1" in
        --num_runs=*) NUM_RUNS="${1#*=}" ;;
        --first_seed=*) FIRST_SEED="${1#*=}" ;;
        --include_algos=*) INCLUDE_ALGOS="${1#*=}" ;;
        -h|--help) show_help; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if ! [[ "$NUM_RUNS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--num_runs must be a whole number, 1 or larger (got '$NUM_RUNS')" >&2
    exit 2
fi

if ! [[ "$FIRST_SEED" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "--first_seed must be a whole number, 0 or larger (got '$FIRST_SEED')" >&2
    exit 2
fi

# Split the comma-separated list, then check every name before running anything
IFS=',' read -ra ALGORITHMS <<< "$INCLUDE_ALGOS"
if [ ${#ALGORITHMS[@]} -eq 0 ]; then
    echo "--include_algos needs at least one of: $VALID_ALGOS" >&2
    exit 2
fi
seen=" "
for algo in "${ALGORITHMS[@]}"; do
    if [ -z "$algo" ] || [[ " $VALID_ALGOS " != *" $algo "* ]]; then
        echo "Unknown algorithm '$algo' in --include_algos. Choose from: $VALID_ALGOS" >&2
        exit 2
    fi
    if [[ "$seen" == *" $algo "* ]]; then
        echo "'$algo' is in --include_algos twice" >&2
        exit 2
    fi
    seen+="$algo "
done

cd "$(dirname "${BASH_SOURCE[0]}")"
OUTPUT_FOLDER="local_sim_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir "$OUTPUT_FOLDER"

# Run a copy, so editing queueing_rl.py during the simulation can't change the remaining runs
# Note: also keeps a copy of queueing_rl.py so you have a saved code state for the simulation.
cp queueing_rl.py "$OUTPUT_FOLDER/"
cd "$OUTPUT_FOLDER"

echo "Saving to $OUTPUT_FOLDER"
for ((run = 1; run <= NUM_RUNS; run++)); do
    seed=$((FIRST_SEED + run - 1))
    for algo in "${ALGORITHMS[@]}"; do
        echo "Run $run/$NUM_RUNS: --$algo, seed $seed"
        python3 queueing_rl.py --$algo --numba_seed=$seed
    done
done

echo "Done. Results are in $OUTPUT_FOLDER"
