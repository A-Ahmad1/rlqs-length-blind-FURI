#!/bin/bash
# Runs --new and --pdgrl (and optionally --cmu and --softmax) for several seeds, one run after another.
# Everything goes in a new folder next to this script: local_sim_<time>/
#
# Usage:
#     ./local_sim.sh                           (20 seeds)
#     ./local_sim.sh --num_runs=5              (5 seeds)
#     ./local_sim.sh --first_seed=2000         (seeds 2000, 2001, ...)
#     ./local_sim.sh --include_cmu=True        (also runs the cmu rule)
#     ./local_sim.sh --include_softmax=True    (also runs the softmax version of --new)

set -e # stop if a run fails

NUM_RUNS=20
INCLUDE_CMU=False
INCLUDE_SOFTMAX=False
FIRST_SEED=1049 # default, the seeds are FIRST_SEED, FIRST_SEED + 1, ...

usage() {
    echo "Usage: ./local_sim.sh [--num_runs=<num>] [--first_seed=<num>] [--include_cmu=<True|False>] [--include_softmax=<True|False>]   (defaults: $NUM_RUNS, $FIRST_SEED, $INCLUDE_CMU, $INCLUDE_SOFTMAX)"
}

# Opens the manual page, or prints the short usage if that fails (e.g. man isn't installed)
show_help() {
    man "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/man/local_sim.sh.1" 2>/dev/null || usage
}

while [ $# -gt 0 ]; do
    case "$1" in
        --num_runs=*) NUM_RUNS="${1#*=}" ;;
        --first_seed=*) FIRST_SEED="${1#*=}" ;;
        --include_cmu=*) INCLUDE_CMU="${1#*=}" ;;
        --include_softmax=*) INCLUDE_SOFTMAX="${1#*=}" ;;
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

ALGORITHMS=(new pdgrl)
case "$INCLUDE_CMU" in
    True|true) ALGORITHMS+=(cmu) ;;
    False|false) ;;
    *) echo "--include_cmu must be True or False (got '$INCLUDE_CMU')" >&2; exit 2 ;;
esac
case "$INCLUDE_SOFTMAX" in
    True|true) ALGORITHMS+=(softmax) ;;
    False|false) ;;
    *) echo "--include_softmax must be True or False (got '$INCLUDE_SOFTMAX')" >&2; exit 2 ;;
esac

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
