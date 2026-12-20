#!/bin/bash
# Runs --new, --pdgrl and --cmu for several seeds, one run after another.
# Everything goes in a new folder next to this script: local_sim_<time>/
#
# Usage:
#     ./local_sim.sh                  (20 seeds)
#     ./local_sim.sh --num_runs=5     (5 seeds)

set -e # stop if a run fails

NUM_RUNS=20
FIRST_SEED=1049 # the seeds are FIRST_SEED, FIRST_SEED + 1, ...

usage() {
    echo "Usage: ./local_sim.sh [--num_runs=<num>]   (default: $NUM_RUNS)"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --num_runs=*) NUM_RUNS="${1#*=}" ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if ! [[ "$NUM_RUNS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--num_runs must be a whole number, 1 or larger (got '$NUM_RUNS')" >&2
    exit 2
fi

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
    for algo in new pdgrl cmu; do
        echo "Run $run/$NUM_RUNS: --$algo, seed $seed"
        python3 queueing_rl.py --$algo --numba_seed=$seed
    done
done

echo "Done. Results are in $OUTPUT_FOLDER"
