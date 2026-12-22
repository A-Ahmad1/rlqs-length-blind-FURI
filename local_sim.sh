#!/bin/bash
# Runs the chosen algorithms (default: new and pdgrl) for several seeds, one run after another.
# Everything goes in a new folder next to this script: local_sim_<time>/
#
# Usage:
#     ./local_sim.sh                                      (20 seeds of new and pdgrl)
#     ./local_sim.sh --num_runs=5                         (5 seeds)
#     ./local_sim.sh --first_seed=2000                    (seeds 2000, 2001, ...)
#     ./local_sim.sh --include_algos=new,pdgrl,softmax    (choose the algorithms, no spaces)
#     ./local_sim.sh --system_params=<file.yaml>          (the queueing system, see params/system/)
#     ./local_sim.sh --learning_params=<file.yaml>        (the learning settings, see params/learning/)
#     ./local_sim.sh --store_qtable=ON                    (also save the q-table of new and softmax)
#     ./local_sim.sh --yes                                (answer yes to every question, for scripts and GUIs)

set -e # stop if a run fails

NUM_RUNS=20
INCLUDE_ALGOS=new,pdgrl
SYSTEM_PARAMS=""   # no file = the defaults in load_params.py
LEARNING_PARAMS=""
VALID_ALGOS="new pdgrl cmu softmax coin" # the flags of queueing_rl.py, without the --
FIRST_SEED=1049 # default, the seeds are FIRST_SEED, FIRST_SEED + 1, ...
STORE_QTABLE=OFF
ASSUME_YES=false # --yes answers yes to every question, for scripts and GUIs

usage() {
    echo "Usage: ./local_sim.sh [--num_runs=<num>] [--first_seed=<num>] [--include_algos=<algo,algo,...>] [--system_params=<file>] [--learning_params=<file>] [--store_qtable=<ON|OFF>] [--yes]   (defaults: $NUM_RUNS, $FIRST_SEED, $INCLUDE_ALGOS)"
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
        --system_params=*) SYSTEM_PARAMS="$(realpath "${1#*=}")" ;;
        --learning_params=*) LEARNING_PARAMS="$(realpath "${1#*=}")" ;;
        --store_qtable=*) STORE_QTABLE="${1#*=}" ;;
        --yes) ASSUME_YES=true ;;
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

if [[ "$STORE_QTABLE" != "ON" && "$STORE_QTABLE" != "OFF" ]]; then
    echo "--store_qtable must be ON or OFF (got '$STORE_QTABLE')" >&2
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

# Check the yaml files before creating the folder. A bad file prints what's wrong and stops here
PARAM_ARGS=()
if [ -n "$SYSTEM_PARAMS" ]; then PARAM_ARGS+=("--system_params=$SYSTEM_PARAMS"); fi
if [ -n "$LEARNING_PARAMS" ]; then PARAM_ARGS+=("--learning_params=$LEARNING_PARAMS"); fi
N_QUEUE=$(python3 -c 'from load_params import SYSTEM; print(len(SYSTEM["prob_success"]))' "${PARAM_ARGS[@]}")

if [ "$STORE_QTABLE" = ON ]; then
    for algo in "${ALGORITHMS[@]}"; do
        if [[ "$algo" != new && "$algo" != softmax ]]; then
            echo "NOTE: q-table and n-table only stored for new/softmax. The $algo algorithm will not store these values."
        fi
    done

    if [ "$N_QUEUE" -gt 10 ]; then
        echo "WARNING! Are you sure you want to save the q-table? Storage requirements increase exponentially with Number of Queues O(2^N)"
        if [ "$ASSUME_YES" = true ]; then
            echo "Continuing because of --yes"
        else
            prompt="This system has $N_QUEUE queues ($((2**N_QUEUE)) states). Continue? [y/N] "
            while true; do
                IFS= read -rp "$prompt" answer # IFS= keeps the answer exactly as typed (" y" is not "y")
                case "$answer" in
                    y|Y) break ;;
                    n|N|"") echo "Stopped, nothing was run"; exit 1 ;;
                esac
                prompt="Please enter y/N: "
            done
        fi
    fi
fi

OUTPUT_FOLDER="local_sim_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir "$OUTPUT_FOLDER"

# Run a copy, so editing the code or yaml files during the simulation can't change the remaining runs
# Note: also keeps a copy of them so you have a saved code state for the simulation.
cp queueing_rl.py load_params.py "$OUTPUT_FOLDER/"
PARAM_ARGS=()
if [ -n "$SYSTEM_PARAMS" ]; then
    cp "$SYSTEM_PARAMS" "$OUTPUT_FOLDER/system_params.yaml"
    PARAM_ARGS+=(--system_params=system_params.yaml)
fi
if [ -n "$LEARNING_PARAMS" ]; then
    cp "$LEARNING_PARAMS" "$OUTPUT_FOLDER/learning_params.yaml"
    PARAM_ARGS+=(--learning_params=learning_params.yaml)
fi
cd "$OUTPUT_FOLDER"

echo "Saving to $OUTPUT_FOLDER"
for ((run = 1; run <= NUM_RUNS; run++)); do
    seed=$((FIRST_SEED + run - 1))
    for algo in "${ALGORITHMS[@]}"; do
        echo "Run $run/$NUM_RUNS: --$algo, seed $seed"
        python3 queueing_rl.py --$algo --numba_seed=$seed --store_qtable=$STORE_QTABLE "${PARAM_ARGS[@]}"
    done
done

echo "Done. Results are in $OUTPUT_FOLDER"
