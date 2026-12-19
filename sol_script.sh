#!/bin/bash
#SBATCH -c 100
#SBATCH -t 0-12
#SBATCH --mem=32G

module load mamba/latest

source activate RL_queueing_env

# Pass the algorithm when submitting: sbatch sol_script.sh --new (or --pdgrl)
python3 queueing_rl.py "$@"
