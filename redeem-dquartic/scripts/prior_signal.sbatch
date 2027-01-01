#!/bin/bash
#SBATCH --job-name=dq-priorsig
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/priorsig.%j.out
set -euo pipefail
cd /gpfs/research/juan/singj/dquartic
exec venv/bin/python -u analysis/prior_signal.py "$@"
