#!/bin/bash
#SBATCH -t 02:00:00
#SBATCH --mem=64G
#SBATCH -c 16
#SBATCH --gres=gpu:a100:1
#SBATCH -J dquartic-deconv
#SBATCH -o logs/deconv.%j.out
# Deconvolute one store with a trained model; arguments pass through to `dquartic deconvolve`.
# e.g. sbatch codon_deconvolve.sbatch --store S --queries Q --model runs/train_N --out O \
#        --merge 8 --library L --peptide-target 0.8
set -uo pipefail
cd /nfs/research/juan/singj/dquartic
module load cuda/12.2.0
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
# CPU (no GPU, add --device cpu): sbatch --gres=none -c 32 codon_deconvolve.sbatch ... --device cpu
BIN=bin/dquartic-cuda; [[ " $* " == *" --device cpu "* ]] && BIN=bin/dquartic
$BIN deconvolve "$@" 2>&1
