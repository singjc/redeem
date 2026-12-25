#!/bin/bash
#SBATCH -t 01:30:00
#SBATCH --mem=32G
#SBATCH -c 16
#SBATCH -J dquartic-build
#SBATCH -o logs/build.%j.out
# Build + test redeem-dquartic on Codon (CPU), then a CUDA build for A100/H200 (sm_80 PTX).
# Submit from /nfs/research/juan/singj/dquartic.
# Toolchain: rustup 1.92.0 installed under $W (RUSTUP_HOME=$W/rustup, CARGO_HOME=$W/cargo-home).
set -euo pipefail
W=/nfs/research/juan/singj/dquartic
export RUSTUP_HOME=$W/rustup CARGO_HOME=$W/cargo-home
export PATH=$CARGO_HOME/bin:$PATH
BIN_DIR=${DQ_BIN_DIR:-$W/bin}
# Relative to $W (the cd below would otherwise move it into the source tree).
case $BIN_DIR in /*) ;; *) BIN_DIR=$W/$BIN_DIR;; esac
cd "${DQ_SOURCE:-$W/redeem}"
CARGO_TARGET_DIR=$W/target cargo test -p redeem-dquartic -j 16
CARGO_TARGET_DIR=$W/target cargo build --release -p redeem-dquartic -j 16
mkdir -p "$BIN_DIR" && cp "$W/target/release/dquartic" "$BIN_DIR/.dq" && mv "$BIN_DIR/.dq" "$BIN_DIR/dquartic"
echo built cpu
module load cuda/12.2.0
CUDA_ROOT=$CUDA_HOME CUDA_COMPUTE_CAP=80 CARGO_TARGET_DIR=$W/target-cuda \
  cargo build --release -p redeem-dquartic --features cuda -j 16
cp "$W/target-cuda/release/dquartic" "$BIN_DIR/.dqc" && mv "$BIN_DIR/.dqc" "$BIN_DIR/dquartic-cuda"  # mv: running jobs keep the old inode
echo built cuda
