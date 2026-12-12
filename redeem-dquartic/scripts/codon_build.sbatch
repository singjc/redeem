#!/bin/bash
#SBATCH -t 01:00:00
#SBATCH --mem=24G
#SBATCH -c 16
#SBATCH -J dquartic-build
#SBATCH -o logs/build.%j.out
# Build + test redeem-dquartic on Codon. Submit from /nfs/research/juan/singj/dquartic.
# Toolchain: rustup 1.92.0 installed under $W (RUSTUP_HOME=$W/rustup, CARGO_HOME=$W/cargo-home).
set -euo pipefail
W=/nfs/research/juan/singj/dquartic
export RUSTUP_HOME=$W/rustup CARGO_HOME=$W/cargo-home CARGO_TARGET_DIR=$W/target
export PATH=$CARGO_HOME/bin:$PATH
cd "$W/redeem"
cargo test -p redeem-dquartic -j 16
cargo build --release -p redeem-dquartic -j 16
mkdir -p "$W/bin" && cp "$W/target/release/dquartic-extract" "$W/bin/"
echo built
