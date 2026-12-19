#!/bin/bash
# Compile and test the local working tree on Codon (CPU), without a local cargo build.
# Usage (from anywhere in the repo):  CHECK_NAME=<your-lane> redeem-dquartic/scripts/codon_check.sh [test filter]
# Copies the tracked + modified files into experiments/check-<name>/src on Codon and runs
# `cargo test -p redeem-dquartic [filter]` in a short Slurm job, printing the result.
set -euo pipefail
name=${CHECK_NAME:?set CHECK_NAME to your lane name}
case "$name" in *[!a-z0-9_-]*) echo "CHECK_NAME: use [a-z0-9_-]" >&2; exit 2;; esac
W=/nfs/research/juan/singj/dquartic
dest=$W/experiments/check-$name/src
root=$(git rev-parse --show-toplevel)
cd "$root"
ssh -o BatchMode=yes codon "mkdir -p '$dest'"
# Tracked files plus new untracked ones (not ignored), as they are on disk now.
git ls-files -co --exclude-standard -z | rsync -a --from0 --files-from=- ./ "codon:$dest/"
log=$W/logs/check-$name.log
ssh -o BatchMode=yes codon "cd '$W' && srun -t 00:40:00 -c 8 --mem=32G -J dq-check-$name bash -c '
  export RUSTUP_HOME=$W/rustup CARGO_HOME=$W/cargo-home CARGO_TARGET_DIR=$W/target-check
  cd $dest && $W/cargo-home/bin/cargo test -p redeem-dquartic -j 8 ${1:-} > $log 2>&1; echo cargo exit \$?'
  grep -A14 -E '^error' $log | head -150; grep -E '^test |^test result|panicked|FAILED' $log | tail -40" 2>&1 | grep -v bashrc
echo "full log: codon:$log"
