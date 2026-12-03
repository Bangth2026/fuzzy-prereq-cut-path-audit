#!/bin/bash
# rerun resumable parts until they complete (OOM kills are retried); one thread per process
cd /home/claude/fuzzy-prereq-cut-path-audit
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for part in "$@"; do
  for i in $(seq 1 30); do
    python3 scripts/v39_worlds.py "$part" && break
    echo "retry $i after exit $?"; sleep 20
  done
done
