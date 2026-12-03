#!/bin/bash
# rerun a resumable part until it completes (OOM kills are retried)
cd /home/claude/fuzzy-prereq-cut-path-audit
for i in $(seq 1 30); do
  python3 scripts/v38_worlds.py "$@" && exit 0
  echo "retry $i after exit $?" ; sleep 20
done
