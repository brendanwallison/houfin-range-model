#!/bin/bash
# 11-19: every 10 min check CPU-pool nodes (via runs/cpuq/nodemem.sh). Wake on memory > 94%, a new failed_ marker, a new crash line, or 6 h.
S="timeout 120 ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
o0=$($S "bash $Q/nodemem.sh"); f0=$(echo "$o0" | awk '/^F /{print $2}'); c0=$(echo "$o0" | grep -c "END"); last0=$(echo "$o0" | grep END | tail -1); t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt 21600 ]; do
  sleep 600; out=$($S "bash $Q/nodemem.sh") || continue
  hi=$(echo "$out" | awk '$1 ~ /^c[0-9]/ && $2 > 94'); f=$(echo "$out" | awk '/^F /{print $2}'); last=$(echo "$out" | grep END | tail -1)
  [ -n "$hi" ] && { echo "MEMORY HIGH"; echo "$out"; exit 0; }
  [ "${f:-0}" -gt "${f0:-0}" ] && { echo "NEW FAILED MARKER"; echo "$out"; exit 0; }
  [ -n "$last" ] && [ "$last" != "$last0" ] && { echo "LANE CRASH"; echo "$out"; exit 0; }
done
echo "PERIODIC 6h"; echo "$out"
