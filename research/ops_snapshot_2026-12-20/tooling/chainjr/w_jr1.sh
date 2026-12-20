#!/bin/bash
# wake on any new chain.log line, job 1 state change, or job gone
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
n0=$($S "wc -l < /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log 2>/dev/null || echo 0"); s0=$($S "squeue -h -j 3677985 -o %T")
echo "start lines $n0 state $s0"
while :; do
  sleep 300
  n=$($S "wc -l < /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log 2>/dev/null || echo 0") || { echo "ssh failed"; exit 2; }
  s=$($S "squeue -h -j 3677985 -o '%T %L %S %N'")
  if [ "${n:-0}" != "$n0" ]; then echo "NEW chain.log lines:"; $S "tail -n +$((n0+1)) /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log"; echo "job: $s"; exit 0; fi
  [ -z "$s" ] && { echo "job 3677985 left the queue"; exit 0; }
  st=${s%% *}; [ "$st" != "$s0" ] && { echo "state change: $s"; exit 0; }
done
