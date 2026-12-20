# exits on: a job leaves PENDING (start/end), a new chain.log line, or an aborted segment
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
st0=$($S 'squeue -h -u bwa386 -t RUNNING -p gpu-a100,gpu-a100-dev,gpu-a100-small,gpu-h100 -o "%i %T"' </dev/null | sort | tr '\n' ' ')
c0=$($S 'wc -l < /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log 2>/dev/null || echo 0; ls -d /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_{MIX,NSH,SD05,BOTH}_*/aborted* 2>/dev/null' </dev/null)
while true; do
  sleep 600
  st=$($S 'squeue -h -u bwa386 -t RUNNING -p gpu-a100,gpu-a100-dev,gpu-a100-small,gpu-h100 -o "%i %T"' </dev/null | sort | tr '\n' ' ') || continue
  c=$($S 'wc -l < /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log 2>/dev/null || echo 0; ls -d /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_{MIX,NSH,SD05,BOTH}_*/aborted* 2>/dev/null' </dev/null)
  if [ "$st" != "$st0" ] || [ "$c" != "$c0" ]; then echo "$(date +%T) jobs: $st0 -> $st"; echo "$c"; $S 'tail -5 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log 2>/dev/null' </dev/null; exit 0; fi
done
