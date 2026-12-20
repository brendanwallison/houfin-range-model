#!/bin/bash
# Preempt SMC S1117mix1 on v330-013 ONLY right after it saves a stage (a new smc_stage line), unless replacement slots have
# taken the prior tasks first. Kills only the python process (verified by its SMC_DIR), then confirms the continuation.
S="timeout 90 ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; L=$B/runs/final/SMC_S1117mix1/run.log
n0=$($S "grep -c smc_stage $L"); echo "$(date +%T) stage lines now $n0"
while true; do
  sleep 120
  st=$($S "grep -c smc_stage $L; ls $B/runs/gpuq/pending | grep -c a_00000_prior; ls $B/runs/gpuq/running | grep -c a_00000_prior" 2>/dev/null) || continue
  set -- $st; n=$1; pend=$2; runp=$3
  [ "$pend" = 0 ] && { echo "$(date +%T) no prior task pending (running $runp): no kill needed"; break; }
  if [ "$n" -gt "$n0" ]; then
    pid=$($S "ssh -o BatchMode=yes v330-013 bash $B/code_settle/whoruns.sh" | grep "SMC_S1117mix1" | awk '{print $3}')
    [ -z "$pid" ] && { echo "$(date +%T) mix1 not running on v330-013; nothing to kill"; break; }
    $S "ssh -o BatchMode=yes v330-013 kill $pid"; echo "$(date +%T) stage saved (lines $n0 -> $n); killed mix1 python pid $pid"
    sleep 120; $S "ls $B/runs/gpuq/pending; ls $B/runs/gpuq/running"; break
  fi
done
