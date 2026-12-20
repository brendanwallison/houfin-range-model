#!/bin/bash
# emits: every 10th iteration per arm (it, total, x), crashes, stalls (>25 min no trace growth), finishes
D=/e/Datasets/houfin/grid54/sandbox/FIXATTR
declare -A last seen
while true; do
  for a in mix nshape both; do
    T=$D/fit_fitprev_$a/trace.jsonl; L=$D/log_fitprev_$a.txt
    if awk "/fit_start/{f=1} f" $L 2>/dev/null | grep -qE "Traceback|Error|Killed|MemoryError" && [ -z "${seen[err$a]}" ]; then seen[err$a]=1; echo "$a CRASH: $(awk "/fit_start/{f=1} f" $L | grep -E "Traceback|Error|Killed" | tail -1 | cut -c1-200)"; fi
    [ -f $T ] || continue
    line=$(tail -1 $T)
    it=$(echo "$line" | grep -oE '"iteration": ?[0-9]+' | grep -oE '[0-9]+$')
    tot=$(echo "$line" | grep -oE '"total": ?[-0-9.]+' | head -1 | grep -oE '[-0-9.]+$')
    x=$(echo "$line" | grep -oE '"(x_end|x|intro_mix_end)": ?[-0-9.]+' | head -1 | grep -oE '[-0-9.]+$')
    if [ -n "$it" ] && [ "$it" != "${last[$a]}" ]; then
      last[$a]=$it; seen[t$a]=$(date +%s)
      if [ $((it % 10)) -eq 0 ] || [ "$it" -le 1 ]; then echo "$a it $it total $tot ${x:+x $x}"; fi
      [ "$it" -ge 200 ] && echo "$a FINISHED it $it total $tot ${x:+x $x}"
    fi
    if [ -n "${seen[t$a]}" ] && [ $(( $(date +%s) - ${seen[t$a]} )) -gt 1500 ] && [ -z "${seen[st$a]}" ]; then seen[st$a]=1; echo "$a STALL: no new iteration for 25 min (last it ${last[$a]})"; fi
  done
  if ! MSYS_NO_PATHCONV=1 wsl pgrep -f fitprev >/dev/null 2>&1; then echo "NO fitprev PROCESS RUNNING"; exit 0; fi
  sleep 60
done
