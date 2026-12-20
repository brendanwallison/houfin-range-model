#!/bin/bash
# exits (one notification) on: crash, stall > 30 min, any fit finished, mixture end year moved > 0.25 yr from 1992, or no process
D=/e/Datasets/houfin/grid54/sandbox/FIXATTR
while true; do
  for a in mix nshape both; do
    T=$D/fit_fitprev_$a/trace.jsonl; L=$D/log_fitprev_$a.txt
    e=$(awk '/fit_start/{f=1} f' $L 2>/dev/null | grep -E "Traceback|Error|Killed|MemoryError" | tail -1)
    [ -n "$e" ] && { echo "$a CRASH: ${e:0:200}"; exit 0; }
    age=$(( $(date +%s) - $(stat -c %Y $T) ))
    [ $age -gt 1800 ] && { echo "$a STALL: trace not updated for $((age/60)) min"; exit 0; }
    l=$(tail -1 $T); it=$(echo "$l" | grep -oE '"iteration": ?[0-9]+' | grep -oE '[0-9]+$')
    [ "${it:-0}" -ge 200 ] && { echo "$a FINISHED: $(echo $l | cut -c1-160)"; exit 0; }
    if [ $a = mix ]; then x=$(echo "$l" | grep -oE '"x_end": ?[-0-9.]+' | grep -oE '[-0-9.]+$'); [ -n "$x" ] && awk -v x=$x 'BEGIN{exit !(x<1991.75||x>1992.25)}' && { echo "mix END YEAR MOVED: it $it x $x"; exit 0; }; fi
  done
  MSYS_NO_PATHCONV=1 wsl pgrep -f fitprev >/dev/null 2>&1 || { echo "NO fitprev PROCESS RUNNING"; exit 0; }
  sleep 120
done
