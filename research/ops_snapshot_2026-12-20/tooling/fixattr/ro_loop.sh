#!/bin/bash
# ro_loop.sh (12-16): every 10 min, read runs/jr/roll.log on TACC; for each segment that ENDed with a best_params.npz not yet read,
# copy it to E:/.../ROLL/<task>/<seg>.npz, run the standard readout (ro_one.sh, arm's own config; cores 17-24) and the table vs the
# corrected model (ROLL/<task>/<seg>.md/.json). Processed list: ROLL/processed.txt. Stop: touch ROLL/STOP.
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL; F=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; PY=/home/breallis/houfin/venv/bin/python
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"; touch $R/processed.txt
while [ ! -e $R/STOP ]; do
  ends=$($S "grep ' END ' /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log 2>/dev/null | awk '{print \$5, \$7}'" </dev/null)
  while read -r task seg; do
    [ -z "$task" ] && continue; key="$task $(basename $seg)"; grep -qxF "$key" $R/processed.txt && continue
    arm=$(echo $task | sed 's/^04_SCR_KAJR_//; s/_\(F\|HO\)_gpu$//'); mkdir -p $R/$task; out=$R/$task/$(basename $seg)
    if ! $S "test -e $seg/best_params.npz" </dev/null; then echo "$key" >> $R/processed.txt; echo "$(date +%T) $key no best_params" >> $R/loop.log; continue; fi
    $S "cat $seg/best_params.npz" </dev/null > $out.npz || continue
    tag=roll_${arm}_$(echo $task | grep -o '_\(F\|HO\)_gpu' | cut -d_ -f2)_$(basename $seg)
    bash $D/ro_one.sh $arm $out.npz $tag 17-24 8 >> $R/loop.log 2>&1
    if [ -e $F/ro_$tag.npz ]; then
      $PY -I $D/ro_table.py $F/ro_$tag.npz $F/ro_ro_CORR.npz $out.md "$task $(basename $seg)" >> $R/loop.log 2>&1
      echo "$key" >> $R/processed.txt; echo "$(date +%T) $key read -> $out.md" >> $R/loop.log
    else echo "$(date +%T) $key READOUT FAILED (see $F/log_$tag.txt)" >> $R/loop.log; echo "$key" >> $R/processed.txt; fi
  done <<< "$ends"
  sleep 600
done
