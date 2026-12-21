#!/bin/bash
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq; P=/mnt/e/Datasets/houfin/grid54/sandbox/POOL_FINAL/progress.log
st() { echo "$(grep -c 'LOCAL END' $C/local_tasks.log) $(grep -c READOUT $P) $(ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu 'squeue -u bwa386 -h -t R -o %j' 2>/dev/null | sort | tr '\n' ,)"; }
a=$(st); end=$(( $(date +%s) + 3300 ))
while [ $(date +%s) -lt $end ]; do sleep 120; b=$(st); [ "$b" != "$a" ] && { echo "changed: $a -> $b"; exit 0; }; done; echo "timeout $a"
