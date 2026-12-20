B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
ls -t $J/*.log $J/logs/* 2>/dev/null | head -3
L=$(ls -t $J/lane*3685198* $J/logs/*3685198* 2>/dev/null | head -1); echo "log: $L"; [ -n "$L" ] && tail -8 $L
squeue -j 3685198 -o "%i %T %L %N" </dev/null; ls $J/locks
