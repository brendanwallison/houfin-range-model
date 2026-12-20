B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
grep -v "^#" $Q/tasks_gpu/04_SCR_KAJR_BOTH_HO_gpu.task | grep "^OV\|^INIT\|^RUNDIR\|^MAXIT\|^EXTRA\|^export" | cut -c1-250
ls $B/refit1202/finch/scr/ov/ | grep "jr_\(lt\|both\|lf\)"
ls $B | grep code_cand7jr5
grep -n "ORDER\|order_extra" $J/../jr/roll.sh 2>/dev/null | head; ls $J | grep -i roll
