B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; r=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H10_F_gpu
ls -la --time-style=+%T $r $r/seg2; grep -o '"iteration": [0-9]*, "objective": [0-9.]*' $r/seg2.log | tail -1; cat $r/perturb_next 2>/dev/null
grep "VS0H10" $B/runs/jr/roll.log | tail -2 | cut -c1-260
cp -r $r $r.cpchk 2>/dev/null; python3 $B/runs/cpuq/plan2.py $r.cpchk 6000 x; rm -rf $r.cpchk
