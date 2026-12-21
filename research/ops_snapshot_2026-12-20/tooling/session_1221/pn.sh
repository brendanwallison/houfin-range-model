B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; r=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0K1_F_gpu
ls -la $r; cat $r/perturb_next 2>/dev/null; sed -n 28,75p $B/runs/jr/roll.sh | cut -c1-420; ls $B/runs/cpuq/done | grep VS0
