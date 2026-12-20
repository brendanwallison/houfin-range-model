date; JR=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu
cat $JR/F_dev_3677995.out | tail -3; ls $R 2>&1; grep -m1 '"stage": "start"' $R/seg1.log | cut -c1-120; tail -n 1 $R/seg1/trace.jsonl 2>/dev/null | cut -c1-120
grep -o 'HOUFIN_BBL_K0=1\|k0season' /proc/$(pgrep -u bwa386 -f "KAJR_F_gpu/seg1" | head -1)/cmdline 2>/dev/null | head -2
squeue -u bwa386 -o "%.10i %.12j %.8T %.10L %.12R"
