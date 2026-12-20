SC=/scratch/07980/bwa386/houfin_cpuq/SCR; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
ls -d $SC/*F280* $SC/*280* 2>/dev/null; ls -la $B/inits/init_both_KAJR_F280.npz 2>&1
for d in $(ls -d $SC/*280* 2>/dev/null); do ls -la $d | head; done
ls $B/runs/cpuq/tasks_gpu/ | grep -i "280\|BOTH\|MIX\|NSH\|SD05"
