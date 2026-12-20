J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
tail -n 8 $J/armsB.o3685198; echo ===; grep -n "lane\|chain\|roll" $J/arms_both.slurm | head
echo === EXP; for s in 2 3 4 5; do d=$SC/04_SCR_KAJR_FINEXP_F_gpu/seg$s; echo "seg$s"; grep -o '"stop[^,]*\|"message[^,]*\|"nit[^,]*\|"iterations[^,]*' $d/result.json 2>/dev/null | head -3; tail -n 2 $d.log | cut -c1-250; done
ssh_ok=1; nvidia-smi >/dev/null 2>&1
