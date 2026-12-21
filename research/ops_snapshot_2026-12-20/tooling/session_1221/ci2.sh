squeue -u bwa386 -h -o "%i %j %T %S %L %N"; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
for n in $(squeue -u bwa386 -h -t R -n claude_roll,claude_rsmall -o %N); do echo $n; ssh -n $n nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; done
tail -9 $J/roll.log | cut -c1-140; cd /scratch/07980/bwa386/houfin_cpuq/SCR
for t in 4FNB_F 4FNA_HO 4FNB_HO 4FNC_F; do f=$(ls -t 04_SCR_KAJR_${t}_gpu/seg*.log | head -1); echo "$t $(grep -oE '"iteration": [0-9]+, "objective": [0-9.]+' $f | tail -1)"; done
V=/scratch/07980/bwa386/houfin_vi; tail -3 $V/vi.log; tail -c 300 $(ls -t $V/runs/4fna*/run.log | head -1)
