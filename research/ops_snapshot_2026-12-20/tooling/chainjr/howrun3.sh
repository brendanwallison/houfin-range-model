Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
echo ==lane; cat $Q/lane.sh | head -40; echo ==refill; head -30 $Q/gpu_refill.sh
grep -h "F280\|KAJR_F_gpu" $Q/logs/lanes.log | tail -8
ls -t $Q/*.slurm $Q/../*.slurm 2>/dev/null | head
