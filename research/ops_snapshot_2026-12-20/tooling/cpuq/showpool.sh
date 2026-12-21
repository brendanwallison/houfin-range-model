Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; ls $Q/*.sbatch; grep -E "^#SBATCH|lane|LANES|nodes" $Q/pool.sbatch | head -30
