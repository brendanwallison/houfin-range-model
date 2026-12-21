Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; sed -n '/^#SBATCH -o/,$p' $Q/pool.sbatch | head -40; ls $Q/*.sh | head; grep -n "no task\|exit\|break\|sleep" $Q/lane.sh | head -20
