J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; cd $J
cat > roll_node1.sh <<'X'
. /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.sh
# 12-20: single-GPU node (gpu-a100-small): one lane only
rl(){ for r in 1 2 3 4; do lane $1; [ -e $J/STOP ] && break; remaining || break; sleep 10; done; }
rl 0
X
sed -e 's/^#SBATCH -p gpu-a100-dev/#SBATCH -p gpu-a100-small/' -e 's/^#SBATCH -t 02:00:00/#SBATCH -t 12:00:00/' -e 's/^#SBATCH -J claude_roll/#SBATCH -J claude_roll/' -e 's#bash $J/roll_node.sh#bash $J/roll_node1.sh#' -e 's/^if \[ ! -e $J\/STOP \].*$/rlog "small job end (no resubmit)"/' -e '2s/.*/# 12-20 single-GPU roll job on gpu-a100-small (dev queue backed up to 16:12); one lane, no resubmit/' rolldev.slurm > rollsmall.slurm
cat rollsmall.slurm | grep -vE '^$'
sbatch rollsmall.slurm | grep Submitted
