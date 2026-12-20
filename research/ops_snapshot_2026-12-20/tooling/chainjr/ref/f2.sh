B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
echo "== gpu_run.sh"; cat $B/runs/cpuq/gpu_run.sh
echo "== plan2.py head"; head -30 $B/runs/cpuq/plan2.py
echo "== trees"; ls -d $B/code_cand* 
echo "== APC grep cand7"; grep -rn "NATAL_APC" $B/code_cand7/research/exp/invasion_sandbox/*.py | head -20
echo "== APC env in launcher"; grep -n "APC\|CODE=" $B/hmc/smc_fp_run.sh $B/hmc/smc_fp_leg.slurm | head
echo "== smc_fp_leg.slurm"; cat $B/hmc/smc_fp_leg.slurm
echo "== smc_fp_run.sh"; cat $B/hmc/smc_fp_run.sh
