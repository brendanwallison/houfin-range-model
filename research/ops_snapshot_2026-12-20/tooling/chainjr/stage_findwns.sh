set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; ST=$B/runs/jr/staged; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
H='# 12-18 FINDWNS (user 12-18 "Yes"): FIN + native-range map for disease (HOUFIN_DIS_NATW) WITHOUT the regional severity field (HOUFIN_NO_WSEV, switch already in code_cand7jr5_fin); start = FINDW F optimum'
F=$SC/04_SCR_KAJR_FINDW_F_gpu; FP=$F/final_best_params.npz; [ -e $FP ] || FP=$(ls -d $F/seg[0-9]* | grep -v "\.log$" | sort -V | tail -1)/best_params.npz
for s in F HO; do
  { echo "$H"; sed -e "s#FINDW_#FINDWNS_#g; s#HOUFIN_DIS_NATW=1#HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1#" $Q/tasks_gpu/04_SCR_KAJR_FINDW_${s}_gpu.task; } > $ST/04_SCR_KAJR_FINDWNS_${s}_gpu.task
done
sed -i "s#^INIT=.*#INIT=\"$FP\"#" $ST/04_SCR_KAJR_FINDWNS_F_gpu.task
grep -E "^(INIT|RUNDIR)" $ST/04_SCR_KAJR_FINDWNS_*_gpu.task; grep -c "HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1" $ST/04_SCR_KAJR_FINDWNS_*_gpu.task; grep -o "sigma0 [0-9.]*" $ST/04_SCR_KAJR_FINDWNS_*_gpu.task
