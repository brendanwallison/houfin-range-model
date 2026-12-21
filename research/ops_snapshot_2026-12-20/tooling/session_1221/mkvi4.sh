B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_; N=$B/hmc/vi_task_4fn.sh
T=$Q/${p}4FNA_F_gpu.task; L=$Q/${p}FINDWNS05_F_gpu.task
ls -l $SCR/${p}4FNA_F_gpu/final_best_params.npz $SCR/${p}4FNA_F_gpu/seg1/best_params.npz; md5sum $SCR/${p}4FNA_F_gpu/final_best_params.npz $SCR/${p}4FNA_F_gpu/seg1/best_params.npz | cut -c1-32
norm(){ grep -vE '^#' $1 | tr ' ' '\n' | sort; }
echo "== task differences leader vs simplified"; diff <(norm $L) <(norm $T)
ov=$(grep -oE '/[^ "]*scr/ov/OV[^ "]*json' $T | head -1); lov=$(grep -oE '/[^ "]*scr/ov/OV[^ "]*json' $B/hmc/vi_task_dwns.sh | head -1); echo "ov $ov"; ls -l $ov
sed -e "2s|.*|# vi_task_4fn.sh METHOD SEED [TAG] (12-21): VI of the simplified four-field model (sd .2, no split readout, no error field, no regional severity), first start 4FNA_F; derived from vi_task_dwns.sh|" -e "s|$lov|$ov|" -e 's|code_cand7jr5_fin"|code_cand7jr5_finherr"|' -e 's|TAG=${3:-dwns_|TAG=${3:-4fna_|' -e 's|VI_DWNS_INIT|VI_4FN_INIT|; s|KAJR_FINDWNS05_F_gpu/final|KAJR_4FNA_F_gpu/final|' -e 's|DWNS_mass|4FNA_mass|g' $B/hmc/vi_task_dwns.sh > $N; bash -n $N && diff $B/hmc/vi_task_dwns.sh $N | grep '^>' | cut -c1-200
echo "== env check vs fit task"; ex(){ grep -E '^export' $1 | tr ' ' '\n' | grep -E '^HOUFIN|^CODE|AGE_MODEL' | sort -u; }; diff <(ex $T) <(ex $N) && echo same
for k in DATA EXTRA; do diff <(grep "^$k=" $T | tr ' ' '\n' | sed 's/.*="//; s/"//' | sort) <(grep "^$k=" $N | sed "s|\$B|$B|g" | tr ' ' '\n' | sed 's/.*="//; s/"//' | sort) >/dev/null && echo "$k same" || { echo "$k differs"; grep "^$k=" $T | cut -c1-300; }; done
mkdir -p $J/staged
for x in "PREP|prep 1 4fna_prep|4fna_prep/vi_prep.json|" "MF1|mf 1|4fna_mf_s1/result.json|" "FL1|flow 1 4fna_flow2_s1|4fna_flow2_s1/result.json|VI_FLOW_CAP=0.5 VI_FLOW_SHCAP=2.0 VI_FLOW_OUTSCALE=0.2 VI_PILOT_MINVALID=0.8 VI_FLOW_INIT=/scratch/07980/bwa386/houfin_vi/runs/4fna_mf_s1/state.pkl "; do IFS='|' read n a r e <<< "$x"
printf '# 12-21 VI of the simplified four-field model from its first converged solution: %s\nVI_CMD="%sbash %s %s"\nVI_RES=/scratch/07980/bwa386/houfin_vi/runs/%s\n' "$n" "$e" "$N" "$a" "$r" > $J/staged/${p}VI4FN_${n}_gpu.task; done; cat $J/staged/${p}VI4FN_*; grep -n 'VIDWNS\|VIH_\|_MF\|_FL\|PREP' $J/roll.sh $B/runs/cpuq/plan2.py | head -20
