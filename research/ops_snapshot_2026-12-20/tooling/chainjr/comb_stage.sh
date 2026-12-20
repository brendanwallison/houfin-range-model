B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov
python3 $J/mk_f280.py $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_al2.json $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_al2f280.json </dev/null
T=$Q/tasks_gpu/04_SCR_KAJR_AL2_F_gpu.task; N=$Q/tasks_gpu/04_SCR_KAJR_A2F_F_gpu.task
{ echo "# 12-15 combination arm: doubled Allee (n50 + floor) + founders 280; warm start = doubled-Allee optimum"; grep -v '^OV=\|^INIT=\|^MAXIT=\|^RUNDIR=\|^# 12-14 doubled' $T; echo "OV=\"$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_al2f280.json\""; echo 'INIT="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AL2_F_gpu/seg1/best_params.npz"'; echo 'MAXIT="3000"'; echo 'RUNDIR="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_A2F_F_gpu"'; } > $N
grep -E '^(OV|INIT|RUNDIR)=' $N
sed -e 's/doubled-Allee refit/doubled-Allee + founders-280 refit/; s/AL2/A2F/g; s/al2 3677985/a2f 3677985/; s/(doubled Allee n50 + floor)/(doubled Allee + founders 280)/' $J/al2_node.sh > $J/a2f_node.sh; grep -E "gpu_task|jlog \"A2F start" $J/a2f_node.sh
