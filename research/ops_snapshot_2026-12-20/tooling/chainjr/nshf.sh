B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov
for v in OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr; do
python3 - $OVD/$v.json $OVD/${v}_lf.json <<'PY'
import json,sys
o=json.load(open(sys.argv[1])); lk=o['population_model']['learned_kernel']; assert 'log_floor' not in lk and lk['table'].endswith('lk_table_cont_wide_exact.npz')
lk['log_floor']=-103.6; lk['_log_floor_comment']='12-16: floor log kernel table at log 1e-45 (stopgap for float32 underflow cliffs; ledger 1043)'
json.dump(o,open(sys.argv[2],'w'),indent=1); print('wrote',sys.argv[2])
PY
done
sed -e 's#OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json#OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_lf.json#' -e 's#04_SCR_KAJR_NSH_F_gpu#04_SCR_KAJR_NSHF_F_gpu#' -e '1i # 12-16 NSHF = NSH + learned_kernel.log_floor -103.6 (NSH hit the table underflow artefact, ledger 1043)' $Q/tasks_gpu/04_SCR_KAJR_NSH_F_gpu.task > $Q/tasks_gpu/04_SCR_KAJR_NSHF_F_gpu.task
sed -e 's#OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr.json#OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr_lf.json#' -e 's#04_SCR_KAJR_NSH_F_gpu#04_SCR_KAJR_NSHF_F_gpu#' -e 's#04_SCR_KAJR_NSH_HO_gpu#04_SCR_KAJR_NSHF_HO_gpu#' -e '1i # 12-16 NSHF held-out twin (log_floor)' $J/held_04_SCR_KAJR_NSH_HO_gpu.task > $Q/tasks_gpu/04_SCR_KAJR_NSHF_HO_gpu.task
grep -h "^OV\|^INIT\|^RUNDIR\|^MAXIT\|^export CODE" $Q/tasks_gpu/04_SCR_KAJR_NSHF_*.task | cut -c1-160
echo "NSHF_F NSHF_HO" >> $J/order_extra; cat $J/order_extra
