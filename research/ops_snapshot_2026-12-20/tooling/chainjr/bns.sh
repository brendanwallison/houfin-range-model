B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; G=$Q/tasks_gpu; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov
module load python3 >/dev/null 2>&1
for h in '' HO_; do python3 - $OVD/OV_SCR_ddLw_c22_litad100_${h}KA_mv_FP_jr_both.json $OVD/OV_SCR_ddLw_c22_litad100_${h}KA_mv_FP_jr_bns.json <<'PY'
import json,sys
o=json.load(open(sys.argv[1])); lk=o['population_model']['learned_kernel']
assert lk['table'].endswith('lk_table_cont_wide_exact.npz') and 'log_floor' not in lk
lk['log_floor']=-103.6; o['population_model']['_bns_comment']='12-17 BNS (user 12-17): BOTH + native kernel shape together on the validated old base (table log floor as NSHF)'
json.dump(o,open(sys.argv[2],'w'),indent=1); print('wrote',sys.argv[2])
PY
done
for s in F HO; do sed -e 's#code_cand7jr5fl"#code_cand7jr5_fls"#' -e 's#code_cand7jr5fl/#code_cand7jr5_fls/#' -e 's#HOUFIN_FLOOR_N50=10$#HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1#' \
  -e 's#_jr_both.json#_jr_bns.json#' -e 's#inits/init_both_KAJR_F280.npz#inits/init_fin_KAJR.npz#' -e 's#04_SCR_KAJR_BOTH_#04_SCR_KAJR_BNS_#g' \
  -e '1i # 12-17 BNS (user 12-17): BOTH (n50 + founders slightly free) + native kernel shape, old validated base (code_cand7jr5_fls, log floor); start = NSHF final + BOTH n50/founders' $G/04_SCR_KAJR_BOTH_${s}_gpu.task > $G/04_SCR_KAJR_BNS_${s}_gpu.task
 bash -n $G/04_SCR_KAJR_BNS_${s}_gpu.task && grep -o "^export CODE=\"[^\"]*\"\|HOUFIN_FLOOR_N50=10.*\|^OV.*\|^INIT.*" $G/04_SCR_KAJR_BNS_${s}_gpu.task; done
echo "BNS_F BNS_HO" >> $J/order_extra; tail -2 $J/order_extra; squeue -u bwa386 -n claude_roll -o "%.10i %.8T %R" </dev/null
