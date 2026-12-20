set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; PY=/work/07980/bwa386/ls6/houfin/venv/bin/python; OVD=$B/refit1202/finch/scr/ov
md5sum $B/inits/learnk/lk_table_cont_wide_exactlog.npz
[ -d $B/code_cand7jr5flL ] || cp -rp $B/code_cand7jr5fl $B/code_cand7jr5flL
cp $J/age_priors_logtab.py $B/code_cand7jr5flL/src/model/age_priors.py; md5sum $B/code_cand7jr5flL/src/model/age_priors.py
for v in OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr; do
$PY - $OVD/$v.json $OVD/${v}_lt.json <<'PY'
import json,sys
o=json.load(open(sys.argv[1])); lk=o['population_model']['learned_kernel']; assert lk['table'].endswith('lk_table_cont_wide_exact.npz')
lk['table']='/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/learnk/lk_table_cont_wide_exactlog.npz'
lk['_table_log_comment']='12-16: log-domain exact table (logtable; no float32 underflow cliffs), ledger 1044'
json.dump(o,open(sys.argv[2],'w'),indent=1); print('wrote',sys.argv[2])
PY
done
$PY - <<'PY'
import numpy as np
src='/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/final_best_params.npz'; p=dict(np.load(src))
print('start shapes q', p['lk_shape_q_juv'], p['lk_shape_q_ad'], '-> a', .16+1.68*p['lk_shape_q_juv'], .16+1.68*p['lk_shape_q_ad'])
for a,tag in ((0.85,'85'),(1.0,'100')):
    d=dict(p); q=(a-.16)/1.68; d['lk_shape_q_juv']=np.array(q); d['lk_shape_q_ad']=np.array(q)
    out=f'/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/init_ms{tag}_KAJR_F.npz'; np.savez(out,**d); print(out, q)
PY
for tag in 85 100; do
  sed -e "s#$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_spl0.json#$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_lt.json#" -e 's#code_cand7jr5fl/#code_cand7jr5flL/#g' -e 's#code_cand7jr5fl"#code_cand7jr5flL"#g' \
      -e "s#^INIT=.*#INIT=\"$B/inits/init_ms${tag}_KAJR_F.npz\"#" -e 's#^MAXIT=.*#MAXIT="3000"#' -e "s#04_SCR_KAJR_SPL0_F_gpu#04_SCR_KAJR_MS${tag}_F_gpu#" \
      -e "1i # 12-16 multi-start (user): corrected model on the log-domain kernel table, both kernel shapes started at a = .${tag} (MS100 = 1.0); does the fit return to .63/.67 or find a basin the old-table bands walled off (ledger 1045/1046)" \
      $Q/tasks_gpu/04_SCR_KAJR_SPL0_F_gpu.task > $Q/tasks_gpu/04_SCR_KAJR_MS${tag}_F_gpu.task
  touch $J/screen_MS${tag}
  grep -h "^OV\|^PROG\|^INIT\|^MAXIT\|^RUNDIR" $Q/tasks_gpu/04_SCR_KAJR_MS${tag}_F_gpu.task; grep -o 'CODE="[^"]*"' $Q/tasks_gpu/04_SCR_KAJR_MS${tag}_F_gpu.task
done
cp -p $J/roll.sh $J/roll.sh.bak1216ms; sed -i 's/^ORDER="SPL0_F /ORDER="MS85_F MS100_F SPL0_F /' $J/roll.sh; grep -n '^ORDER=' $J/roll.sh; bash -n $J/roll.sh && echo syntax ok
