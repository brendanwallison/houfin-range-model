B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov; PY=/work/07980/bwa386/ls6/houfin/venv/bin/python
md5sum $B/code_cand7jr5fl/src/model/age_priors.py </dev/null
F280B=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F280_F_gpu/final_best_params.npz; ls -la $F280B </dev/null
$PY $J/mk_both_tacc.py $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_f280.json $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_both.json $F280B $B/inits/init_both_KAJR_F280.npz </dev/null
T=$Q/tasks_gpu/04_SCR_KAJR_F280_F_gpu.task; N=$Q/tasks_gpu/04_SCR_KAJR_BOTH_F_gpu.task
{ echo "# 12-15 both-free arm (user): n50 ~ N(pinned,.10) + log founders ~ N(log 280,.10); floor 10 x n50 (code_cand7jr5fl, HOUFIN_FLOOR_N50=10); warm start = founders-280 refit final + both sites at prior centres"; grep -v '^OV=\|^INIT=\|^MAXIT=\|^RUNDIR=\|^PROG=\|^export CODE=' $T
  grep '^export CODE=' $T | sed 's#code_cand7jr5"#code_cand7jr5fl"#; s#$# HOUFIN_FLOOR_N50=10#'
  grep '^PROG=' $T | sed 's#code_cand7jr5/#code_cand7jr5fl/#'
  echo "OV=\"$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_both.json\""; echo "INIT=\"$B/inits/init_both_KAJR_F280.npz\""; echo 'MAXIT="3000"'; echo 'RUNDIR="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_BOTH_F_gpu"'; } > $N
grep -E '^(export CODE|PROG|OV|INIT|MAXIT|RUNDIR)' $N | sed 's/HOUFIN_SMOOTH.*HOUFIN_FLOOR/ ... HOUFIN_FLOOR/' | cut -c1-220
TH=$Q/tasks_gpu/04_SCR_KAJR_F280_HO_gpu.task; OVH=$(grep '^OV=' $TH </dev/null | cut -d'"' -f2); OVH2=${OVH%_f280.json}_both.json
$PY $J/mk_both_tacc.py $OVH $OVH2 </dev/null
NH=$Q/tasks_gpu/04_SCR_KAJR_BOTH_HO_gpu.task
{ echo "# 12-15 both-free WITHHELD twin; INIT = both-free full-data optimum (matched start)"; grep -v '^OV=\|^INIT=\|^MAXIT=\|^RUNDIR=\|^PROG=\|^export CODE=' $TH
  grep '^export CODE=' $TH | sed 's#code_cand7jr5"#code_cand7jr5fl"#; s#$# HOUFIN_FLOOR_N50=10#'
  grep '^PROG=' $TH | sed 's#code_cand7jr5/#code_cand7jr5fl/#'
  echo "OV=\"$OVH2\""; echo 'INIT="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_BOTH_F_gpu/final_best_params.npz"'; echo 'MAXIT="3000"'; echo 'RUNDIR="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_BOTH_HO_gpu"'; } > $NH
grep -E '^(export CODE|PROG|OV|INIT|RUNDIR)' $NH | sed 's/HOUFIN_SMOOTH.*HOUFIN_FLOOR/ ... HOUFIN_FLOOR/' | cut -c1-220
