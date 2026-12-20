B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov; PY=/work/07980/bwa386/ls6/houfin/venv/bin/python
cd $B; rm -rf code_cand7jr5fl; cp -r code_cand7jr5 code_cand7jr5fl </dev/null; find code_cand7jr5fl -name __pycache__ -prune -exec rm -rf {} + </dev/null
$PY $J/patch_floor.py $B/code_cand7jr5fl </dev/null; md5sum code_cand7jr5/src/model/age_fields.py code_cand7jr5fl/src/model/age_fields.py code_cand7jr5fl/src/model/age_priors.py </dev/null
$PY $J/mk_alfree.py $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_alfree.json /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/final_best_params.npz $B/inits/init_alfree_KAJR_F.npz </dev/null
T=$Q/tasks_gpu/04_SCR_KAJR_F_gpu.task; N=$Q/tasks_gpu/04_SCR_KAJR_ALF_F_gpu.task
{ echo "# 12-14 free-Allee arm (user): n50_raw free with prior N(-3.756 pinned, 0.2); capacity floor = 10 x n50 (HOUFIN_FLOOR_N50=10, code_cand7jr5fl = code_cand7jr5 + patch_floor1214); warm start = corrected F final + n50_raw"; grep -v '^OV=\|^INIT=\|^MAXIT=\|^RUNDIR=\|^PROG=\|^export CODE=' $T
  grep '^export CODE=' $T | sed 's#code_cand7jr5"#code_cand7jr5fl"#; s#$# HOUFIN_FLOOR_N50=10#'
  grep '^PROG=' $T | sed 's#code_cand7jr5/#code_cand7jr5fl/#'
  echo "OV=\"$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_alfree.json\""; echo "INIT=\"$B/inits/init_alfree_KAJR_F.npz\""; echo 'MAXIT="3000"'; echo 'RUNDIR="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_ALF_F_gpu"'; } > $N
grep -E '^(export CODE|PROG|OV|INIT|MAXIT|RUNDIR)' $N | sed 's/HOUFIN_SMOOTH.*HOUFIN_FLOOR/ ... HOUFIN_FLOOR/' | cut -c1-220
sed -e 's/_1\b/_2/g; s/GPU1/GPU2/g; s/GPU 1/GPU 2/g; s/CUDA_VISIBLE_DEVICES=1/CUDA_VISIBLE_DEVICES=2/; s/AL2/ALF/g; s/al2/alf/g; s/doubled-Allee refit/free-Allee refit/; s/doubled Allee n50 + floor/free Allee, prior sd .2, floor 10 x n50/' $J/al2_node.sh > $J/alf_node.sh; cat $J/alf_node.sh
