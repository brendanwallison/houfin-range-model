B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
cd $B && tar xzf finnp.tgz && rm finnp.tgz && md5sum code_cand7jr5_finnp/src/model/age_priors.py inits/init_np05_KAJR.npz | cut -c1-8
for A in F HO; do
  t=$Q/tasks_gpu/04_SCR_KAJR_FINSD05_${A}_gpu.task; o=$J/staged/04_SCR_KAJR_FINNP05_${A}_gpu.task
  { echo "# 12-18 FINNP05 (user 12-18): native-lineage disease term restated as the severity field's PRIOR CENTRE (w_eff = w_dev + b_native c; no separate term), tree code_cand7jr5_finnp HOUFIN_NATIVE_PRIOR=1, on FINSD05 (route SD .5). F start = FINSD05 optimum with mu_sev + b a (matched; start +10.2)."; cat $t; } \
   | sed -e "s#code_cand7jr5_fin\b#code_cand7jr5_finnp#g" -e "s#04_SCR_KAJR_FINSD05_${A}_gpu#04_SCR_KAJR_FINNP05_${A}_gpu#g" -e "/^export CODE=/ s#\$# HOUFIN_NATIVE_PRIOR=1#" > $o
  [ $A = F ] && sed -i "s#^INIT=.*#INIT=\"$B/inits/init_np05_KAJR.npz\"#" $o
  [ $A = HO ] && sed -i "s#^INIT=.*#INIT=\"/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINNP05_F_gpu/final_best_params.npz\"#" $o
  grep -oE "code_cand7jr5_[a-z0-9]+|HOUFIN_NATIVE_PRIOR=1|sigma0 [0-9.]+|^INIT=.*|^RUNDIR=.*" $o | sort -u | tr '\n' ' '; echo
done
