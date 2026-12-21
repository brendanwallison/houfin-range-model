VR=/scratch/07980/bwa386/houfin_vi
grep -n "pws9\|SMC_CAL\|cal_s\|def _calib\|cal_n\|n_probe\|CAL_" /work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc/*.py | grep -v vi_prep_mass_herr | head -20
grep -c . $VR/runs/h_HERRS50REL_prep_s0/run.log; grep -v vi_prep_fd_cols $VR/runs/h_HERRS50REL_prep_s0/run.log | tail -8 | cut -c1-250
cat $VR/runs/h_HERRS50REL_prep_s0/smc_trace.jsonl | cut -c1-400
