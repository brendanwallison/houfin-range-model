D=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AMP5_F_gpu/seg2; grep -E '"(objective|gradient_max|gradient_l2|iterations|f_evals|message|start_objective)"' $D/result.json; ls $D; tail -3 $D/trace.jsonl | cut -c1-300
grep -E '"(message|gradient_max)"' /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_NOAGEP_F_gpu/seg1/result.json /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_NODEPCAP_F_gpu/seg1/result.json
grep -n "ftol\|gtol\|factr\|pgtol" /work/07980/bwa386/ls6/houfin/research/takeover_claude/code_cand7jr5fl/research/exp/invasion_sandbox/laplace_fit_diag.py | head
