B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
for c in code_cand7jr5fl code_cand7jr5_fl; do echo "$c $(grep -c "'--perturb'" $B/$c/research/exp/invasion_sandbox/laplace_fit_diag.py)"; done
grep -h "^PROG\|^CODE" $B/runs/cpuq/tasks_gpu/04_SCR_KAJR_AMP5_F_gpu.task | cut -c1-200
