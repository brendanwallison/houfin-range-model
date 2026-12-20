B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; T=$B/runs/cpuq/tasks_gpu
for f in $T/04_SCR_KAJR_F_gpu.task $T/04_SCR_KAJR_HO_gpu.task $T/04_SCR_APC_JR_gpu.task $B/hmc/vi_task_jr.sh $B/hmc/smc_jr_run.sh; do
 echo "== $(basename $f): cand7jr $(grep -c code_cand7jr $f) cand5 $(grep -c 'code_cand5[/"]' $f) k0sw $(grep -c HOUFIN_BBL_K0=1 $f) k0file $(grep -c bbl_adult_marray_k0season $f) oldbbl $(grep -c 'bbl_adult_marray.npz' $f)"; done
grep -h '^INIT=\|^RUNDIR=\|^OV=' $T/04_SCR_KAJR_F_gpu.task $T/04_SCR_KAJR_HO_gpu.task $T/04_SCR_APC_JR_gpu.task
grep -o 'HOUFIN_NATAL_APC_SAVE=[^ ]*' $T/04_SCR_APC_JR_gpu.task | tail -1
ls -la $B/inits/bbl_adult_marray_k0season.npz $B/runs/jr/
