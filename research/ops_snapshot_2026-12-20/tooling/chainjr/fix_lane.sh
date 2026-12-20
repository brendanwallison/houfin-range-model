J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
ssh -o BatchMode=yes v330-009 'kill -9 1950485 1950502; sleep 2; kill -TERM 1950509; for i in $(seq 1 30); do kill -0 1950509 2>/dev/null || break; sleep 5; done; kill -0 1950509 2>/dev/null && echo STILL || echo exited' </dev/null
ls -la $SC/04_SCR_KAJR_FINMDW01_F_gpu/seg1/ | grep -E "best_params|result"
ls $J/locks | grep FINMDW01 && rmdir $J/locks/04_SCR_KAJR_FINMDW01_F_gpu 2>/dev/null; ls $J/locks | grep FINMDW01 || echo "lock cleared"
mv $J/failed_04_SCR_KAJR_FINFKX_HO_gpu $J/withdrawn/failed_FINFKX_HO_oom_1218 && echo "failed mark cleared"
echo "$(date +%F_%T) 3685198 v330-009 gpu0 MANUAL: stopped duplicate srun lane (step .0) that double-booked GPU0 with the batch chain lane; FINMDW01_F seg1 TERMed (resumes from best_params); FINFKX_HO OOM fails cleared" >> $J/roll.log
squeue -j 3685198 -s -o "%.18i %.12j %.12M"
