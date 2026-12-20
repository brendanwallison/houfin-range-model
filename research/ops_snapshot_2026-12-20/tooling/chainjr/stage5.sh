#!/bin/bash
# stage5.sh (12-14, run locally in WSL): restage the corrected chain for FIVE fixes + the Z11 prior (leaver_gm_ratio N(log 1.2, .5)).
# Keeps job 1's in-memory paths (RUNDIRs, F_BEST, MASS, task NAMES); swaps only code tree, switches and overlay. New files only;
# the 4-fix generated files are renamed *.4fix_1214; jr_env.sh / mk_jr.sh replaced via tmp + mv (new inode: job 1's open copy untouched).
set -e
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
C=$SP/chainjr; T5=$SP/code_cand7jr5_test; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
O=$B/refit1202/finch/scr/ov; Q=$B/runs/cpuq; TG=$Q/tasks_gpu; H=$B/hmc; JR=$B/runs/jr
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
FILES="src/model/age_forward.py src/model/age_priors.py research/exp/invasion_sandbox/laplace_fit_diag.py research/exp/invasion_sandbox/natal_lik.py research/exp/invasion_sandbox/bbl_prep.py"
OVS="OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr.json"
$S "test ! -e $B/code_cand7jr5 && test ! -e $O/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json && test ! -e $O/OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr.json && cp -rp $B/code_cand7jr $B/code_cand7jr5 && echo tree5 copied"
(cd $T5 && tar cf - src/model/age_forward.py src/model/age_priors.py) | $S "cd $B/code_cand7jr5 && tar xf - && echo fifth-fix files in"
for f in $OVS; do cat $C/ov2/$f | $S "cat > $O/$f"; done
for f in jr_env.sh mk_jr.sh; do cat $C/$f | $S "cat > $JR/$f.tmp5 && mv $JR/$f.tmp5 $JR/$f"; done
$S "for f in $TG/04_SCR_KAJR_F_gpu.task $TG/04_SCR_KAJR_HO_gpu.task $TG/04_SCR_APC_JR_gpu.task $H/vi_task_jr.sh $H/smc_jr_run.sh; do mv \$f \$f.4fix_1214; done; echo 4fix files set aside"
LOC=$( (cd $T5 && md5sum $FILES; cd $C/ov2 && md5sum $OVS; cd $C && md5sum jr_env.sh mk_jr.sh) | awk '{print $1}' | tr '\n' ' ')
REM=$($S "cd $B/code_cand7jr5 && md5sum $FILES; cd $O && md5sum $OVS; cd $JR && md5sum jr_env.sh mk_jr.sh" | awk '{print $1}' | tr '\n' ' ')
echo "local  $LOC"; echo "remote $REM"; [ "$LOC" = "$REM" ] && echo "MD5 ALL MATCH" || { echo "MD5 MISMATCH"; exit 1; }
$S "bash $JR/mk_jr.sh" > $C/mk_jr5_tacc.out 2>&1 && echo "mk_jr rc 0" || { echo "mk_jr FAILED"; tail -5 $C/mk_jr5_tacc.out; exit 1; }
$S "for f in $TG/04_SCR_KAJR_F_gpu.task $TG/04_SCR_KAJR_HO_gpu.task $TG/04_SCR_APC_JR_gpu.task $H/vi_task_jr.sh $H/smc_jr_run.sh; do echo \"\$(basename \$f): jr5 \$(grep -c code_cand7jr5 \$f) old7jr \$(grep -c 'code_cand7jr[\"/]' \$f) cand5 \$(grep -c 'code_cand5[/\"]' \$f) rescarry \$(grep -c HOUFIN_SPINUP_RES_CARRY=1 \$f) k0 \$(grep -c HOUFIN_BBL_K0=1 \$f) k0file \$(grep -c k0season \$f) ovjr \$(grep -c KA_mv_FP_jr.json \$f) ovold \$(grep -c 'KA_mv_FP.json' \$f)\"; done; grep -h '^INIT=\|^RUNDIR=\|^OV=' $TG/04_SCR_KAJR_F_gpu.task $TG/04_SCR_KAJR_HO_gpu.task $TG/04_SCR_APC_JR_gpu.task"
