#!/bin/bash
# stage_jr.sh (12-14, run LOCALLY in WSL): stage the corrected-model (JR) tree, data file and chain scripts on TACC. New files only;
# no job is submitted or held. Then runs mk_jr.sh there and checks every md5.
set -e
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
C=$SP/chainjr; T=$SP/code_cand7jr_test; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
FILES="src/model/age_forward.py src/model/age_priors.py research/exp/invasion_sandbox/laplace_fit_diag.py research/exp/invasion_sandbox/natal_lik.py research/exp/invasion_sandbox/bbl_prep.py"
NPZ=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz
$S "test ! -e $B/code_cand7jr && test ! -e $B/inits/bbl_adult_marray_k0season.npz && test ! -e $B/runs/jr && cp -rp $B/code_cand7 $B/code_cand7jr && mkdir -p $B/runs/jr $B/inits/smcjr && echo tree copied"
(cd $T && tar cf - $FILES) | $S "cd $B/code_cand7jr && tar xf - && echo patched files in"
cat $NPZ | $S "cat > $B/inits/bbl_adult_marray_k0season.npz"
for f in jr_env.sh mk_jr.sh jr_job1.slurm jr_job2.slurm; do cat $C/$f | $S "cat > $B/runs/jr/$f"; done
LOC=$( (cd $T && md5sum $FILES; md5sum $NPZ | sed "s|$NPZ|inits|"; cd $C && md5sum jr_env.sh mk_jr.sh jr_job1.slurm jr_job2.slurm) | awk '{print $1}' | tr '\n' ' ')
REM=$($S "cd $B/code_cand7jr && md5sum $FILES; md5sum $B/inits/bbl_adult_marray_k0season.npz; cd $B/runs/jr && md5sum jr_env.sh mk_jr.sh jr_job1.slurm jr_job2.slurm" | awk '{print $1}' | tr '\n' ' ')
echo "local  $LOC"; echo "remote $REM"; [ "$LOC" = "$REM" ] && echo "MD5 ALL MATCH" || { echo "MD5 MISMATCH"; exit 1; }
$S "bash $B/runs/jr/mk_jr.sh" > $C/mk_jr_tacc.out 2>&1; echo "mk_jr rc $?"; grep -c REFUSE $C/mk_jr_tacc.out || true
