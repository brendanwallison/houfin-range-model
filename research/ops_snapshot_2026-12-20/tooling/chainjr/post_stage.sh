#!/bin/bash
# post_stage.sh (12-15, run LOCALLY in WSL after TACC maintenance): stage the native-shape and temporal-mixture arms.
# Copies code_cand7jr5fl -> code_cand7jr5_fls / _flm on TACC, applies the two patches, checks md5 vs the local trees,
# and writes PASSIVE task files (no job launched). Refuses if any target exists.
set -e
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
C=$SP/chainjr; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
for f in patch_natkshape.py patch_intromix.py patch_intromix_learn.py patch_intromix_end.py mk_both_tacc.py both_stage.sh; do cat $C/$f | $S "cat > $J/$f"; done
# 1. fresh trees: _fl locally must equal code_cand7jr5fl on TACC first
FL="src/model/age_forward.py src/model/age_priors.py src/model/age_fields.py research/exp/invasion_sandbox/laplace_fit_diag.py research/exp/invasion_sandbox/natal_lik.py"
L0=$(cd $SP/code_cand7jr5_fl && md5sum $FL | awk '{print $1}' | tr '\n' ' ')
R0=$($S "cd $B/code_cand7jr5fl && md5sum $FL </dev/null" | awk '{print $1}' | tr '\n' ' ')
[ "$L0" = "$R0" ] && echo "base fl MATCH" || { echo "base fl MISMATCH"; echo "$L0"; echo "$R0"; exit 1; }
$S "test ! -e $B/code_cand7jr5_fls && test ! -e $B/code_cand7jr5_flm4 && cp -rp $B/code_cand7jr5fl $B/code_cand7jr5_fls && cp -rp $B/code_cand7jr5fl $B/code_cand7jr5_flm4 && cd $B && python3 $J/patch_natkshape.py code_cand7jr5_fls && python3 $J/patch_intromix.py code_cand7jr5_flm4 && python3 $J/patch_intromix_learn.py code_cand7jr5_flm4 && python3 $J/patch_intromix_end.py code_cand7jr5_flm4 </dev/null"
for t in fls flm4; do
  L=$(cd $SP/code_cand7jr5_$t && md5sum $FL | awk '{print $1}' | tr '\n' ' ')
  R=$($S "cd $B/code_cand7jr5_$t && md5sum $FL </dev/null" | awk '{print $1}' | tr '\n' ' ')
  [ "$L" = "$R" ] && echo "$t MATCH" || { echo "$t MISMATCH"; exit 1; }
done
# 2. passive task files (base = corrected F / HO tasks; overlay unchanged; floor 10 x n50 as in the local identity runs)
$S bash -s <<'REM'
set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
T=$Q/tasks_gpu/04_SCR_KAJR_F_gpu.task; TH=$(ls $Q/tasks_gpu/04_SCR_KAJR_HO_gpu.task)
ls -la $SC/04_SCR_KAJR_F_gpu/final_best_params.npz
mk(){ # name tree envs initF src comment
  N=$Q/tasks_gpu/$1.task; test ! -e $N
  { echo "# $6"; grep -v '^INIT=\|^MAXIT=\|^RUNDIR=\|^PROG=\|^export CODE=' $5
    grep '^export CODE=' $5 | sed "s#code_cand7jr5\"#$2\"#; s#\$# HOUFIN_FLOOR_N50=10 $3#"
    grep '^PROG=' $5 | sed "s#code_cand7jr5/#$2/#"
    echo "INIT=\"$4\""; echo 'MAXIT="3000"'; echo "RUNDIR=\"$SC/$1\""; } > $N
  grep -q "^export CODE=.*$2\"" $N && grep -q "^PROG=.*$2/" $N || { echo "TREE SWAP FAILED $1"; rm -f $N; exit 1; }
  grep -E '^(export CODE|PROG|OV|INIT|RUNDIR)' $N | sed 's/HOUFIN_SMOOTH.*HOUFIN_FLOOR/ ... HOUFIN_FLOOR/' | cut -c1-240; }
FB=$SC/04_SCR_KAJR_F_gpu/final_best_params.npz
mk 04_SCR_KAJR_NSH_F_gpu code_cand7jr5_fls "HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1" $FB $T "12-15 native kernel shape arm (user): a_native = a + 0.1 z_age, z ~ N(0,1); warm start corrected F final"
mk 04_SCR_KAJR_NSH_HO_gpu code_cand7jr5_fls "HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1" $SC/04_SCR_KAJR_NSH_F_gpu/final_best_params.npz $TH "12-15 native shape WITHHELD twin; matched start"
mk 04_SCR_KAJR_MIX_F_gpu code_cand7jr5_flm4 "HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 HOUFIN_INTRO_MIX_START=1940 HOUFIN_INTRO_MIX_EPS=0.01 HOUFIN_INTRO_MIX_XLOC=1992 HOUFIN_INTRO_MIX_XSD=2" $FB $T "12-15 native->introduced temporal mixture (user): s(1940)=.01 fixed, learnable end year x~N(1992,2) at s=.99; warm start corrected F final"
mk 04_SCR_KAJR_MIX_HO_gpu code_cand7jr5_flm4 "HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 HOUFIN_INTRO_MIX_START=1940 HOUFIN_INTRO_MIX_EPS=0.01 HOUFIN_INTRO_MIX_XLOC=1992 HOUFIN_INTRO_MIX_XSD=2" $SC/04_SCR_KAJR_MIX_F_gpu/final_best_params.npz $TH "12-15 temporal mixture WITHHELD twin; matched start"
mk 04_SCR_KAJR_SD05_F_gpu code_cand7jr5fl "" $FB $T "12-15 route-effect SD fixed 0.5 (user: larger step than .8; offsets 4x as costly as at 1.0); corrected model; warm start corrected F final"
mk 04_SCR_KAJR_SD05_HO_gpu code_cand7jr5fl "" $SC/04_SCR_KAJR_SD05_F_gpu/final_best_params.npz $TH "12-15 route SD 0.5 WITHHELD twin; matched start"
for n in 04_SCR_KAJR_SD05_F_gpu 04_SCR_KAJR_SD05_HO_gpu; do f=$Q/tasks_gpu/$n.task; c=$(grep -c -- '--sigma0 1.0' $f); [ "$c" = 1 ] || { echo "SIGMA FLAG COUNT $c in $n"; rm -f $f; exit 1; }; sed -i 's/--sigma0 1\.0/--sigma0 0.5/' $f; grep -o -- '--fix_sigma --sigma0 [0-9.]*' $f; done
REM
# 3. both-free arm
$S "bash $J/both_stage.sh </dev/null"
echo POST_STAGE_DONE
