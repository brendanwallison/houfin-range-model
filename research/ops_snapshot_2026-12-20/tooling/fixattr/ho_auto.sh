#!/bin/bash
# ho_auto.sh (12-17): every 10 min, for each *_HO_gpu task DONE in runs/jr/roll.log, score withheld BBS with the arm's own tree/switches/overlay
# (hojob_arm.sh), then block-bootstrap vs the corrected twin (KAJR5_HO_fl) -> SCREEN/heldout/cmp_<ARM>.md
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
E=/mnt/e/Datasets/houfin/grid54/sandbox; R=$E/ROLL; H=$E/SCREEN/heldout; S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
MIXE='HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 HOUFIN_INTRO_MIX_START=1940 HOUFIN_INTRO_MIX_EPS=0.01 HOUFIN_INTRO_MIX_XSD=2'
while true; do
  for t in $($S "grep -oE '04_SCR_KAJR_[A-Z0-9]+_HO_gpu DONE' /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log" </dev/null | awk '{print $1}' | sort -u); do
    a=${t#04_SCR_KAJR_}; a=${a%_HO_gpu}; L=${a}_HO_rc; [ -e $H/$L.npz ] && continue
    seg=$($S "ls -d /scratch/07980/bwa386/houfin_cpuq/SCR/$t/seg[0-9]* | grep -v log | sort -V | tail -1" </dev/null); [ -z "$seg" ] && continue
    P=$R/$t/$(basename $seg).npz; mkdir -p $R/$t
    [ -s $P ] || $S "cat $seg/best_params.npz" </dev/null > $P || continue
    case $a in
      AMP5) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_local_amp5.json; X='HOUFIN_FLOOR_N50=10';;
      AMP5C) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_local_amp5c.json; X='HOUFIN_FLOOR_N50=10';;
      MIX82) C=code_cand7jr5_flm4; O=OV_KA_mv_HO_FP_newprior_local.json; X="HOUFIN_FLOOR_N50=10 $MIXE HOUFIN_INTRO_MIX_XLOC=1982";;
      MIX) C=code_cand7jr5_flm4; O=OV_KA_mv_HO_FP_newprior_local.json; X="HOUFIN_FLOOR_N50=10 $MIXE HOUFIN_INTRO_MIX_XLOC=1992";;
      BOTH) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_both_local.json; X='HOUFIN_FLOOR_N50=10';;
      NSHF) C=code_cand7jr5_fls; O=OV_KA_mv_HO_FP_newprior_local_lfloor.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1';;
      SPL0) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_local_spl0.json; X='HOUFIN_FLOOR_N50=10';;
      *) echo "$(date +%T) $t: no arm mapping (SD05 not comparable)"; touch $H/$L.npz.skip; continue;;
    esac
    [ -e $H/$L.npz.skip ] && continue
    echo "$(date +%T) scoring $t from $P"
    HO_OV=$O HO_CORES=25-31 HO_THREADS=7 bash $D/hojob_arm.sh $L $P $C "$X"
    /home/breallis/houfin/venv/bin/python $D/ho_cmp_wsl.py $L KAJR5_HO_fl > $H/cmp_$a.md 2>&1 && sed -n 1,13p $H/cmp_$a.md
  done
  sleep 600
done
