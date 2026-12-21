#!/bin/bash
# ho_auto.sh (12-17): every 10 min, for each *_HO_gpu task DONE in runs/jr/roll.log, score withheld BBS with the arm's own tree/switches/overlay
# (hojob_arm.sh), then block-bootstrap vs the corrected twin (KAJR5_HO_fl) -> SCREEN/heldout/cmp_<ARM>.md
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
E=/mnt/e/Datasets/houfin/grid54/sandbox; R=$E/ROLL; H=$E/SCREEN/heldout; S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
MIXE='HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 HOUFIN_INTRO_MIX_START=1940 HOUFIN_INTRO_MIX_EPS=0.01 HOUFIN_INTRO_MIX_XSD=2'
while true; do
  for t in $($S "grep -oE '04_SCR_KAJR_[A-Z0-9]+_HO_gpu DONE' /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log" </dev/null | awk '{print $1}' | sort -u); do
    a=${t#04_SCR_KAJR_}; a=${a%_HO_gpu}; L=${a}_HO_rc; [ -e $H/$L.npz ] || [ -e $H/$L.npz.skip ] && continue
    seg=$($S "ls -d /scratch/07980/bwa386/houfin_cpuq/SCR/$t/seg[0-9]* | grep -v log | sort -V | tail -1" </dev/null); [ -z "$seg" ] && continue
    P=$R/$t/$(basename $seg).npz; mkdir -p $R/$t
    [ -s $P ] || $S "cat $seg/best_params.npz" </dev/null > $P || continue
    case $a in
      AMP5) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_local_amp5.json; X='HOUFIN_FLOOR_N50=10';;
      AMP5C) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_local_amp5c.json; X='HOUFIN_FLOOR_N50=10';;
      AMP5L) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_local_amp5l.json; X='HOUFIN_FLOOR_N50=10';;
      MIX82) C=code_cand7jr5_flm4; O=OV_KA_mv_HO_FP_newprior_local.json; X="HOUFIN_FLOOR_N50=10 $MIXE HOUFIN_INTRO_MIX_XLOC=1982";;
      MIX) C=code_cand7jr5_flm4; O=OV_KA_mv_HO_FP_newprior_local.json; X="HOUFIN_FLOOR_N50=10 $MIXE HOUFIN_INTRO_MIX_XLOC=1992";;
      BOTH) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_both_local.json; X='HOUFIN_FLOOR_N50=10';;
      NSHF) C=code_cand7jr5_fls; O=OV_KA_mv_HO_FP_newprior_local_lfloor.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1';;
      SPL0) C=code_cand7jr5_fl; O=OV_KA_mv_HO_FP_newprior_local_spl0.json; X='HOUFIN_FLOOR_N50=10';;
      FIN|FINSD05|FINSD01) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1';;
      FINDW|FINDW05) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1';;
      FINDWNS|FINDWNS05) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1';;
      FINDWSB|FINDWSB05) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_findwsb_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1';;
      FINMDW01) C=code_cand7jr5_finm; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1';;
      FINAMP) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_finamp_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1';;
      FINKX|FINKXPIN) C=code_cand7jr5_finx; O=OV_KA_mv_HO_FP_newprior_finkx_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1';;
      FINFKX) C=code_cand7jr5_finx; O=OV_KA_mv_HO_FP_newprior_finkx_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_F_EXP=1';;
      FINEXP) C=code_cand7jr5_finx; O=OV_KA_mv_HO_FP_newprior_finkx_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_F_EXP=1 HOUFIN_EXP_POS=1';;
      BNS) C=code_cand7jr5_fls; O=OV_KA_mv_HO_FP_newprior_bns_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1';;
      FINNB) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_NO_BNATIVE=1';;
      FINON205) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_finon2_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1';;
      FINCAP05) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_fincap25_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1';;
      FDEP05) C=code_cand7jr5_finfd; O=OV_KA_mv_HO_FP_newprior_fdep_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_DEP_FIT=1';;
      HERR05|HERRPIN05|HERRREL05) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_k12.npz';;
      HERRS50|HERRS50REL|HERRS50LO) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.5 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_k12.npz';;
      HERRC270) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.5 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRC270S25) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.25 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRC270S10) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.1 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRC270SPL0) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_finspl0_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.5 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRC270SPL0K02) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_finspl0k02_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.5 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRC270K02VS0H10) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_finspl0k02_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.1 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRC270K02VS0H0) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_finspl0k02_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1';;
      4FNA|4FNB) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_finspl0k02_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1';;
      HERRC270K02VS0H25) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_finspl0k02_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.25 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRC270K02VS0K1) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_finkf1_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.5 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRC270K02) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_fink02_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.5 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_c270.npz';;
      HERRS25) C=code_cand7jr5_finherr; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_SCALE=0.25 HOUFIN_HERR_BASIS=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_k12.npz';;
      ON2NS05) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_finon2_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1';;
      CAPNS05) C=code_cand7jr5_fin; O=OV_KA_mv_HO_FP_newprior_fincap25_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1';;
      FINNP05) C=code_cand7jr5_finnp; O=OV_KA_mv_HO_FP_newprior_fin_local.json; X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NATIVE_PRIOR=1';;
      *) echo "$(date +%T) $t: no arm mapping (SD05 not comparable)"; touch $H/$L.npz.skip; continue;;
    esac
    [ -e $H/$L.npz.skip ] && continue
    echo "$(date +%T) scoring $t from $P"
    HO_OV=$O HO_CORES=25-31 HO_THREADS=7 bash $D/hojob_arm.sh $L $P $C "$X"
    /home/breallis/houfin/venv/bin/python $D/ho_cmp_wsl.py $L KAJR5_HO_fl > $H/cmp_$a.md 2>&1 && sed -n 1,13p $H/cmp_$a.md
  done
  sleep 600
done
