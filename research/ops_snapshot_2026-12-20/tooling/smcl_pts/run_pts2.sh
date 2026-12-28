#!/bin/bash
# run_pts.sh (12-27, ledger 1309): standard readout + table for sampler particles of the stage-17 checkpoint, three lanes on local cores 8-31.
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; F=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
ST=${ST:-/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/smc/smc_state_s17.npz}; TAG=${TAG:-s17}; TPL=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_4FNC_F_gpu/seg2.npz
O=/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/pts; mkdir -p $O; PY=/home/breallis/houfin/venv/bin/python
ROWS=$($PY -c "
import numpy as np; z=np.load('$ST'); a=z['x'][:,3]; low=[int(i) for i in np.argsort(a)[:3]]
r=list(range(0,128,4)); r+= [i for i in low if i not in r]; print(' '.join(map(str,r)))")
echo "rows $ROWS" > $O/rows_$TAG.txt
lane(){ local co=$1; shift; for r in "$@"; do t=pt_${TAG}_p$(printf %03d $r)
  [ -e $F/ro_$t.npz ] || RF_X0=$ST:$r bash $D/ro_one.sh 4FNC $TPL $t $co 8 >> $O/run_$TAG.log 2>&1
  [ -e $F/ro_$t.npz ] && $PY -I $D/ro_table.py $F/ro_$t.npz $F/ro_ro_CORR.npz $O/$t.md "particle $r $TAG" >> $O/run_$TAG.log 2>&1
  echo "$(date +%T) $t done" >> $O/run_$TAG.log; done; }
set -- $ROWS; A=(); B=(); C=(); i=0
for r in "$@"; do case $((i%3)) in 0) A+=($r);; 1) B+=($r);; 2) C+=($r);; esac; i=$((i+1)); done
lane 8-11,13-16 ${A[@]} & lane 17-24 ${B[@]} & lane 25-31 ${C[@]} & wait
echo "$(date +%T) ALL DONE" >> $O/run_$TAG.log
