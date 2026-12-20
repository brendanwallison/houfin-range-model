#!/bin/bash
# 12-18: FIN route-SD arms' withheld twins rescored at predictive route SD 1.0 (as sd05_score.sh), vs the corrected twin and vs FIN's twin
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; PY=/home/breallis/houfin/venv/bin/python
R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL; H=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/heldout
X='HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1'
for A in FINSD01 FINSD05; do
  d=$R/04_SCR_KAJR_${A}_HO_gpu; while [ -z "$(ls $d/seg*.npz 2>/dev/null | grep -v pred10)" ]; do sleep 120; done
  while ! grep -q "${A}_HO_gpu.*DONE\|${A}_HO_gpu .*read" $R/loop.log 2>/dev/null; do sleep 120; done
  S=$(ls $d/seg*.npz | grep -v pred10 | sort -V | tail -1)
  $PY -c "
import numpy as np; z=dict(np.load('$S')); print('$A sigma', float(z['laplace_route_sigma'])); z['laplace_route_sigma']=np.asarray(1.0); np.savez('$d/pred10.npz',**z)"
  HO_OV=OV_KA_mv_HO_FP_newprior_fin_local.json HO_CORES=13-16 HO_THREADS=4 bash $D/hojob_arm.sh ${A}P10_HO_rc $d/pred10.npz code_cand7jr5_fin "$X"
  $PY $D/ho_cmp_wsl.py ${A}P10_HO_rc KAJR5_HO_fl > $H/cmp_${A}P10.md 2>&1; $PY $D/ho_cmp_wsl.py ${A}P10_HO_rc FIN_HO_rc > $H/cmp_${A}P10_vsFIN.md 2>&1
  sed -n 1,14p $H/cmp_${A}P10_vsFIN.md
done
