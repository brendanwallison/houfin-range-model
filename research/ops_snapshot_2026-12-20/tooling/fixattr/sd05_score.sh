#!/bin/bash
# 12-17: score the route-SD-0.5 withheld fit (row 1034) as fitted (SD .5) and at predictive SD 1.0 (refit vs width split)
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_SD05_HO_gpu; PY=/home/breallis/houfin/venv/bin/python
$PY -c "
import numpy as np; z=dict(np.load('$R/seg1.npz')); assert float(z['laplace_route_sigma'])==0.5
z['laplace_route_sigma']=np.asarray(1.0); np.savez('$R/seg1_pred10.npz',**z)"
H=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/heldout; rm -f $H/SD05_HO_rc.npz.skip
HO_CORES=8-11,13-16 HO_THREADS=8 bash $D/hojob_arm.sh SD05_HO_rc $R/seg1.npz code_cand7jr5_fl 'HOUFIN_FLOOR_N50=10' &
HO_CORES=25-31 HO_THREADS=7 bash $D/hojob_arm.sh SD05P10_HO_rc $R/seg1_pred10.npz code_cand7jr5_fl 'HOUFIN_FLOOR_N50=10' &
wait
touch $H/SD05_HO_rc.npz.skip   # keep ho_auto2 from rescoring
for L in SD05_HO_rc SD05P10_HO_rc; do $PY $D/ho_cmp_wsl.py $L KAJR5_HO_fl > $H/cmp_${L%_HO_rc}.md 2>&1; sed -n 1,20p $H/cmp_${L%_HO_rc}.md; done
$PY $D/ho_cmp_wsl.py SD05_HO_rc SD05P10_HO_rc > $H/cmp_SD05_vs_P10.md 2>&1; sed -n 1,20p $H/cmp_SD05_vs_P10.md
