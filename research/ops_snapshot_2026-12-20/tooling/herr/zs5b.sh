#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL; mkdir -p $R/K02VZS5H25
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VZS5H25_F_gpu/seg1/best_params.npz $R/K02VZS5H25/seg1.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1; t=vs_zs5kf1z
bash $D/intromix_run2.sh $t 17-20 4 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr HOUFIN_ZSMOOTH=5 HOUFIN_HERR_SCALE=0.5 IMX_INIT=$R/K02VZS5/seg2.npz IMX_OV=OV_KA_mv_FP_newprior_finkf1_local.json &
( while [ ! -s $X/rf_$t.json ]; do sleep 10; done; sleep 5; pkill -f -- "run_$t( |$)" ) &
FDN="manifold_factor[2]" FDH="1e-5,1e-4" bash $D/fd_one.sh HERRC270K02VZS5H25 $R/K02VZS5H25/seg1.npz fdZS5H25_0 21-25 5 &
FDN="manifold_factor[12]" FDH="1e-5,1e-4" bash $D/fd_one.sh HERRC270K02VZS5H25 $R/K02VZS5H25/seg1.npz fdZS5H25_2 26-31 6 &
wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='$X/'
T=json.load(open(X+'rf_vs_zs5kf1z.json'))['T']; print('zs5kf1 from ZS5 point',round(T['total'],1),'prior',round(T['prior'],1),'data',round(T['total']-T['prior'],1),'bbs',round(T['bbs'],1))
for i in (0,2): print('H25',{k:round(v['total']) for k,v in json.load(open(X+'rf_fdZS5H25_%d.json'%i)).get('fd',{}).items()})"
