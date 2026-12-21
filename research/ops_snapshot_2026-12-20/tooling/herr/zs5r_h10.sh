#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
mkdir -p $R/K02VZS5R; scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VZS5R_F_gpu/seg1/best_params.npz $R/K02VZS5R/seg1.npz
FDN="manifold_factor[2],manifold_factor[0],manifold_factor[12]" FDH="1e-5,1e-4" bash $D/fd_one.sh HERRC270K02VZS5R $R/K02VZS5R/seg1.npz fdZS5Rs1 17-31 15 &
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1
t=vs_zs5h10
bash $D/intromix_run2.sh $t 8-11,13-16 8 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr HOUFIN_ZSMOOTH=5 HOUFIN_HERR_SCALE=0.1 IMX_INIT=$R/K02_hops/K02_hops_r3_seg2_215733_herrx5.npz IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json &
( while [ ! -s $X/rf_$t.json ]; do sleep 20; done; sleep 5; pkill -f -- "run_$t( |$)" ) &
wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='$X/'
T=json.load(open(X+'rf_vs_zs5h10.json'))['T']; print('zs5h10',round(T['total'],1),'prior',round(T['prior'],1),'data',round(T['total']-T['prior'],1),'oor',round(T['oor'],1))
fd=json.load(open(X+'rf_fdZS5Rs1.json'))['fd']; print('fdZS5Rs1',{k:round(v['total']) for k,v in fd.items()})"
