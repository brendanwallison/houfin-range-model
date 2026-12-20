#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_SD05_F_gpu/seg1.npz
export RF_SIGMA=0.5
bash $D/intromix_run2.sh t_SD05_F 17-24 8 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=$P IMX_CODE=code_cand7jr5_fl
