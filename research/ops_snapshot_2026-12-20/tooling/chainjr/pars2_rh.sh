#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
/home/breallis/houfin/venv/bin/python /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/chainjr/mk_rhinit.py || exit 1
R="bash $D/intromix_run2.sh"; X="IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=terms IMX_CODE=code_cand7jr5_flp HOUFIN_RH_ONE=1"
$R p2_rhone_qbbl 17-24 8 $X IMX_INIT=$O/init_p2_rhone_bbl.npz &
sleep 10; $R p2_rhone_qnatal 25-31 7 $X IMX_INIT=$O/init_p2_rhone_natal.npz &
wait; echo RHDONE
