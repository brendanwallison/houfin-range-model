#!/bin/bash
# 12-16 patch_pars2 checks: terms at the corrected MAP on code_cand7jr5_flp; identity (all off) + each switch alone. LOCAL CPU only.
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
R="bash $D/intromix_run2.sh"; X="IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=terms IMX_CODE=code_cand7jr5_flp"
$R p2_ident 8-11,13-16 8 $X &
sleep 10; $R p2_nodepcap 17-24 8 $X HOUFIN_NO_DEPCAP=1 &
sleep 10; $R p2_noageprior 25-31 7 $X HOUFIN_NO_AGEPRIOR=1 &
wait
$R p2_rhone 8-11,13-16 8 $X HOUFIN_RH_ONE=1 &
sleep 10; $R p2_nowsev 17-24 8 $X HOUFIN_NO_WSEV=1 &
sleep 10; $R p2_dropdead 25-31 7 $X HOUFIN_DROP_DEAD=1 &
wait
echo ALLDONE
