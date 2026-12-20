D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/scr3; export NREP=0
P=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz
bash $D/terms_one.sh CORRL $P t_CORRL 25-28 4 & bash $D/terms_one.sh NSHL $R/NSH_F.npz t_NSHL 29-31 3 & wait
