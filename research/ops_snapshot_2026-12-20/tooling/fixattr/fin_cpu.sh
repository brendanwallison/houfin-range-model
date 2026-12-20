D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
R=/mnt/e/Datasets/houfin/grid54/sandbox
bash $D/terms_one.sh FINID $R/ROLL/04_SCR_KAJR_NSHF_F_gpu/seg1.npz FINID 8-11 4 &
bash $D/terms_one.sh FIN $R/FIXATTR/init_fin_KAJR.npz FIN0 13-16 4 &
wait
bash $D/terms_one.sh FINDW $R/FIXATTR/init_fin_KAJR.npz FINDW0 8-11,13-16 8
