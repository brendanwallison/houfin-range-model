D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; P=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_fin2_KAJR.npz
bash $D/terms_one.sh FIN $P FIN2 8-11 4 &
bash $D/terms_one.sh FINDW $P FINDW2 13-16 4 &
bash $D/terms_one.sh FINNB $P FINNB2 17-20 4 &
wait
