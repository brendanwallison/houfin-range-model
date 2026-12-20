cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
I=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim
bash terms_one.sh HERRC270 $I/HERRC270_zero_dw.npz HERRC270_zdw 20-31 12 > ../herr/terms_zdw.log 2>&1 &
bash terms_one.sh HERRC270 $I/HERRC270_zero_rel.npz HERRC270_zrel 8-11,13-19 11 > ../herr/terms_zrel.log 2>&1 &
wait; echo done
