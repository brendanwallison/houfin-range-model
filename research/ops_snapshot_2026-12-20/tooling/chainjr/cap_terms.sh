R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL; D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
f=$R/04_SCR_KAJR_FINCAP05_F_gpu/seg1.npz
for i in $(seq 1 120); do [ -s $f ] && break; sleep 60; done; sleep 30
[ -s $f ] || { echo timeout; exit 1; }
bash $D/terms_one.sh FINCAP05 $f t_FINCAP05_final 8-11,13-16 8
