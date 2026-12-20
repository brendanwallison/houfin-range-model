#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; E=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
bash $D/terms_one.sh FINKX $E/init_kx_KAJR.npz FINKX3 8-11,13-16 8 &
bash $D/terms_one.sh FINFKX $E/init_fkx_KAJR.npz FINFKX3 17-24 8 &
bash $D/terms_one.sh FINEXP $E/init_allx_KAJR.npz FINEXP3 25-31 7 &
wait
bash $D/terms_one.sh FINAMPX $E/init_fin2_KAJR.npz FINAMPX_id 8-11,13-16 8
