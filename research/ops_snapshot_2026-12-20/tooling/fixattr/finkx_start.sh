#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
I=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_fin2_KAJR.npz
bash $D/terms_one.sh FINAMP $I FINAMP2 8-11,13-16 8 &
bash $D/terms_one.sh FINKX $I FINKX2 17-24 8 &
wait
