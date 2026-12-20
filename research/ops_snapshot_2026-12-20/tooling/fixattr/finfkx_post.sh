#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINFKX_F_gpu/seg2.npz
while [ ! -s $P ]; do sleep 60; done; sleep 30
bash $D/terms_one.sh FINFKX $P t_FINFKX_F 8-11 4; echo "terms rc $?"
