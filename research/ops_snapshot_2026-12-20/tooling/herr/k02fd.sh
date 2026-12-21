#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
FDN="manifold_factor[2],manifold_factor[0],manifold_factor[12]" FDH="1e-5,1e-4,1e-3,1e-2" bash $D/fd_one.sh HERRC270SPL0K02 /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270SPL0K02_F_gpu/seg2.npz K02FD 13-20 8
ls -la $X | grep -i K02FD; cat $X/rf_t_K02FD.json 2>/dev/null | head -c 3000
