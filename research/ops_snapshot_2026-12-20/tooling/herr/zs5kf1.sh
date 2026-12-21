#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
bash $S/herr/var_start6.sh &
FDN="manifold_factor[2],manifold_factor[0],manifold_factor[12]" FDH="1e-5,1e-4" bash $S/fixattr/fd_one.sh HERRC270K02VZS5KF1 /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/K02_hops/r3_seg2_215733.npz fdZS5KF1r3 17-31 15
wait
/home/breallis/houfin/venv/bin/python -c "
import json; fd=json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/rf_fdZS5KF1r3.json'))['fd']; print('fdZS5KF1r3',{k:round(v['total']) for k,v in fd.items()})"
