#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/K02VZS5/seg2.npz
export FDH="1e-5,1e-4"
FDN="manifold_factor[2]" bash $S/fixattr/fd_one.sh HERRC270K02VZS5 $P fdZS5end_0 8-11 4 &
FDN="manifold_factor[12]" bash $S/fixattr/fd_one.sh HERRC270K02VZS5 $P fdZS5end_2 13-16 4 &
wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
for i in (0,2): print('fdZS5end',{k:round(v['total']) for k,v in json.load(open(X+'rf_fdZS5end_%d.json'%i)).get('fd',{}).items()})"
