#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
ls -la $R/04_SCR_KAJR_HERRC270S10_F_gpu $R/04_SCR_KAJR_HERRC270K02_F_gpu
export FDN="manifold_factor[2],manifold_factor[0],manifold_factor[12]" FDH="1e-5,1e-4"
bash $S/fixattr/fd_one.sh HERRC270S10 $(ls -v $R/04_SCR_KAJR_HERRC270S10_F_gpu/seg*.npz | tail -1) fdS10fin 8-11,13-20 12 &
bash $S/fixattr/fd_one.sh HERRC270K02 $(ls -v $R/04_SCR_KAJR_HERRC270K02_F_gpu/seg*.npz | tail -1) fdK02fin 21-31 11 &
wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
for t in ['fdS10fin','fdK02fin']:
  fd=json.load(open(X+'rf_'+t+'.json'))['fd']; print(t,{k:round(v['total']) for k,v in fd.items()})"
