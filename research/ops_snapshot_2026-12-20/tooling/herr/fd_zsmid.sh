#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
for v in ZS5 ZS11; do mkdir -p $R/K02V$v; scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02V${v}_F_gpu/seg1/best_params.npz $R/K02V$v/seg1_mid.npz; done
export FDN="manifold_factor[2],manifold_factor[0],manifold_factor[12]" FDH="1e-5,1e-4"
bash $S/fixattr/fd_one.sh HERRC270K02VZS5 $R/K02VZS5/seg1_mid.npz fdZS5mid 8-11,13-20 12 &
bash $S/fixattr/fd_one.sh HERRC270K02VZS11 $R/K02VZS11/seg1_mid.npz fdZS11mid 21-31 11 &
wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
for t in ['fdZS5mid','fdZS11mid']:
  fd=json.load(open(X+'rf_'+t+'.json'))['fd']; print(t,{k:round(v['total']) for k,v in fd.items()})"
