#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
mkdir -p $R/K02VP01; scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VP01_F_gpu/seg3/best_params.npz $R/K02VP01/seg3.npz
FDN="manifold_factor[2],manifold_factor[0],manifold_factor[12]" FDH="1e-5,1e-4" bash $S/fixattr/fd_one.sh HERRC270K02VP01 $R/K02VP01/seg3.npz fdP01s3 8-11,13-31 23
/home/breallis/houfin/venv/bin/python -c "
import json; fd=json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/rf_fdP01s3.json'))['fd']; print('fdP01s3',{k:round(v['total']) for k,v in fd.items()})"
