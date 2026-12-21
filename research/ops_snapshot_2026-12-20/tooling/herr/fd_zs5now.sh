#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL; T=/scratch/07980/bwa386/houfin_cpuq/SCR
ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "ls -la --time-style=+%H:%M $T/04_SCR_KAJR_HERRC270K02VZS5_F_gpu/seg2/ $T/04_SCR_KAJR_HERRC270K02VZS5KF1_F_gpu/seg1/; tail -1 $T/04_SCR_KAJR_HERRC270K02VZS5_F_gpu/seg2/trace.jsonl | cut -c1-80; tail -1 $T/04_SCR_KAJR_HERRC270K02VZS5KF1_F_gpu/seg1/trace.jsonl | cut -c1-80"
mkdir -p $R/K02VZS5KF1
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:$T/04_SCR_KAJR_HERRC270K02VZS5_F_gpu/seg2/best_params.npz $R/K02VZS5/seg2_mid.npz
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:$T/04_SCR_KAJR_HERRC270K02VZS5KF1_F_gpu/seg1/best_params.npz $R/K02VZS5KF1/seg1_mid.npz
export FDN="manifold_factor[2],manifold_factor[0],manifold_factor[12]" FDH="1e-5,1e-4"
bash $S/fixattr/fd_one.sh HERRC270K02VZS5 $R/K02VZS5/seg2_mid.npz fdZS5mid2 8-11,13-20 12 &
bash $S/fixattr/fd_one.sh HERRC270K02VZS5KF1 $R/K02VZS5KF1/seg1_mid.npz fdZS5KF1mid 21-31 11 &
wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
for t in ['fdZS5mid2','fdZS5KF1mid']:
  fd=json.load(open(X+'rf_'+t+'.json'))['fd']; print(t,{k:round(v['total']) for k,v in fd.items()})"
