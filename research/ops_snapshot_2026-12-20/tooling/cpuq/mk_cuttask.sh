#!/bin/bash
# mk_cuttask.sh NAME INPUT_DIRNAME INIT : J200 FINAL3-structure task with quasi-extinction cutoff 2e-4 (code_diag), priority from NAME.
NAME=$1; IND=$2; INIT=$3
ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu "cd /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq && python3 - <<PY
import json
B='/work/07980/bwa386/ls6/houfin/research/takeover_claude'; IR='/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
c=json.load(open(B+'/overlays/FINAL2_J200NDF_Q.json')); c['input_dir']=IR+'$IND'; c['population_model']['quasi_extinction']={'enabled': True, 'c': 2e-4}; c['_cpuq_note']='$NAME'
p=B+'/overlays/cpuq/OV_$NAME.json'; json.dump(c,open(p,'w'),indent=1); cd=B+'/code_diag'
open('tasks/$NAME.task','w').write(f'export CODE=\"{cd}\"\nPROG=\"{cd}/research/exp/invasion_sandbox/laplace_fit_diag.py\"\nOV=\"{p}\"\nINIT=\"$INIT\"\nMAXIT=\"2500\"\nRUNDIR=\"/scratch/07980/bwa386/houfin_cpuq/ARM/$NAME\"\n')
print('queued $NAME')
PY"
