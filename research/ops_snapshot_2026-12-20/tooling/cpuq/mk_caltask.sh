#!/bin/bash
# mk_caltask.sh NAME INPUT_DIRNAME INIT_TACC_PATH [CAL 0|1] : write overlay (FINAL2_J200NDF_Q, input_dir swapped, +calendar_term if CAL=1) and a
# CPU-pool task on code_diag (gpu_keeper moves it to the A100s). Runs locally, writes on TACC.
NAME=$1; IND=$2; INIT=$3; CAL=${4:-1}
ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu "cd /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq && python3 - <<PY
import json
B='/work/07980/bwa386/ls6/houfin/research/takeover_claude'; IR='/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/'
c=json.load(open(B+'/overlays/FINAL2_J200NDF_Q.json')); assert c['input_dir']==IR+'J200_established1951_vlFA_nativeMX'
c['input_dir']=IR+'$IND'
if $CAL: c['population_model']['calendar_term']={'enabled': True, 'knots': [1902, 1933, 1964, 1994, 2025], 'rw_sd': 0.5}
c['_cpuq_note']='orchestrator: $NAME (input $IND, calendar term $CAL)'
p=B+'/overlays/cpuq/OV_$NAME.json'; json.dump(c,open(p,'w'),indent=1)
cd=B+'/code_diag'
open('tasks/$NAME.task','w').write(f'export CODE=\"{cd}\"\nPROG=\"{cd}/research/exp/invasion_sandbox/laplace_fit_diag.py\"\nOV=\"{p}\"\nINIT=\"$INIT\"\nMAXIT=\"2500\"\nRUNDIR=\"/scratch/07980/bwa386/houfin_cpuq/DCM/$NAME\"\n')
print('queued $NAME')
PY"
