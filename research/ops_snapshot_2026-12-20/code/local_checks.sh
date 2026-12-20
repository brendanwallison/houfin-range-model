#!/bin/bash
# leave_prior checks at mode A (CPU): off = 207879.0119486829 exactly; on = + prior only, finite gradients
P=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/code_prior
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/code_settle
O=/mnt/e/Datasets/houfin/tacc_mirror_1116/PRIOR_local
run() { NL_CODE=$P NL_OV=$P/ov/OV_prior_$1.json NL_CORES=$2 NL_MEM=30G NL_SCAN=depf_q_juv_c NL_SCAN_VALUES=.30 NL_SCAN_GRAD=$3 \
        NL_INIT=/mnt/e/Datasets/houfin/tacc_mirror_1116/HMC_A/modeA_best_params.npz NL_OUTDIR=$O/$1 bash $S/nan_settle.sh > /dev/null 2>&1; }
run off 8-15 0 & run on 16-23 1 & wait
for a in off on; do echo "== $a"; grep -E '"stage": "scan' $O/$a/run.log | /home/breallis/houfin/venv/bin/python -c "
import sys,json
for l in sys.stdin:
    d=json.loads(l)
    if d['stage']=='scan_base': print('base objective %.10f'%d['objective'])
    elif d['stage']=='scan': print('dep .30 objective %.3f'%d['terms']['_objective'])
    elif d['stage']=='scan_grad': print('grad', d['at'], 'nonfinite', d['n_nonfinite'])
"; grep -E "Traceback|Error:" $O/$a/run.log | tail -2; done
