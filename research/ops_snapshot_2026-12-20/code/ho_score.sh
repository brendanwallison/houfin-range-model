#!/bin/bash
# ho_score.sh LABEL TASK OVERLAY CODE: block-robust held-out (11-15 scorer) of /scratch/.../MV/TASK (last segment) vs the reference
# held-out fit (REF, scored before in SETTLE_HO/out). Local CPU cores 8-15.
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
L=$1; T=$2; OV=$3; C=$4; D=/mnt/e/Datasets/houfin/tacc_mirror_1116/SETTLE_HO; mkdir -p $D/$L
S="timeout 60 ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"
last=$($S "ls -d /scratch/07980/bwa386/houfin_cpuq/MV/$T/seg*/ | sort -V | tail -1")
scp -q -o ControlPath=/home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu:${last}{best_params.npz,result.json} $D/$L/
cd /tmp
env TAKEOVER_CODE_ROOT=$C AGE_MODEL_CONFIG=$OV HOUFIN_AJ_MEMB_SAFE=1 SBX_DEVICE=cpu SBX_THREADS=8 SBX_CORES=8-15 \
  bash /mnt/c/Dev/houfin-range-model/.worktrees/route-variance/research/bin/local_takeover_run.sh \
  $SP/heldout_1115/heldout_blocks_rows.py $D/out $L=$D/$L/best_params.npz > $D/$L.log 2>&1
echo "$L rc $? : $(grep 'held-out total' $D/$L.log)"
/home/breallis/houfin/venv/bin/python -I $SP/heldout_blocks_compare.py $D/out REF $L
/home/breallis/houfin/venv/bin/python -c "import json; a=json.load(open('$D/REF/result.json')); b=json.load(open('$D/$L/result.json')); print('in-sample held-out fits: REF', round(a['objective'],2), 'it', a.get('iterations'), '|', '$L', round(b['objective'],2), 'it', b.get('iterations'), 'diff', round(b['objective']-a['objective'],2))"
