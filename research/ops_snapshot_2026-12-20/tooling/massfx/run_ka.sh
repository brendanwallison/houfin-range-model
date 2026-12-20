#!/bin/bash
# item 0 (ledger 686): identity (start) + end-anchored joint fields, seeds 1-2, logged recipe (nidesk_post.sh joint step)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; J=$SP/noinv/joint
EAD=/mnt/e/Datasets/houfin/grid54/sandbox/EARLY_ANCHOR; LG=/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/ka_logs; mkdir -p $LG
RR=/work/07980/bwa386/ls6/houfin/research/field54/runs/field54_prod_v2_nib_nicom_seed
source $SP/early_anchor/env.sh; cd $CODE
ARGS="--ws 1e-4 --lam_e 1e-2 --wc 0 --ridge r --anneal 500 --threads 4"
taskset -c 13-16 nice -n 5 python $J/zjoint.py --root ${RR}1 $ARGS --knot_anchor start --tag ident_start_1208 > $LG/ident_start_seed1.log 2>&1 & p0=$!
taskset -c 17-20 nice -n 5 python $J/zjoint.py --root ${RR}1 $ARGS --knot_anchor end --tag full_jfa_ka --export $EAD/joint_nib_nicomjfa_ka_seed1 > $LG/ka_seed1.log 2>&1 & p1=$!
taskset -c 21-24 nice -n 5 python $J/zjoint.py --root ${RR}2 $ARGS --knot_anchor end --tag full_jfa_ka --export $EAD/joint_nib_nicomjfa_ka_seed2 > $LG/ka_seed2.log 2>&1 & p2=$!
wait $p0; r0=$?; wait $p1; r1=$?; wait $p2; r2=$?
echo "rc ident $r0 seed1 $r1 seed2 $r2"
