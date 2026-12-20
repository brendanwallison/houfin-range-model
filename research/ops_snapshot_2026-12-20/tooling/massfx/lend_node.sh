#!/bin/bash
# lend_node.sh NODE (login node): take NODE's GPU from the SMC for the mode refits. Marks NODE lent (c2move5 will not use it), stops the SMC
# rank and its GPU holder there (pws10 redistributes the lost rank's particles), starts lent_chain.sh on NODE under the slot's job id.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; F=$B/runs/final; G=$B/runs/gpuq; H=$B/hmc; N=${1:?node}
L=$F/c2one_switch.log; log() { echo "$(date '+%m-%d %T') lend: $*" >> $L; }
J=$(squeue -u $USER -h -t R -w $N -o %i | head -1); [ -n "$J" ] || { echo "no running job on $N"; exit 2; }
grep -qx "$N" $F/lent_nodes 2>/dev/null || echo "$N" >> $F/lent_nodes
[ "$(cat $F/c2_cnode)" = "$N" ] && { echo "$N is the SMC coordinator; refusing"; exit 3; }
ssh -n -o BatchMode=yes $N "pkill -u \$USER -f '[h]older_c2.sh'; pkill -KILL -u \$USER -f '[l]aplace_fit_smc_pws'"
for d in $G/mvlock_${N}_*; do [ -d "$d" ] && grep -qE '^holder_c2|^c2one' $d/who 2>/dev/null && rm -rf $d; done
sleep 5
ssh -n -o BatchMode=yes $N "cd \$HOME; SLURM_JOB_ID=$J setsid nohup bash $F/lent_chain.sh > $F/lent_chain_${N}.out 2>&1 < /dev/null &"
log "$N (job $J) lent to the mode refits; SMC rank stopped there; lent_chain started"; echo "lent $N job $J"
