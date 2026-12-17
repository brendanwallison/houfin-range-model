#!/bin/bash
# c2move.sh (12-07, login node, nohup): when the CAND2 posterior's coordinator leg ends (time limit on its slot), restart it
# DIRECTLY on a new coordinator node, with remote workers on every other running claude slot that has >= 2 h left.
# Usage: c2move.sh NEWCNODE   (a node of a running claude_* job; e.g. v330-024 = claude_hmc_M2)
# Why direct: a queued coordinator task bounces between single-GPU gpuq workers (they ignore GPU locks; ledger 625).
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; H=$B/hmc; R1=$F/SMC_CAND2_r1
L=$F/c2one_switch.log; log() { echo "$(date '+%m-%d %T') move: $*" >> $L; }
NC=${1:?new coordinator node}
n0=$(grep -cE 'sampler exit|requeued .TERM' $F/c2one.log); log "armed: waiting for the current leg to end (sampler exits so far $n0); next coordinator $NC"
while [ $(grep -cE 'sampler exit|requeued .TERM' $F/c2one.log) -le $n0 ]; do
  [ -f $R1/smc_final.npz ] && { log "r1 finished; nothing to do"; exit 0; }
  sleep 30
done
tail -2 $F/c2one.log | sed 's/^/  /' >> $L
[ -f $R1/smc_final.npz ] && { log "r1 finished; nothing to do"; exit 0; }
[ -f $R1/PROD_FAILED ] && { log "PROD_FAILED; not restarting"; exit 2; }
sleep 20; rm -f $G/pending/a_00000_01_c2one.sh    # the leg's own requeue (would bounce)
# make sure no r1 rank survives anywhere
for h in $(squeue -u $USER -h -t R -o %N | sort -u); do ssh -o BatchMode=yes $h "bash $H/killdir.sh $R1 > /dev/null 2>&1; pkill -KILL -u \$USER -f '[c]2one_run.sh'" ; done
rm -f $R1/run.lock
NJ=$(squeue -u $USER -h -t R -w $NC -o %i | head -1); [ -n "$NJ" ] || { log "no running job on $NC; abort"; exit 2; }
# new coordinator node: drop its holder (c2one_run claims the node's GPUs itself)
ssh -o BatchMode=yes $NC "pkill -u \$USER -f '[h]older_c2.sh'"; sleep 3
for d in $G/mvlock_${NC}_*; do [ -d "$d" ] && grep -qE '^holder_c2|^c2one' $d/who 2>/dev/null && rm -rf $d; done
# remote roster: every other running claude_* slot with >= 2 h left (work* = 3 GPUs, else 1)
RW=""
while read -r jid name node left; do
  [ "$node" = "$NC" ] && continue
  s=$(echo $left | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }')
  [ "${s:-0}" -lt 7200 ] && { log "skip $node ($name, $left left)"; continue; }
  case $name in claude_work*) gp="0 1 2";; *) gp="0";; esac
  for g in $gp; do RW="$RW${RW:+,}$node:$g"; done
  ssh -o BatchMode=yes $node "pgrep -u \$USER -f '[h]older_c2.sh' > /dev/null || { for d in $G/mvlock_${node}_*; do grep -qE '^holder_c2|^c2one' \$d/who 2>/dev/null && rm -rf \$d; done; setsid nohup bash $H/holder_c2.sh > /dev/null 2>&1 < /dev/null & }"
done < <(squeue -u $USER -h -t R -o "%i %j %N %L" | grep ' claude_')
echo $NC > $F/c2_cnode; echo "$RW" > $F/c2_remote; log "c2_cnode $NC (job $NJ), c2_remote $RW"
sleep 30
ssh -o BatchMode=yes $NC "cd \$HOME; SLURM_JOB_ID=$NJ setsid nohup bash $H/c2one_run.sh > $F/c2one_direct.out 2>&1 < /dev/null &" && log "coordinator started on $NC (job $NJ)"
