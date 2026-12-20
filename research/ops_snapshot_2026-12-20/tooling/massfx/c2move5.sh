#!/bin/bash
# c2move5.sh (12-08 late = c2move4 + LENT GPUs: the coordinator is chosen at the leg end among running claude_* slots NOT listed in
#   runs/final/lent_nodes (GPU lent to the mode refits), most time left first; lent nodes never join the roster; if no slot is free it waits.)
# c2move4.sh (12-08 = c2move3.sh triggered by the end of the current leg, not a stage count;, login node, nohup): at a chosen STAGE BOUNDARY restart the CAND2 posterior (SMC_CAND2_r1) with the pws10 sampler
# (c2one_run2.sh: lost workers' particles are split across rank 0 + live workers instead of recomputed serially on rank 0) and a
# roster built AT THAT MOMENT from every running claude_* slot with >= 1.5 h left (claude_work* = 3 GPUs, others 1).
# Usage: c2move5.sh   (no argument: coordinator chosen at the leg end)
# Lessons built in: wrapper KILLed before samplers (no requeue); pending c2one tasks deleted repeatedly for 3 min (12-08 race, ledger
# 656); coordinator started directly (queued tasks bounce, ledger 625).
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; H=$B/hmc; R1=$F/SMC_CAND2_r1
L=$F/c2one_switch.log; log() { echo "$(date '+%m-%d %T') move5: $*" >> $L; }
LENT=$F/lent_nodes; lent() { [ -f $LENT ] && grep -qx "$1" $LENT; }
OC=$(cat $F/c2_cnode)
n0=$(grep -cE 'sampler exit|requeued .TERM' $F/c2one.log)
log "armed (leg-end trigger): when the current leg ends, restart with pws10 on the best non-lent slot; roster built then (lent: $(cat $LENT 2>/dev/null | tr '
' ' '))"
while [ $(grep -cE 'sampler exit|requeued .TERM' $F/c2one.log) -le $n0 ]; do
  [ -f $R1/smc_final.npz ] && { log "r1 finished; nothing to do"; exit 0; }
  [ -f $R1/PROD_FAILED ] && { log "PROD_FAILED; abort"; exit 2; }
  sleep 30
done
tail -2 $F/c2one.log | sed 's/^/  /' >> $L
sleep 20
log "leg ended; restarting"
pick() { squeue -u $USER -h -t R -o "%N %i %L %j" | grep ' claude_' | while read -r n i l j; do lent $n && continue
    s=$(echo $l | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }')
    [ "${s:-0}" -ge 5400 ] && echo "$s $n $i"; done | sort -rn | head -1; }
read -r _s NC NJ < <(pick)
while [ -z "$NC" ]; do log "no non-lent slot with >= 1.5 h; waiting"; sleep 120; read -r _s NC NJ < <(pick); done
ssh -n -o BatchMode=yes $OC "pkill -KILL -u \$USER -f '[c]2one_run'; pkill -u \$USER -f '[n]vidia-smi --query-gpu=timestamp'"
for h in $(squeue -u $USER -h -t R -o %N | sort -u); do
  ssh -n -o BatchMode=yes $h "pkill -KILL -u \$USER -f '[a]_00000_01_c2one'; bash $H/killdir2.sh $R1 > /dev/null 2>&1; pkill -KILL -u \$USER -f '[l]aplace_fit_smc_pws'"
done
log "old leg stopped"
rm -f $R1/run.lock $G/pending/a_00000_01_c2one*.sh
for d in $G/mvlock_*; do [ -d "$d" ] && grep -qE '^c2one' $d/who 2>/dev/null && rm -rf $d; done
ssh -n -o BatchMode=yes $NC "pkill -u \$USER -f '[h]older_c2.sh'"; sleep 3
for d in $G/mvlock_${NC}_*; do [ -d "$d" ] && grep -qE '^holder_c2|^c2one' $d/who 2>/dev/null && rm -rf $d; done
RJ=" $(squeue -u $USER -h -t R -o %i | tr '
' ' ') "   # 12-09: set aside locks whose owning job is not running (stale VI lock stalled O 3.7 h)
for d in $G/mvlock_${NC}_*; do [ -d "$d" ] || continue; j=$(awk '{print $2}' $d/who 2>/dev/null)
  case "$RJ" in *" $j "*) ;; *) mv $d $G/stale_$(basename $d)_$(date +%m%d%H%M); log "stale lock $(basename $d) ($(cat $G/stale_$(basename $d)_* 2>/dev/null | head -1)) set aside";; esac; done
RW=""
while read -r jid name node left; do
  [ "$node" = "$NC" ] && continue
  lent $node && { log "skip lent $node"; continue; }
  s=$(echo $left | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }')
  [ "${s:-0}" -lt 5400 ] && { log "skip $node ($name, $left left)"; continue; }
  case $name in claude_work*) gp="0 1 2";; *) gp="0";; esac
  for g in $gp; do RW="$RW${RW:+,}$node:$g"; done
  ssh -n -o BatchMode=yes $node "pgrep -u \$USER -f '[h]older_c2.sh' > /dev/null || { for d in $G/mvlock_${node}_*; do grep -qE '^holder_c2|^c2one' \$d/who 2>/dev/null && rm -rf \$d; done; setsid nohup bash $H/holder_c2.sh > /dev/null 2>&1 < /dev/null & }"
done < <(squeue -u $USER -h -t R -o "%i %j %N %L" | grep ' claude_')
echo $NC > $F/c2_cnode; echo "$RW" > $F/c2_remote; log "c2_cnode $NC (job $NJ), c2_remote ${RW:-none}"
sleep 20
ssh -n -o BatchMode=yes $NC "cd \$HOME; SLURM_JOB_ID=$NJ setsid nohup bash $H/c2one_run2.sh > $F/c2one_direct.out 2>&1 < /dev/null &" && log "coordinator (pws10) started on $NC (job $NJ)"
for i in $(seq 1 18); do sleep 10; rm -f $G/pending/a_00000_01_c2one.sh $G/pending/a_00000_01_c2one2.sh; done      # stragglers of the old leg's requeue (race)
