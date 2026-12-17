#!/bin/bash
# 11-28 (user: finish one full posterior soonest): when slot C (W3_R1 coordinator) and claude_work4 (W3_R2, 3 GPUs) end on 11-29, give the
# best GPUs to the replicate that is further along -- expected W3_R2 -- instead of queue order.
#   1. W3_R1's continuation (requeued when slot C ends) -> held (paused, nothing lost)
#   2. slot D stays reserved: a fresh holder is queued once W3_R1's worker has gone, so D's slot takes it when the current holder releases
#   3. W3_R2's continuation (requeued when work4 ends) -> rewritten as a pws8 2-node task (SMC_REMOTE_WORKERS = D's GPU) at the front:
#      the next slot to start (slot E, est. 11:47; or claude_work5 with its own 3 GPUs) runs the coordinator, D runs the worker
#   4. only then W3_R1's continuation is released back to the queue (for any further GPU)
# If W3_R1 turns out further along than W3_R2 at hand-over time, the roles are swapped (the further one gets the front task).
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc; G=$B/runs/gpuq; F=$B/runs/final; O=$B/code_pws1122/ov; M=/scratch/07980/bwa386/houfin_cpuq/MV
L=$F/handover.log; log() { echo "$(date '+%m-%d %T') $*" >> $L; }
bof() { python3 -c "import json; r=[json.loads(l) for l in open('$F/SMC_$1/smc_trace.jsonl') if '\"smc_stage\"' in l]; print(r[-1]['b'] if r else 0)"; }
DN=$(python3 -c "import json; print(json.load(open('$F/twonode_ready.json'))['host'])" 2>/dev/null || echo v330-014)
log "handover start; remote worker node $DN"
mkdir -p $G/held_smc_w1 $G/withdrawn
# act only around the slot ends (slot C 11:46, work4 12:26 on 11-29; the runs stop ~1 h earlier): earlier continuations (e.g. tonight's
# rebalance restart of W3_R1) must be left to run
T0=$(date -d '2026-11-29 10:00' +%s); log "waiting until 11-29 10:00 before acting"
while [ $(date +%s) -lt $T0 ]; do sleep 60; done; log "acting window open"
# 1. pause W3_R1 when its continuation appears
while [ ! -f $G/pending/a_00001_smc_W3_R1_cont.sh ]; do [ -f $F/SMC_W3_R1/smc_final.npz ] && break; sleep 30; done
if [ -f $G/pending/a_00001_smc_W3_R1_cont.sh ]; then mv $G/pending/a_00001_smc_W3_R1_cont.sh $G/held_smc_w1/a_00001_smc_W3_R1_cont.sh; log "W3_R1 continuation held (b $(bof W3_R1))"; fi
# 2. keep slot D: queue a fresh holder (front) so D's slot takes it when the current holder releases (15 min after the worker is gone)
cp $H/holder_D.sh $G/pending/a_00000_00_holderD.sh && log "fresh holder queued for slot D"
# 3. W3_R2's continuation -> 2-node task at the front
while [ ! -f $G/pending/a_00001_smc_W3_R2_cont.sh ]; do [ -f $F/SMC_W3_R2/smc_final.npz ] && break; sleep 30; done
b1=$(bof W3_R1); b2=$(bof W3_R2); log "at hand-over: W3_R1 b $b1, W3_R2 b $b2"
FRONT=W3_R2; BACK=W3_R1; SEED=702
python3 -c "import sys; sys.exit(0 if float('$b1') > float('$b2') else 1)" && { FRONT=W3_R1; BACK=W3_R2; SEED=701; log "W3_R1 is further along -> it gets the front"; }
SRC=$G/pending/a_00001_smc_${FRONT}_cont.sh; [ -f $SRC ] || SRC=$G/held_smc_w1/a_00001_smc_${FRONT}_cont.sh
ENVS="SMC_CODE=$B/code_scr1128 SMC_WORKER_TOL=1e-3 SMC_KFINAL=8 SMC_MOVE=hmc SMC_JMIN=1 SMC_REWHITEN=1 SMC_H0=.005 SMC_N=128 SMC_K=2 SMC_POCKETS=$B/hmc/pockets_wks.json SMC_REF_MODE=1 SMC_LF=40 SMC_ESS=.8 SMC_REF_MAXITER=3000 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 SMC_FIX_TAIL=cbc_counts[3],natal.gamma_raw,natal.g_adult SMC_REMOTE_WORKERS=$DN:0 SMC_WORKER_START_TIMEOUT=2400 SMC_WORKER_TIMEOUT=3600"
printf '#!/bin/bash\n# 11-29 hand-over: %s continuation, pws8 2-node (coordinator = whichever slot runs this, worker on %s GPU 0; self entry dropped if on %s)\nexport SMC_CODE=%s\n%s bash %s/hmc/smc_task2_final8.sh %s %s/04_S300_RO1_LEFF_gpu %s/OV_SCR1125_IFDKW1_LEFF.json %s 44\n' $FRONT $DN $DN $B/code_scr1128 "$ENVS" $B $FRONT $M $O $SEED > /tmp/handover_front.sh
bash -n /tmp/handover_front.sh || { log "front task syntax error; leaving queue as is"; exit 2; }
mv /tmp/handover_front.sh $G/pending/a_00000_01_smc_${FRONT}_2node.sh && log "front task: a_00000_01_smc_${FRONT}_2node.sh"
[ -f $SRC ] && mv $SRC $G/withdrawn/a_00001_smc_${FRONT}_cont.handover_$(date +%s).sh && log "original $FRONT continuation withdrawn"
# 4. release the other replicate back to the queue (behind the front task)
if [ -f $G/held_smc_w1/a_00001_smc_${BACK}_cont.sh ]; then mv $G/held_smc_w1/a_00001_smc_${BACK}_cont.sh $G/pending/a_00001_smc_${BACK}_cont.sh; log "$BACK continuation released to the queue"; fi
log "pending head: $(ls $G/pending | sort | head -4 | tr '\n' ' ')"
