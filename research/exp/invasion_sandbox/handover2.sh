#!/bin/bash
# handover2.sh (11-29 05:40) = handover.sh, changed because slot E's start estimate slipped to ~23:42 and claude_work5 has none:
# if no other slot (claude_hmc_E / claude_work5) is RUNNING when W3_R2's continuation appears, slot D is NOT re-held for a 2-node run
# (that would leave D's GPU idle until E starts); instead D's own queue loop takes the front task and runs it alone on its GPU (pws8
# drops the remote entry naming its own host -> single-process run). W3_R1's continuation is released only after the front replicate
# is confirmed running (run.lock), so D cannot pick W3_R1 first (a_00001_smc_W3_R1 sorts before a re-queued a_00001_smc_W3_R2).
# If a coordinator slot IS running at that moment, the original 2-node plan applies (fresh holder for D + front task).
#   1. W3_R1's continuation (requeued when slot C ends) -> held
#   2. W3_R2's continuation -> pws8 front task (remote worker = D); fresh holder for D only if E/work5 is running
#   3. wait (max 3 h) until the front replicate's run.lock shows a running job, then release the other replicate's continuation
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc; G=$B/runs/gpuq; F=$B/runs/final; O=$B/code_pws1122/ov; M=/scratch/07980/bwa386/houfin_cpuq/MV
L=$F/handover.log; log() { echo "$(date '+%m-%d %T') [v2] $*" >> $L; }
bof() { python3 -c "import json; r=[json.loads(l) for l in open('$F/SMC_$1/smc_trace.jsonl') if '\"smc_stage\"' in l]; print(r[-1]['b'] if r else 0)"; }
other_running() { squeue -u $USER -h -t R -o %j | grep -qE '^(claude_hmc_E|claude_work5)$'; }
DN=$(python3 -c "import json; print(json.load(open('$F/twonode_ready.json'))['host'])" 2>/dev/null || echo v330-014)
log "handover v2 start; slot D node $DN"
mkdir -p $G/held_smc_w1 $G/withdrawn
T0=$(date -d '2026-11-29 10:00' +%s); log "waiting until 11-29 10:00 before acting"
while [ $(date +%s) -lt $T0 ]; do sleep 60; done; log "acting window open"
# 1. hold W3_R1's continuation when it appears
while [ ! -f $G/pending/a_00001_smc_W3_R1_cont.sh ]; do [ -f $F/SMC_W3_R1/smc_final.npz ] && break; sleep 30; done
if [ -f $G/pending/a_00001_smc_W3_R1_cont.sh ]; then mv $G/pending/a_00001_smc_W3_R1_cont.sh $G/held_smc_w1/a_00001_smc_W3_R1_cont.sh; log "W3_R1 continuation held (b $(bof W3_R1))"; fi
# 2. W3_R2's continuation -> front task
while [ ! -f $G/pending/a_00001_smc_W3_R2_cont.sh ]; do [ -f $F/SMC_W3_R2/smc_final.npz ] && break; sleep 30; done
b1=$(bof W3_R1); b2=$(bof W3_R2); log "at hand-over: W3_R1 b $b1, W3_R2 b $b2"
FRONT=W3_R2; BACK=W3_R1; SEED=702
python3 -c "import sys; sys.exit(0 if float('$b1') > float('$b2') else 1)" && { FRONT=W3_R1; BACK=W3_R2; SEED=701; log "W3_R1 is further along -> it gets the front"; }
SRC=$G/pending/a_00001_smc_${FRONT}_cont.sh; [ -f $SRC ] || SRC=$G/held_smc_w1/a_00001_smc_${FRONT}_cont.sh
if other_running; then
  cp $H/holder_D.sh $G/pending/a_00000_00_holderD.sh && log "a coordinator slot is running -> 2-node plan: fresh holder queued for slot D"
else
  log "no other slot running (E est. $(squeue -u $USER -h -n claude_hmc_E --start -o %S)) -> no holder: slot D runs $FRONT alone"
fi
ENVS="SMC_CODE=$B/code_scr1128 SMC_WORKER_TOL=1e-3 SMC_KFINAL=8 SMC_MOVE=hmc SMC_JMIN=1 SMC_REWHITEN=1 SMC_H0=.005 SMC_N=128 SMC_K=2 SMC_POCKETS=$B/hmc/pockets_wks.json SMC_REF_MODE=1 SMC_LF=40 SMC_ESS=.8 SMC_REF_MAXITER=3000 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 SMC_FIX_TAIL=cbc_counts[3],natal.gamma_raw,natal.g_adult SMC_REMOTE_WORKERS=$DN:0 SMC_WORKER_START_TIMEOUT=2400 SMC_WORKER_TIMEOUT=3600"
printf '#!/bin/bash\n# 11-29 hand-over v2: %s continuation, pws8 (worker on %s GPU 0 when run elsewhere; single-process when run on %s)\nexport SMC_CODE=%s\n%s bash %s/hmc/smc_task2_final8.sh %s %s/04_S300_RO1_LEFF_gpu %s/OV_SCR1125_IFDKW1_LEFF.json %s 44\n' $FRONT $DN $DN $B/code_scr1128 "$ENVS" $B $FRONT $M $O $SEED > /tmp/handover_front_v2.sh
bash -n /tmp/handover_front_v2.sh || { log "front task syntax error; leaving queue as is"; exit 2; }
mv /tmp/handover_front_v2.sh $G/pending/a_00000_01_smc_${FRONT}_2node.sh && log "front task: a_00000_01_smc_${FRONT}_2node.sh"
[ -f $SRC ] && mv $SRC $G/withdrawn/a_00001_smc_${FRONT}_cont.handover_$(date +%s).sh && log "original $FRONT continuation withdrawn"
# 3. release the other replicate only once the front one is running (or after 3 h, or when another slot starts)
t0=$(date +%s)
while true; do
  if [ -f $F/SMC_$FRONT/run.lock ]; then read oj oh < $F/SMC_$FRONT/run.lock
    if squeue -h -j $oj -o %T 2>/dev/null | grep -q RUNNING && [ -n "$(squeue -h -j $oj -o %L)" ] && [ ! -f $G/pending/a_00000_01_smc_${FRONT}_2node.sh ]; then
      sleep 300; [ -f $F/SMC_$FRONT/run.lock ] && { log "$FRONT running in job $oj on $oh"; break; }; fi; fi
  [ -f $F/SMC_$FRONT/smc_final.npz ] && { log "$FRONT finished"; break; }
  [ $(( $(date +%s) - t0 )) -ge 10800 ] && { log "front not confirmed running within 3 h -> releasing anyway"; break; }
  sleep 60
done
if [ -f $G/held_smc_w1/a_00001_smc_${BACK}_cont.sh ]; then mv $G/held_smc_w1/a_00001_smc_${BACK}_cont.sh $G/pending/a_00001_smc_${BACK}_cont.sh; log "$BACK continuation released to the queue"; fi
log "pending head: $(ls $G/pending | sort | head -4 | tr '\n' ' ')"
