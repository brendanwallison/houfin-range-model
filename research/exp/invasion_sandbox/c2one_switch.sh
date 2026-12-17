#!/bin/bash
# c2one_switch.sh (12-07, login node, nohup): move the CAND2 posterior onto every GPU we hold at replicate 1's next stage boundary.
# 1. writes runs/final/c2_cnode (coordinator node: work6 c315-001, 3 GPUs) and c2_remote (K v330-007:0, L v330-012:0)
# 2. waits for SMC_CAND2_r1's next completed stage (+60 s for the state write); nothing completed is lost
# 3. stops r1 (v330-007), r2 (v330-012), r3 + scout + old-model pilot (c315-001): task wrappers SIGKILLed first (no requeue / no
#    PROD_FAILED from their traps), then the samplers by exact SMC_DIR (killdir.sh); their stale GPU locks removed; any requeued
#    copies parked in gpuq/held_c2one_1207. States stay on disk (r2 / r3 / scout resumable later as replicates).
# 4. starts holder_c2.sh on v330-007 and v330-012 (setsid), then queues the coordinator task a_00000_01_c2one.sh (front)
# 5. logs the coordinator start and the worker roster from run.log
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; H=$B/hmc; R1=$F/SMC_CAND2_r1; L=$F/c2one_switch.log
log() { echo "$(date '+%m-%d %T') $*" >> $L; }
CN=c315-001; K=v330-007; LL=v330-012
echo $CN > $F/c2_cnode; echo "$K:0,$LL:0" > $F/c2_remote
n0=$(grep -c '"stage": "smc_stage"' $R1/smc_trace.jsonl); log "switch armed; r1 has $n0 completed stages; waiting for the next"
while [ $(grep -c '"stage": "smc_stage"' $R1/smc_trace.jsonl) -le $n0 ]; do
  [ -f $R1/PROD_FAILED ] && { log "r1 PROD_FAILED; abort switch"; exit 2; }
  sleep 30
done
sleep 60
log "boundary: r1 now $(grep -c '"stage": "smc_stage"' $R1/smc_trace.jsonl) stages; stopping single-GPU runs"
stop() {   # host wrapper-pattern SMC_DIR
  ssh -o BatchMode=yes $1 "pkill -KILL -u \$USER -f '$2'; bash $H/killdir.sh $3" >> $L 2>&1; log "stopped $2 on $1"
}
stop $K  '[s]mc_cand2_prod.sh 1 7101'   $F/SMC_CAND2_r1
stop $LL '[s]mc_cand2_prod.sh 2 7202'   $F/SMC_CAND2_r2
stop $CN '[s]mc_cand2_prodx.sh 3 7303'  $F/SMC_CAND2_r3
stop $CN '[s]mc_cand2_prodx.sh s32 7404' $F/SMC_CAND2_rs32
stop $CN '[s]mc_pnk_pilot.sh'           $F/SMC_PNK_pilot
for h in $K $LL $CN; do ssh -o BatchMode=yes $h "pkill -u \$USER -f '[n]vidia-smi -i'" 2>/dev/null; done
for d in $G/mvlock_${K}_* $G/mvlock_${LL}_* $G/mvlock_${CN}_*; do
  [ -d "$d" ] && grep -qE 'smc_cand2|smc_pnk' $d/who 2>/dev/null && { rm -rf $d; log "removed lock $(basename $d)"; }
done
mkdir -p $G/held_c2one_1207
sleep 20; for f in $G/pending/*smc_cand2* $G/pending/*smc_pnk*; do [ -f "$f" ] && mv "$f" $G/held_c2one_1207/ && log "parked $(basename $f)"; done
for h in $K $LL; do ssh -o BatchMode=yes $h "setsid nohup bash $H/holder_c2.sh > /dev/null 2>&1 < /dev/null &" && log "holder started on $h"; done
printf '#!/bin/bash\nbash %s/c2one_run.sh\n' $H > $G/pending/a_00000_01_c2one.sh && log "coordinator task queued"
sleep 120; for f in $G/pending/*smc_cand2* $G/pending/*smc_pnk*; do [ -f "$f" ] && mv "$f" $G/held_c2one_1207/ && log "parked late $(basename $f)"; done
for k in $(seq 1 60); do grep -q 'start: local GPUs' $F/c2one.log 2>/dev/null && break; sleep 60; done
log "coordinator: $(grep 'start: local GPUs' $F/c2one.log | tail -1)"
for k in $(seq 1 60); do grep -q '"stage": "smc_workers"' $R1/run.log && break; sleep 60; done
log "workers: $(grep -o '"stage": "smc_workers".\{0,400\}' $R1/run.log | tail -1)"
log "fallbacks: $(grep -c smc_worker_fallback $R1/run.log)"
