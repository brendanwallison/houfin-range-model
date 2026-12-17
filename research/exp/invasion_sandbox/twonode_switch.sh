#!/bin/bash
# 11-27 login-node orchestrator (user: run replicate 1 on both GPU slots once slot D opens; no lost work).
# 1. waits for the slot-D holder's twonode_ready.json (host of slot D)
# 2. writes the 2-node continuation task (front of the queue, pws8, SMC_REMOTE_WORKERS=<D>:0) BEFORE stopping anything
# 3. waits for W3_R1's next completed stage, then TERMs its sampler (state = that stage's checkpoint; nothing in progress is lost
#    beyond the few minutes after the boundary)
# 4. withdraws the single-GPU continuation the wrapper requeues; the 2-node task (sorted first) starts on slot C
# 5. confirms smc_workers / smc_worker_fallback in the new run.log
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc; G=$B/runs/gpuq; F=$B/runs/final; R=$F/SMC_W3_R1
O=$B/code_pws1122/ov; M=/scratch/07980/bwa386/houfin_cpuq/MV; L=$F/twonode_switch.log
log() { echo "$(date '+%m-%d %T') $*" >> $L; }
log "orchestrator start; waiting for slot D holder"
while [ ! -f $F/twonode_ready.json ]; do sleep 60; done
DN=$(python3 -c "import json; print(json.load(open('$F/twonode_ready.json'))['host'])"); DG=$(python3 -c "import json; print(json.load(open('$F/twonode_ready.json')).get('gpus','0'))"); RW=$(echo $DG | tr ',' '
' | sed "s/^/$DN:/" | paste -sd,); log "remote node ready: $DN GPUs $DG -> SMC_REMOTE_WORKERS=$RW"
ENVS="SMC_CODE=$B/code_scr1128 SMC_WORKER_TOL=1e-3 SMC_KFINAL=8 SMC_MOVE=hmc SMC_JMIN=1 SMC_REWHITEN=1 SMC_H0=.005 SMC_N=128 SMC_K=2 SMC_POCKETS=$B/hmc/pockets_wks.json SMC_REF_MODE=1 SMC_LF=40 SMC_ESS=.8 SMC_REF_MAXITER=3000 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 SMC_FIX_TAIL=cbc_counts[3],natal.gamma_raw,natal.g_adult SMC_REMOTE_WORKERS=$RW SMC_WORKER_START_TIMEOUT=2400 SMC_WORKER_TIMEOUT=3600"
CN=$(cat $F/twonode_cnode)
# guard: the 2-node task runs ONLY on the coordinator node (slot C); picked up anywhere else (e.g. another slot of a multi-GPU node) it
# puts itself back under the same front-of-queue name and exits, so it can never requeue as a_00001_..._cont and be mistaken for the
# single-GPU continuation
printf '#!/bin/bash\n# 11-27 FINAL SMC W3_R1, 2-node (pws8): coordinator on %s, workers on %s; falls back to fewer GPUs on any worker failure\nif [ "$(hostname -s)" != "%s" ]; then sleep 60; cp %s/hmc/w3r1_2node_task.sh %s/pending/a_00000_01_smc_W3_R1_2node.sh; exit 0; fi\nexport SMC_CODE=%s\n%s bash %s/hmc/smc_task2_final8.sh W3_R1 %s/04_S300_RO1_LEFF_gpu %s/OV_SCR1125_IFDKW1_LEFF.json 701 44\n' $CN "$RW" $CN $B $G $B/code_scr1128 "$ENVS" $B $M $O > /tmp/w3r1_2node.sh
cp /tmp/w3r1_2node.sh $H/w3r1_2node_task.sh
bash -n /tmp/w3r1_2node.sh || { log "2-node task syntax error; abort"; exit 2; }
n0=$(grep -c '"stage": "smc_stage"' $R/smc_trace.jsonl); log "W3_R1 has $n0 completed stages; waiting for the next boundary"
while [ $(grep -c '"stage": "smc_stage"' $R/smc_trace.jsonl) -le $n0 ]; do
  [ -f $R/smc_final.npz ] && { log "W3_R1 finished before the switch; nothing to do"; touch $F/twonode_release; exit 0; }
  sleep 30
done
sleep 45   # let the stage's state + pockets write finish
mv /tmp/w3r1_2node.sh $G/pending/a_00000_01_smc_W3_R1_2node.sh && log "2-node task queued (front)"
read oj oh < $R/run.lock; pid=$(ssh -o BatchMode=yes $oh "pgrep -u $USER -f 'laplace_fit_smc_pws7.py.*SMC_W3_R1/'")
log "W3_R1 sampler host $oh pid $pid (stage $(grep -c '"stage": "smc_stage"' $R/smc_trace.jsonl) done)"
[ -n "$pid" ] && ssh -o BatchMode=yes $oh "kill -TERM $pid" && log "TERM sent"
for k in $(seq 1 120); do
  if [ -f $G/pending/a_00001_smc_W3_R1_cont.sh ] && ! grep -q SMC_REMOTE_WORKERS $G/pending/a_00001_smc_W3_R1_cont.sh; then mkdir -p $G/withdrawn; mv $G/pending/a_00001_smc_W3_R1_cont.sh $G/withdrawn/a_00001_smc_W3_R1_cont.single_$(date +%s).sh; log "single-GPU continuation withdrawn"; break; fi
  sleep 5
done
for k in $(seq 1 90); do grep -q '"stage": "smc_workers"' <(tail -200 $R/run.log 2>/dev/null) && break; sleep 60; done
log "new run: $(grep -o '"stage": "smc_workers".\{0,300\}' $R/run.log | tail -1)"
log "fallbacks so far: $(grep -c smc_worker_fallback $R/run.log)"
