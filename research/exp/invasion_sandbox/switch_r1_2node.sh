#!/bin/bash
# switch_r1_2node.sh (11-30, user: "Yes" to using slot F/G as a helper for W3_R1): when a helper node is held (twonode_ready.json written by
# holder_F.sh on the first of slot F/G to start), restart W3_R1 at its next stage boundary as a pws9 2-node run (coordinator = W3_R1's
# current node, remote worker = helper GPU 0). Same swap mechanics as switch_r1_v9.sh: hold task parks the coordinator's loop, TERM the
# python, replace the requeued continuation, release the hold, verify the worker connects (smc_workers row with U_ref_diff).
# Gives up (does nothing) if no helper by 12-02 06:00 or W3_R1 finishes first.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; H=$B/hmc; T=$F/SMC_W3_R1
L=$F/handover.log; log() { echo "$(date '+%m-%d %T') [switch_r1_2node] $*" >> $L; }
nst() { grep -c '"stage": "smc_stage"' $T/smc_trace.jsonl; }
TEND=$(date -d '2026-12-02 06:00' +%s)
log "start: waiting for a helper (twonode_ready.json)"
while [ ! -f $F/twonode_ready.json ]; do
  [ -f $T/smc_final.npz ] && { log "W3_R1 finished; nothing to do"; exit 0; }
  [ $(date +%s) -gt $TEND ] && { log "no helper by 12-02 06:00; nothing done"; exit 1; }; sleep 30; done
DN=$(python3 -c "import json; print(json.load(open('$F/twonode_ready.json'))['host'])"); log "helper held on $DN"
N0=$(nst); log "waiting for W3_R1 to finish stage $((N0 + 1))"
while [ $(nst) -le $N0 ]; do [ -f $T/smc_final.npz ] && { log "W3_R1 finished; nothing to do"; exit 0; }; sleep 15; done
read oj oh < $T/run.lock
if [ "$oh" = "$DN" ]; then log "W3_R1 already runs on the helper node $DN; nothing to do"; exit 0; fi
log "stage $(nst) finished; switching W3_R1 (job $oj on $oh) to 2-node with worker $DN:0"
rm -f $F/v9_swap_done
printf '#!/bin/bash\n# hold slot loop while W3_R1 continuation is swapped to 2-node\nfor i in $(seq 1 90); do [ -f %s/v9_swap_done ] && exit 0; sleep 10; done\n' $F > /tmp/hold_2n.sh
mv /tmp/hold_2n.sh $G/pending/a_00000_00_hold_2node.sh
ssh -o BatchMode=yes $oh "pkill -TERM -u $USER -f 'laplace_fit_smc_pws9.py .*SMC_W3_R1/launch_'" && log "TERM sent to W3_R1 python on $oh"
for i in $(seq 1 60); do [ -f $G/pending/a_00001_smc_W3_R1_cont.sh ] && break; sleep 5; done
if [ ! -f $G/pending/a_00001_smc_W3_R1_cont.sh ]; then log "continuation did not appear within 5 min; releasing hold, check by hand"; touch $F/v9_swap_done; exit 2; fi
mv $G/pending/a_00001_smc_W3_R1_cont.sh $G/withdrawn/a_00001_smc_W3_R1_cont.1node_$(date +%s).sh && log "1-node continuation withdrawn"
ENVS="SMC_WORKER_TOL=1e-3 SMC_KFINAL=8 SMC_MOVE=hmc SMC_JMIN=1 SMC_REWHITEN=1 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 SMC_CODE=$B/code_scr1128 SMC_H0=.005 SMC_N=128 SMC_K=2 SMC_POCKETS=$B/hmc/pockets_wks.json SMC_REF_MODE=1 SMC_LF=40 SMC_ESS=.8 SMC_FIX_TAIL=cbc_counts[3],natal.gamma_raw,natal.g_adult SMC_REF_MAXITER=3000 SMC_COV_DEDUP=1 SMC_DR=1 SMC_DR_K=5 SMC_DR_LMAX=80 SMC_REMOTE_WORKERS=$DN:0 SMC_WORKER_START_TIMEOUT=2400 SMC_WORKER_TIMEOUT=3600"
printf '#!/bin/bash\n# 11-30 switch: W3_R1 continuation as pws9 2-node (worker %s GPU 0; single process if run on %s)\n%s bash %s/hmc/smc_task2_final9.sh W3_R1 /scratch/07980/bwa386/houfin_cpuq/MV/04_S300_RO1_LEFF_gpu %s/code_pws1122/ov/OV_SCR1125_IFDKW1_LEFF.json 701 44\n' $DN $DN "$ENVS" $B $B > /tmp/r1_2n.sh
bash -n /tmp/r1_2n.sh || { log "new task syntax error; releasing hold"; touch $F/v9_swap_done; exit 3; }
mv /tmp/r1_2n.sh $G/pending/a_00001_smc_W3_R1_cont.sh && log "2-node continuation queued"
touch $F/v9_swap_done; log "hold released"
for i in $(seq 1 120); do
  w=$(grep '"smc_workers"' $T/run.log 2>/dev/null | tail -1)
  if [ -n "$w" ] && [ $(stat -c %Y $T/run.log) -gt $(( $(date +%s) - 7200 )) ] && echo "$w" | grep -q "$DN"; then log "workers: $(echo $w | cut -c1-220)"; break; fi
  sleep 30; done
log "after switch: $(tail -1 $H/logs/smc.log | cut -c1-160)"
