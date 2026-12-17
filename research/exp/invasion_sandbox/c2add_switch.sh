#!/bin/bash
# c2add_switch.sh (12-07, login node, nohup): add newly started GPU slot(s) to the running CAND2 posterior (SMC_CAND2_r1).
# Usage: c2add_switch.sh NEWHOST[,NEWHOST...]   (single-GPU a100-small nodes; remote rank uses GPU 0)
# 1. starts holder_c2.sh on each new host (keeps its GPU lock) and rewrites runs/final/c2_remote with the new hosts appended
# 2. waits for r1's next completed stage (+60 s for the state write); nothing completed is lost
# 3. stops the coordinator on c2_cnode WITHOUT its requeue trap (KILL the c2one_run.sh bash first), then the samplers by exact
#    SMC_DIR on every host (killdir.sh), its nvidia-smi monitor, and its own GPU locks (who = "c2one ...")
# 4. restarts c2one_run.sh DIRECTLY on c2_cnode inside that node's Slurm job (queued tasks bounce: the single-GPU gpuq workers
#    take tasks without checking locks; ledger 625)
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; H=$B/hmc; R1=$F/SMC_CAND2_r1
L=$F/c2one_switch.log; log() { echo "$(date '+%m-%d %T') add: $*" >> $L; }
NEW=${1:?new hosts}; CN=$(cat $F/c2_cnode); RW=$(cat $F/c2_remote)
CJ=$(squeue -u $USER -h -w $CN -o %i | head -1); [ -n "$CJ" ] || { log "no job on $CN; abort"; exit 2; }
for h in ${NEW//,/ }; do
  ssh -o BatchMode=yes $h "setsid nohup bash $H/holder_c2.sh > /dev/null 2>&1 < /dev/null &" && log "holder started on $h"
  RW="$RW,$h:0"
done
echo "$RW" > $F/c2_remote; log "c2_remote now $RW; coordinator $CN job $CJ"
n0=$(grep -c '"stage": "smc_stage"' $R1/smc_trace.jsonl); log "waiting for r1 stage > $n0"
while [ $(grep -c '"stage": "smc_stage"' $R1/smc_trace.jsonl) -le $n0 ]; do
  [ -f $R1/smc_final.npz ] && { log "r1 finished; nothing to do"; exit 0; }
  [ -f $R1/PROD_FAILED ] && { log "r1 PROD_FAILED; abort"; exit 2; }
  sleep 30
done
sleep 60
log "boundary: r1 now $(grep -c '"stage": "smc_stage"' $R1/smc_trace.jsonl) stages; restarting coordinator"
ssh -o BatchMode=yes $CN "pkill -KILL -u \$USER -f '[c]2one_run.sh'; pkill -u \$USER -f '[n]vidia-smi --query-gpu=timestamp'" ; log "coordinator wrapper killed"
for h in $CN ${RW//,/ }; do h=${h%%:*}; ssh -o BatchMode=yes $h "bash $H/killdir.sh $R1" >> $L 2>&1; done
sleep 15   # only r1's ranks run pws9 on these hosts; make sure none survives to hold GPU memory
for h in $CN ${RW//,/ }; do h=${h%%:*}; ssh -o BatchMode=yes $h "pkill -KILL -u \$USER -f '[l]aplace_fit_smc_pws9.py'; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '" >> $L 2>&1; echo >> $L; done
log "samplers stopped"
for d in $G/mvlock_${CN}_*; do [ -d "$d" ] && grep -q '^c2one' $d/who 2>/dev/null && { rm -rf $d; log "removed lock $(basename $d)"; }; done
rm -f $R1/run.lock $G/pending/a_00000_01_c2one.sh
sleep 30
ssh -o BatchMode=yes $CN "cd \$HOME; SLURM_JOB_ID=$CJ setsid nohup bash $H/c2one_run.sh > $F/c2one_direct.out 2>&1 < /dev/null &" && log "coordinator restarted on $CN (job $CJ)"
