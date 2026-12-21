#!/bin/bash
# node.sh DEADLINE NLANES : start NLANES pool lanes on this node, 12 cores each (memory-bound: ~21 GB RSS per fit).
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; dl=$1; n=$2; w=$((128 / n)); [ $w -gt 12 ] && w=12
# optional whole-node script for THIS node index (e.g. DESK CPU smoke): $Q/node_<SLURM_NODEID>.sh, run first, then lanes
NS=$Q/node_job${SLURM_JOB_ID}_$SLURM_NODEID.sh; [ -e $NS ] || NS=$Q/node_any_$SLURM_NODEID.sh
if [ -e $NS ] && [ ! -e $NS.claimed ]; then touch $NS.claimed; echo "$(date +%T) $(hostname -s) node script $NS" >> $Q/logs/lanes.log; bash $NS $dl >> $Q/logs/node_${SLURM_JOB_ID}_${SLURM_NODEID}.log 2>&1; fi
free -g | head -2 >> $Q/logs/mem_$(hostname -s).log
for i in $(seq 0 $((n - 1))); do c0=$((i * w)); bash $Q/lane.sh $i $c0-$((c0 + w - 1)) $dl & done
( while sleep 600; do echo "$(date +%T) $(free -g | awk 'NR==2{print $3"/"$2" GB used"}') $(uptime | sed 's/.*load/load/')" >> $Q/logs/mem_$(hostname -s).log; done ) &
wait
