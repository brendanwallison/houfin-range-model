#!/bin/bash
# node script (first pool job that starts after 12:15): 10 parallel F5 holdout scorers (score_F5all.sh), 12 cores each, then lanes.
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
for i in $(seq 0 9); do c0=$((i * 12)); bash $Q/score_F5all.sh $c0-$((c0 + 7)) & done; wait
