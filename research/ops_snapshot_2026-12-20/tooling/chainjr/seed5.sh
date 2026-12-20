#!/bin/bash
# seed5.sh (local, WSL): when the 4-fix dev refit (claude_jrF) is gone, move its RUNDIR aside and seed the 5-fix refit's seg1
# with its best point (best_params only: plan2 counts 0 iterations and resumes from it as seg2 with a full 3000).
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
until [ -z "$($S "squeue -h -u bwa386 -n claude_jrF -t R,PD -o %i")" ]; do sleep 30; done
$S 'R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu; JR=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
  b=$(ls -t $R/seg*/best_params.npz 2>/dev/null | head -1); [ -n "$b" ] || { echo "NO dev best_params"; exit 1; }
  it=$(tail -n 1 $(dirname $b)/trace.jsonl | python3 -c "import json,sys; r=json.loads(sys.stdin.readline()); print(r[\"iteration\"], round(r[\"objective\"],2), round(r[\"grad_max\"],2))")
  mv $R ${R}_4fix_dev && mkdir -p $R/seg1 && cp -p ${R}_4fix_dev/$(basename $(dirname $b))/best_params.npz $R/seg1/best_params.npz
  echo "$(date "+%m-%d %T") seed5: 4-fix dev refit moved to ${R}_4fix_dev; 5-fix seg1 seeded from $(basename $(dirname $b)) (it obj gmax: $it)" | tee -a $JR/chain.log
  python3 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/plan2.py $R 3000 /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KA_FP_F_gpu/seg1/best_params.npz'
