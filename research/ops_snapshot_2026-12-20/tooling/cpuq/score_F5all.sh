#!/bin/bash
# score_F5all.sh CORES : like score_F5.sh (code_diag subagent) but for EVERY finished *_F5* task (18_F5_*, 17_F5arm_*, 07_CAND_*_F5_*),
# task files in tasks/ or tasks_gpu/, run dir from the task's RUNDIR, c from --zdev_scale (1 when absent). Claims each fit with
# mkdir $SCR/F5scores/claims/<task> so several copies can run in parallel. Output: $SCR/F5scores/<task>/ + F5_holdout_all.tsv.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; S=/scratch/07980/bwa386/houfin_cpuq/F5scores
cores=${1:-0-7}; mkdir -p $S/claims
[ -e $S/F5_holdout_all.tsv ] || echo -e "task\tc\tfit_objective\tfit_iterations\tcbc_nll_train\tcbc_nll_train_plus_heldout\theldout_cbc_nll\theldout_rows\theldout_circles\tfit_dir" > $S/F5_holdout_all.tsv
for tf in $(ls $Q/tasks/*_F5*.task $Q/tasks_gpu/*_F5*.task 2>/dev/null); do
  t=$(basename $tf .task); [ -e $Q/done/$t ] || continue
  out=$S/$t; [ -e $out/result.json ] && continue
  mkdir $S/claims/$t 2>/dev/null || continue
  unset CODE; OV=; DATA=; EXTRA=; PROG=; RUNDIR=; MAXIT=2500; INIT=; . $tf
  read st bp _ last tot < <(python3 $Q/plan2.py $RUNDIR $MAXIT ${INIT:-none})
  [ "$st" = DONE ] || { rmdir $S/claims/$t; continue; }
  [ -d $out ] && mv $out $S/aborted_${t}_$(date +%s)
  AGE_MODEL_CONFIG=$OV THR=8 taskset -c $cores $Q/cpu_run.sh $PROG $DATA $EXTRA --cbc_holdout_score --init $bp --maxiter 0 --out $out > $out.log 2>&1
  c=$(echo "$EXTRA" | grep -o "zdev_scale [0-9.]*" | awk '{print $2}'); c=${c:-1}
  python3 - "$t" "$last" "$out" "$S/F5_holdout_all.tsv" "$tot" "$c" <<'PY'
import json, sys
t, last, out, tsv, tot, c = sys.argv[1:]
r = json.load(open(f'{out}/result.json')); f = json.load(open(f'{last}/result.json'))
st = [json.loads(l) for l in open(out + '.log') if l.startswith('{"stage": "cbc_holdout_score"')][0]
ho = r['cbc_count_nll'] - f['cbc_count_nll']
open(tsv, 'a').write(f"{t}\t{c}\t{f['objective']:.4f}\t{tot}\t{f['cbc_count_nll']:.4f}\t{r['cbc_count_nll']:.4f}\t{ho:.4f}\t{st['heldout_rows']}\t{st['heldout_circles']}\t{last}\n")
PY
  rmdir $S/claims/$t
done
