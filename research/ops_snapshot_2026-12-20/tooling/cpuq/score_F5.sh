#!/bin/bash
# score_F5.sh [CORES] : held-out CBC circle NLL of every FINISHED F5 fit (TACC; run on a compute node, e.g. inside an allocation,
# ~10 min per fit at 8 threads, ~21 GB). For each $SCR/F5/<fit> whose task is done ($Q/done/18_F5_<fit>): laplace_fit_diag.py
# --maxiter 0 at the fit's final best_params with the fit's own data flags (CBC holdout withheld) + --cbc_holdout_score, which scores
# the training AND held-out CBC rows (<= 1965) with the effort trend from the training rows, as in the fit. Then
#   held-out NLL = cbc_count_nll(train + held-out) - cbc_count_nll(train, the fit's own result.json) = -log p(y_heldout | y_train)
# (Laplace over the circle effects; CBC nuisances as fitted). Writes $SCR/F5/scores/<fit>/ and appends $SCR/F5/F5_holdout.tsv.
# Re-running skips scored fits. (code_diag subagent 2026-11-11)
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; SCR=/scratch/07980/bwa386/houfin_cpuq
cores=${1:-0-7}
mkdir -p $SCR/F5/scores
[ -e $SCR/F5/F5_holdout.tsv ] || echo -e "fit\tc\tdesk\tfit_objective\tfit_iterations\tcbc_nll_train\tcbc_nll_train_plus_heldout\theldout_cbc_nll\theldout_rows\theldout_circles\tfit_dir" > $SCR/F5/F5_holdout.tsv
for tf in $(ls $Q/tasks/18_F5_*.task 2>/dev/null); do
  t=$(basename $tf .task); fit=${t#18_F5_}
  [ -e $Q/done/$t ] || { echo "$fit: fit not done"; continue; }
  out=$SCR/F5/scores/$fit; [ -e $out/result.json ] && { echo "$fit: scored"; continue; }
  read st bp _ last tot < <(python3 $Q/plan2.py $SCR/F5/$fit 2500 none)
  [ "$st" = DONE ] || { echo "$fit: plan2 says $st"; continue; }
  unset CODE; OV=; DATA=; EXTRA=; PROG=; . $tf
  [ -d $out ] && mv $out $SCR/F5/scores/aborted_${fit}_$(date +%s)
  AGE_MODEL_CONFIG=$OV THR=8 taskset -c $cores $Q/cpu_run.sh $PROG $DATA $EXTRA --cbc_holdout_score --init $bp --maxiter 0 --out $out > $out.log 2>&1
  python3 - "$fit" "$last" "$out" "$SCR/F5/F5_holdout.tsv" "$tot" <<'EOF'
import json, sys
fit, last, out, tsv, tot = sys.argv[1:]
r = json.load(open(f'{out}/result.json')); f = json.load(open(f'{last}/result.json'))
st = [json.loads(l) for l in open(out + '.log') if l.startswith('{"stage": "cbc_holdout_score"')][0]
c, desk = fit.split('_', 1)
ho = r['cbc_count_nll'] - f['cbc_count_nll']
open(tsv, 'a').write(f"{fit}\t{int(c[1:]) / 100:g}\t{desk}\t{f['objective']:.4f}\t{tot}\t{f['cbc_count_nll']:.4f}\t{r['cbc_count_nll']:.4f}\t"
                     f"{ho:.4f}\t{st['heldout_rows']}\t{st['heldout_circles']}\t{last}\n")
print(fit, 'held-out CBC NLL', round(ho, 3), '| rows', st['heldout_rows'], 'circles', st['heldout_circles'])
EOF
done
column -t $SCR/F5/F5_holdout.tsv
