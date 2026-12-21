Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq
cp -p $Q/gpu_refill.sh $Q/gpu_refill.sh.bak_preAGE
python3 - $Q/gpu_refill.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = '[ -e $Q/claims/$t ] && continue\n'
new = ('[ -e $Q/claims/$t ] && continue\n'
       '  [ -n "$POOL" ] && [ $(( $(date +%s) - $(stat -c %Y $Q/tasks/$t.task) )) -lt 600 ] && continue   # pool lanes claim new tasks within 60 s\n')
assert s.count(old) == 1, s.count(old); open(p, 'w').write(s.replace(old, new))
P
bash -n $Q/gpu_refill.sh && echo syntax-ok; sed -n 8,10p $Q/gpu_refill.sh | cut -c1-200
for t in 05_RP_A_sed_c2 05_RP_A_com; do
  [ -e $Q/claims_gpu/$t ] && { echo "claimed $t"; continue; }
  mv $G/pending/a_$t.sh $G/aborted_tocpu2_a_$t.sh; mv $Q/tasks_gpu/$t.task $Q/tasks/$t.task && touch $Q/tasks/$t.task && echo "tocpu $t"
done
for s in 71 72; do t=05_RP_A_sed_pert03_$s
  sed -e "s#^INIT=.*#INIT=\"/scratch/07980/bwa386/houfin_cpuq/RP/05_RP_A_sed/seg2/best_params.npz\"#" -e 's#^MAXIT=.*#MAXIT="3000"#' -e "s#^RUNDIR=.*#RUNDIR=\"/scratch/07980/bwa386/houfin_cpuq/RP/$t\"#" $Q/tasks/05_RP_A_sed_c2.task > $Q/tasks/$t.task
  echo "FIRST=\"--perturb .3 --seed $s\"" >> $Q/tasks/$t.task; echo "== $t"; cat $Q/tasks/$t.task
done
