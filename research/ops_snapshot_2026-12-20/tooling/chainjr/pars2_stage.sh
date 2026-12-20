set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR; PY=/work/07980/bwa386/ls6/houfin/venv/bin/python
cat > $J/patch_pars2.py
test ! -e $B/code_cand7jr5_flp; cp -rp $B/code_cand7jr5fl $B/code_cand7jr5_flp; cd $B && python3 $J/patch_pars2.py code_cand7jr5_flp </dev/null | tail -3
cd $B/code_cand7jr5_flp && md5sum src/model/age_forward.py src/model/age_priors.py research/exp/invasion_sandbox/laplace_fit_diag.py research/exp/invasion_sandbox/natal_lik.py
$PY - <<'P'
import numpy as np
p = dict(np.load('/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/final_best_params.npz')); assert 'rh_q_report' not in p
p['rh_q_report'] = np.asarray(float(p['rh_q_bbl'])); print('rh_q_report init', p['rh_q_report'])
np.savez('/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/init_rhone_KAJR_F.npz', **p)
P
T=$Q/tasks_gpu/04_SCR_KAJR_F_gpu.task; TH=$Q/tasks_gpu/04_SCR_KAJR_HO_gpu.task
mk(){ N=$Q/tasks_gpu/$1.task; test ! -e $N
  { echo "# $5"; grep -v '^INIT=\|^MAXIT=\|^RUNDIR=\|^export CODE=\|^PROG=' $2
    grep '^export CODE=' $2 | sed "s#/code_cand7jr5\"#/code_cand7jr5_flp\"#; s#\$# HOUFIN_FLOOR_N50=10 $3#"
    grep '^PROG=' $2 | sed 's#/code_cand7jr5/research/#/code_cand7jr5_flp/research/#'
    echo "INIT=\"$4\""; echo "MAXIT=\"$6\""; echo "RUNDIR=\"$SC/$1\""; } > $N
  grep -q 'code_cand7jr5_flp"' $N && grep -q '^PROG=.*code_cand7jr5_flp/research' $N && ! grep -q 'code_cand7jr5"\|code_cand7jr5/' $N || { echo "TREE SWAP FAILED $N"; exit 1; }
  echo "-- $1: $(grep -o 'HOUFIN_FLOOR_N50=10.*' $N | cut -c1-80) | $(grep '^INIT=' $N)"; }
for a in NODEPCAP:HOUFIN_NO_DEPCAP=1 NOAGEP:HOUFIN_NO_AGEPRIOR=1 RHONE:HOUFIN_RH_ONE=1 NOWSEV:HOUFIN_NO_WSEV=1; do A=${a%%:*}; E=${a#*:}
  I=$SC/04_SCR_KAJR_F_gpu/final_best_params.npz; [ $A = RHONE ] && I=$B/inits/init_rhone_KAJR_F.npz
  mk 04_SCR_KAJR_${A}_F_gpu $T "$E" $I "12-16 parsimony arm $A (user OK): code_cand7jr5_flp + $E; screen first (1000 it)" 1000
  mk 04_SCR_KAJR_${A}_HO_gpu $TH "$E" $SC/04_SCR_KAJR_${A}_F_gpu/final_best_params.npz "12-16 parsimony arm $A withheld twin" 3000
  touch $J/screen_$A
done
echo "NODEPCAP_F NOAGEP_F RHONE_F NOWSEV_F NODEPCAP_HO NOAGEP_HO RHONE_HO NOWSEV_HO" >> $J/order_extra; cat $J/order_extra
cd $J; SLURM_JOB_ID=0; . ./roll.sh; for x in NODEPCAP_F RHONE_F NOWSEV_HO; do echo "$x ready=$(ready $x && echo y || echo n) blocked=$(blocked $x && echo y || echo n)"; done
squeue -u bwa386 -h -o "%i %P %j %T %R"
