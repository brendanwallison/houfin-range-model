SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
for t in SPL0K02 K02VZS5; do d=$SCR/04_SCR_KAJR_HERRC270${t}_F_gpu; echo "== $t"; ls $d; for s in 2 3; do [ -f $d/seg$s.log ] && { echo "-- seg$s"; grep -iE 'iter|it ' $d/seg$s.log | awk 'NR%60==0' | tail -14 | cut -c1-160; tail -3 $d/seg$s.log | cut -c1-300; }; done; done
python3 - <<'PY'
import json,glob
for f in sorted(glob.glob('/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270*K02*_F_gpu/seg*/result.json')):
    j=json.load(open(f)); print(f.split('KAJR_')[1], {k:j[k] for k in j if any(s in k.lower() for s in ('l2','nit','objective','fun','loss','message','best')) and not isinstance(j[k],(dict,list))})
PY
sed -n 1,200p $B/runs/cpuq/plan2.py | head -90
squeue -u bwa386 --start -o "%i %j %T %S"
