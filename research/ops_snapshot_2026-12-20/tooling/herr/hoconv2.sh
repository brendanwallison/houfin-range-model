R=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in HERRC270_HO HERRC270_F FINDW05_HO HERRS50REL_HO; do d=$R/04_SCR_KAJR_${t}_gpu; s=$(ls -d $d/seg[0-9]* | grep -v log | sort -V | tail -1); f=$(ls $s/*.json 2>/dev/null | head -3 | tr '\n' ' '); echo "== $t $s : $f"; python3 - $s <<'P'
import json,sys,glob
for f in glob.glob(sys.argv[1]+'/*.json'):
    try: d=json.load(open(f))
    except Exception: continue
    print(f.split('/')[-1],{k:d[k] for k in d if any(x in k.lower() for x in ['iter','nit','stop','status','message','grad','conv','n_eval','objective']) and not isinstance(d[k],(list,dict))})
P
done
