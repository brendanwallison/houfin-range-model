SC=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRREL05_F_gpu
for s in 1 2 3 4; do echo "== seg$s"; tail -4 $SC/seg$s.log; done
tail -3 $SC/seg4/trace.jsonl | cut -c1-300
python3 -c "import json;d=json.load(open('$SC/seg4/result.json'));print({k:d[k] for k in d if k in('message','status','nit','success','converged','stop_reason')})"
