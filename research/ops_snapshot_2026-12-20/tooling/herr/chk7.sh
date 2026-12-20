d=/scratch/07980/bwa386/houfin_vi/runs/dwns_mf_s3; ls $d; tail -5 $d/run.log | cut -c1-300
for f in $d/*.json; do echo "-- $f"; python3 -c "import json;d=json.load(open('$f'));print({k:v for k,v in d.items() if not isinstance(v,(list,dict))})" | cut -c1-700; done
