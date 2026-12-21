M=/scratch/07980/bwa386/houfin_cpuq/MV
for t in 02_NB1124_ENS2_HO_cpu 02_NBA05_ENS2_cpu 02_NBA05_ENS2_HO_cpu; do s=$(ls -d $M/$t/seg*/ | sort -V | tail -1); echo "$t $(basename $s)"; grep -o '"iteration": [0-9]*, "objective": [0-9.]*' $s/trace.jsonl | sed -n '1p;$p'; grep -c iteration $s/trace.jsonl; done
