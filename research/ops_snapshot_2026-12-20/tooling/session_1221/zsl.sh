for v in ZS5 ZS11; do d=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02V${v}_F_gpu/seg1; echo "== $v"; ls -la $d | tail -n +4; tail -2 $d/trace.jsonl 2>/dev/null | cut -c1-250; done
