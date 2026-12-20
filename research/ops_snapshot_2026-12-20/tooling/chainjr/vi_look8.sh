B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
cat $B/runs/cpuq/gpu_run.sh
grep -n "environ\[" $B/hmc/vi_fit.py $B/hmc/vi_prep_mass.py | head -20
grep -n "VI_CKPT\|VI_BUDGET\|budget" $B/hmc/vi_fit.py | head -8
cat /scratch/07980/bwa386/houfin_vi/runs/jr_flow2_s1/result.json 2>/dev/null | head -c 400; tail -1 /scratch/07980/bwa386/houfin_vi/runs/jr_flow2_s1/trace.jsonl | head -c 300
cat $B/runs/jr/order_extra
