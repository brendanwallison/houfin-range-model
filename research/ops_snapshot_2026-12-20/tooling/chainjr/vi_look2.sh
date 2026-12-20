B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr
echo ==== task; cat $Q/*FINDWNS05_F*.task | cut -c1-2500
echo ==== roll dispatch; grep -n "\.task\|bash \|order_extra\|claim" $J/roll.sh | head -40
echo ==== tail in vi_fit; grep -n "TAIL" $B/hmc/vi_fit.py | head -20
echo ==== vi dir; ls /scratch/07980/bwa386/houfin_vi/runs/ | tail; ls /scratch/07980/bwa386/houfin_vi/ref/
echo ==== mf trace last; tail -2 /scratch/07980/bwa386/houfin_vi/runs/jr_mf_s1/trace.jsonl | cut -c1-400; cat /scratch/07980/bwa386/houfin_vi/runs/jr_mf_s1/result.json | cut -c1-600
