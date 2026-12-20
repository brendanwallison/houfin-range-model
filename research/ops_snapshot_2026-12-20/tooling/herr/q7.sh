SC=/scratch/07980/bwa386/houfin_cpuq/SCR; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
l=$SC/04_SCR_KAJR_HERRS50C_F_gpu/seg1.log; grep '"iteration"' $l | sed -n '1p;$p' | python3 -c "import sys,json;[print(d['iteration'],round(d['objective'],2),'gl2',round(d['grad_l2']),'gmax',round(d['grad_max'])) for d in map(json.loads,sys.stdin)]"; grep -h '"message"' $l | python3 -c "import sys,json;[print(json.loads(x)['message']) for x in sys.stdin]"
grep -h "3694103" $J/*.log | grep "START\|DONE" | tail -6 | cut -c1-120
