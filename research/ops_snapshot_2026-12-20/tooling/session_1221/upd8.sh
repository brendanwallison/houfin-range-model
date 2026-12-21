H=/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc
cat $H/vi_task_herr.sh
ls $H/vi*.py | head; grep -ln "cal_s" $H/vi*.py
grep -n "cal_s\|init_sd\|log_sd0\|sd0\|S0" $H/vi_run.py 2>/dev/null | head -20
