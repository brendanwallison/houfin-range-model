B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc
grep -n "SIGTERM\|signal\|draws.npz\|VI_FINAL\|def final\|STOP_FILE\|stopfile" $H/vi_fit.py | head -20
grep -n "flow\|TERM\|DL\|vi_task_jr" $B/runs/jr/jr_job1.slurm 2>/dev/null | head -30; ls $B/runs/jr/
