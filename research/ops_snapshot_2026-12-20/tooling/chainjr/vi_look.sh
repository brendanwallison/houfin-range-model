B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
J=$B/runs/jr
echo ==== vi_task_jr; cat $B/hmc/vi_task_jr.sh
echo ==== job1 vi lines; grep -n "vi_\|flow\|mf" $J/jr_job1.slurm | head -40
echo ==== runs; ls $B/houfin_vi/runs/ | tail -20
ls $B/houfin_vi/runs/jr_mf_s1/ 2>/dev/null | head
