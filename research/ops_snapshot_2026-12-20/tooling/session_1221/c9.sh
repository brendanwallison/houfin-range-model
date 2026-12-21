D=/scratch/07980/bwa386/houfin_vi/runs/h_HERRS50REL_mf_s1
date; ls -la --time-style=+%H:%M $D
grep '^{' $D/run.log | tail -5 | cut -c1-300
grep -iE "error|Traceback|memory" $D/run.log | tail -3 | cut -c1-200
