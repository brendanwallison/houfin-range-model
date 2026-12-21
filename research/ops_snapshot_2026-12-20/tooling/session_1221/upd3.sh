J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; VR=/scratch/07980/bwa386/houfin_vi
grep -E "T1[01]:|1[01]:[0-9][0-9]" $J/roll.log | tail -40
tail -15 $J/relane_3685334.log
ls -la --time-style=+%H:%M $VR/runs/h_HERRS50REL_prep_s0/ $VR/ref | tail -15
grep -n "vi_prep.json\|H_\${\|ref/" /work/07980/bwa386/ls6/houfin/hmc/vi_task_herr.sh 2>/dev/null | head; ls /work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc/vi_task_herr.sh 2>/dev/null
