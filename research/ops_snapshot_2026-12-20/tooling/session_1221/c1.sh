J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; VR=/scratch/07980/bwa386/houfin_vi
date; squeue -u bwa386 -o "%i %j %T %S %e %N"
grep "2026-12-19_1[12]" $J/roll.log | tail -15 | cut -c1-260
tail -5 $VR/runs/dwns_mf_s3/run.log | cut -c1-250
tail -6 $VR/runs/h_HERRS50REL_prep_s0/run.log | cut -c1-250
ssh -n c301-003 "ps -eo pid,etime,pcpu,args --sort=-pcpu | grep -E 'python|roll|lane' | grep -v grep | head -8 | cut -c1-200"
