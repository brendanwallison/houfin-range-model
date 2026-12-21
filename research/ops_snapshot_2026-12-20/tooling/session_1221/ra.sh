tail -4 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log | cut -c1-200
for t in 4FNA_F HERRC270K02VS0H0_HO FINDWNS05SW_F; do for r in /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_${t}_gpu/seg*/result.json; do [ -e $r ] && echo "$t $(grep -E '"(objective|gradient_l2|iterations|message)"' $r | tr -d '\n')"; done; done
