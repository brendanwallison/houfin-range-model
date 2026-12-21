cd /scratch/07980/bwa386/houfin_cpuq/SCR
for t in HERRC270K02VS0H10R_F HERRC270K02VS0H0_F; do d=04_SCR_KAJR_${t}_gpu; echo "== $t"; ls $d
for r in $d/seg*/result.json; do echo $r; grep -E '"(gradient_l2|gradient_inf|message|iterations|nit|objective|stop[a-z_]*|success)[a-z_0-9]*"' $r | cut -c1-200; done
for g in $(ls $d/seg*.log); do echo "$g: $(grep -oE '"iteration": [0-9]+, "objective": [0-9.]+' $g | tail -3 | tr '\n' ';')"; tail -n 2 $g | cut -c1-250; done; done
grep -E 'VS0H(0|10R)_F' /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log | tail -4
