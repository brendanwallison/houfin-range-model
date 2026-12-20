J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
ls $J/*.sh | head -30
grep -n -iE 'perturb|DONE \(|factr|min_it|MINIT|gradient_l2' $J/roll*.sh $J/lane*.sh 2>/dev/null | head -40 | cut -c1-220
