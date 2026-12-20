J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
squeue -u bwa386 -o "%.10i %.12P %.20j %.8T %.10M %.10L %R" | grep -v pf_fit
ls $J/locks/; for d in $J/locks/*; do echo "$(basename $d): $(cat $d/who 2>/dev/null)"; done
head -3 $J/order_extra
ls $J/done 2>/dev/null | grep -iE "C270|VIH|VIDWNS" | tail
