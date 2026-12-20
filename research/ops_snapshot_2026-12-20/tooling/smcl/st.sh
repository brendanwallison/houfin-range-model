B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; VR=/scratch/07980/bwa386/houfin_vi
date; squeue -u bwa386 --start -o '%i %P %j %T %M %L %S %R' </dev/null
echo == locks; for f in $J/locks/*; do [ -e "$f" ] && echo "$(basename $f) $(cat $f/who 2>/dev/null </dev/null | head -1)"; done
echo == order; head -3 $J/order_extra </dev/null
echo == refevals; for k in FM HE; do d=$VR/runs/dwns_laplace_$k; echo "$k $(ls $d 2>/dev/null </dev/null | tr '\n' ' ') :: $(tail -c 200 $d/run.log 2>/dev/null </dev/null | tr '\n' ' ')"; done
echo == herr; for t in HERRC270K02_F HERRC270S25_F HERRC270SPL0_F HERRS50REL_MF1; do d=$SCR/04_SCR_KAJR_${t}_gpu; ls $d 2>/dev/null </dev/null | tr '\n' ' '; echo " <- $t"; tail -c 300 $d/*.log 2>/dev/null </dev/null | tail -3; done
tail -3 $VR/vi.log </dev/null
