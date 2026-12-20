B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
ls $J | head -30
ls -t $J/done* 2>/dev/null | head -8
find $B/runs -maxdepth 3 -newer $J/order_extra -name "*HERRC270_HO*" 2>/dev/null | head
