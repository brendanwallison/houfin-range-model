J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
sed -i 's/^VIDWNS_MF3 //' $J/order_extra; head -3 $J/order_extra
ssh -n c301-004 "kill 202894 202893; sleep 100; ps -eo pid,etime,args --cols 260 | grep 'timeout -s' | grep -v grep | cut -c1-220"
ls $J/locks
