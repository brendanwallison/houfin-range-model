B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
scontrol show job 3696288 </dev/null | grep -E 'StdOut|Command'
O=$(scontrol show job 3696288 </dev/null | grep -oP 'StdOut=\K\S+'); tail -40 $O | cut -c1-260
for p in 1184539 1186075; do ssh -o BatchMode=yes c301-003 "tr '\0' ' ' </proc/$p/cmdline | grep -oE -- '--(outdir|init_params|out)[ =][^ ]+'" </dev/null; done
