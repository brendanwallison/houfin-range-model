Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
cp -p $Q/gpu_refill.sh $Q/gpu_refill.sh.bak_prePREFIX
python3 - $Q/gpu_refill.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = '$(case $t in 0[3-7]_*) echo a;; *) echo h;; esac)'
new = '$(case $t in 0[2-7]_*|fc_06_*) echo a;; *) echo h;; esac)'
assert s.count(old) == 1, s.count(old); s = s.replace(old, new)
old2 = 'case $t in 0[3-7]_*) [ -n "$POOL" ] && [ $n -ge $MIN ] && break;; *) [ $n -ge $MIN ] && break;; esac'
new2 = 'case $t in 0[2-7]_*|fc_06_*) [ -n "$POOL" ] && [ $n -ge $MIN ] && break;; *) [ $n -ge $MIN ] && break;; esac'
assert s.count(old2) == 1, s.count(old2); s = s.replace(old2, new2)
# sort order of tasks for staging: current work (02-07, fc_06) first
old3 = "r=(p>=\"03\"&&p<=\"13\")||p==\"22\"?0:1"
if old3 in s: s = s.replace(old3, "r=(p>=\"02\"&&p<=\"07\")||p==\"fc\"?0:((p>=\"08\"&&p<=\"13\")||p==\"22\"?1:2)")
open(p, 'w').write(s)
P
bash -n $Q/gpu_refill.sh && echo ok; grep -o 'case $t in 0\[2-7\][^;]*;;' $Q/gpu_refill.sh | head -3; grep -o 'r=([^ ]*' $Q/gpu_refill.sh
