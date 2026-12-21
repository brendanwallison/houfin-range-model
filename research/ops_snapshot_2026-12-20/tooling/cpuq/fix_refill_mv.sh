Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq
cp -p $Q/gpu_refill.sh $Q/gpu_refill.sh.bak_preMV
python3 - $Q/gpu_refill.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = '$(case $t in 0[2-7]_*|fc_06_*) echo a;; *) echo h;; esac)'
new = '$(case $t in 02_MV_*) echo a_00I00;; 0[2-7]_*|fc_06_*) echo a;; *) echo h;; esac)'
assert s.count(old) == 1, s.count(old); open(p, 'w').write(s.replace(old, new))
P
bash -n $Q/gpu_refill.sh && echo ok; grep -o 'case $t in 02_MV_[^)]*) echo a_00I00' $Q/gpu_refill.sh
for b in $(ls $G/pending | grep -E '^[a-z]_02_MV_'); do mv $G/pending/$b $G/pending/a_00I00_${b#?_} && echo "front ${b#?_}"; done
ls $Q/tasks $Q/tasks_gpu 2>/dev/null | grep -c '^02_MV_'
