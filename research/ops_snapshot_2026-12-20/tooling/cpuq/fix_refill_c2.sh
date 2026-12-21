Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq
python3 - $Q/gpu_refill.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = 'case $t in 02_MV_*) echo a_00I00;;'
new = 'case $t in 02_MV_*|02_DEP_*_c2) echo a_00I00;;'
assert s.count(old) == 1, s.count(old); open(p, 'w').write(s.replace(old, new))
P
bash -n $Q/gpu_refill.sh && echo ok; grep -o 'case $t in 02_MV_[^)]*) echo a_00I00' $Q/gpu_refill.sh
for b in $(ls $G/pending | grep -E '^a_02_DEP_.*_c2\.sh$'); do t=${b#a_}; t=${t%.sh}; [ -e $Q/done/$t ] && continue; mv $G/pending/$b $G/pending/a_00I00_${b#a_} && echo "front $b"; done
