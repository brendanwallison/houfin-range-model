Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
cp -p $Q/gpu_refill.sh $Q/gpu_refill.sh.bak_preLKGPU
python3 - $Q/gpu_refill.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = 'case $t in *REGK*|*LADDER*) continue;; esac'
new = 'case $t in 02_LK_*) ;; *REGK*|*LADDER*) continue;; esac'
assert s.count(old) == 1, s.count(old); open(p, 'w').write(s.replace(old, new))
P
bash -n $Q/gpu_refill.sh && echo refill-ok; grep -o 'case $t in 02_LK_[^;]*;; \*REGK[^;]*;; esac' $Q/gpu_refill.sh
if squeue -u bwa386 -n claude_cpuq -h -t R | grep -q .; then echo "pool running: lane.sh order unchanged"; else
  cp -p $Q/lane.sh $Q/lane.sh.bak_preNUCALDEMOTE
  python3 - $Q/lane.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = "r=(p>=\"02\"&&p<=\"07\")||p==\"fc\"?0:((p>=\"08\"&&p<=\"13\")||p==\"22\"?1:2); print r\" \"$0}'"
new = "r=(p>=\"02\"&&p<=\"07\")||p==\"fc\"?0:((p>=\"08\"&&p<=\"13\")||p==\"22\"?1:2); if (n ~ /^02_NUCAL_(LADDER|REGK)/) r=3; print r\" \"$0}'"
assert s.count(old) == 1, s.count(old); open(p, 'w').write(s.replace(old, new))
P
  bash -n $Q/lane.sh && echo lane-ok; grep -o 'if (n ~ [^)]*) r=3' $Q/lane.sh
fi
