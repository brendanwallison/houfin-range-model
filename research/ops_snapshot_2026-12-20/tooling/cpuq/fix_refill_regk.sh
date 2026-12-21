Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
cp -p $Q/gpu_refill.sh $Q/gpu_refill.sh.bak_preLADDER
python3 - $Q/gpu_refill.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = 'case $t in *REGK_BBL*) continue;; esac'
new = 'case $t in *REGK*|*LADDER*) continue;; esac   # region-kernel fits: CPU lanes only (24-piece arrays OOM at the GPU mem fraction)'
assert s.count(old) == 1; open(p, 'w').write(s.replace(old, new))
P
bash -n $Q/gpu_refill.sh && echo ok; grep -o 'case .t in \*REGK[^;]*;; esac' $Q/gpu_refill.sh
