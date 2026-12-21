Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
cp -p $Q/lane.sh $Q/lane.sh.bak_preREGKCAP
python3 - $Q/lane.sh <<'P'
import sys; p = sys.argv[1]; s = open(p).read()
old = '    mkdir $Q/claims/$t 2>/dev/null || continue\n'
new = ('    # region-kernel fits (24-piece path features, ~6 GiB per array) OOM when several share a node: at most 2 per node per job\n'
       '    rs=; case $t in *REGK*|*LADDER*) for k in 1 2; do mkdir /tmp/bwa_regk_${SLURM_JOB_ID}_$k 2>/dev/null && { rs=/tmp/bwa_regk_${SLURM_JOB_ID}_$k; break; }; done; [ -z "$rs" ] && continue;; esac\n'
       '    mkdir $Q/claims/$t 2>/dev/null || { [ -n "$rs" ] && rmdir $rs; continue; }\n')
assert s.count(old) == 1; s = s.replace(old, new)
# release the slot wherever the claim is released
s = s.replace('rm -rf $Q/claims/$t; got=1; continue; fi', 'rm -rf $Q/claims/$t; [ -n "$rs" ] && rmdir $rs; got=1; continue; fi')
s = s.replace('    rm -rf $Q/claims/$t; got=1; break', '    rm -rf $Q/claims/$t; [ -n "$rs" ] && rmdir $rs; got=1; break')
assert s.count('[ -n "$rs" ] && rmdir $rs') == 3, s.count('[ -n "$rs" ] && rmdir $rs')
open(p, 'w').write(s)
P
bash -n $Q/lane.sh && echo syntax-ok; grep -n 'rs' $Q/lane.sh | cut -c1-200
