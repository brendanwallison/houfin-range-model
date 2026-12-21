"""11-20: reference-kernel fits peak above 36 GB (a 29 GB transient allocation OOM'd EallT4_HO at 6/node): cap *REF_* at 4 per node
with their own token set; other MV fits keep the 6 cap. Writes lane.sh.new."""
s = open('lane.sh').read()
old = "      *_cpu|*_MV_*|*REF_*) for k in 1 2 3 4 5 6;"
assert s.count(old) == 1, 'cap line not found'
new = ("      *REF_*) for k in 1 2 3 4; do mkdir /tmp/bwa_ref_${SLURM_JOB_ID}_$k 2>/dev/null && { rs=/tmp/bwa_ref_${SLURM_JOB_ID}_$k; break; }; done; [ -z \"$rs\" ] && continue;;   # 11-20: <= 4 reference fits per node\n"
       "      *_cpu|*_MV_*) for k in 1 2 3 4 5 6;")
open('lane.sh.new', 'w').write(s.replace(old, new)); print('ok')
