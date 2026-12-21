"""11-19: cap memory-heavy MV fits at 8 per pool node (c302-006 hit 238/250 GB with 10 fits; one OOM). Writes lane.sh.new; caller mv's it
into place atomically (running lanes keep the old inode)."""
p = 'lane.sh'; s = open(p).read()
old = """*REGK*|*LADDER*) for k in 1 2; do mkdir /tmp/bwa_regk_${SLURM_JOB_ID}_$k 2>/dev/null && { rs=/tmp/bwa_regk_${SLURM_JOB_ID}_$k; break; }; done; [ -z "$rs" ] && continue;; esac"""
assert s.count(old) == 1, 'cap line not found'
new = old.replace(';; esac', """;;
      *_cpu|*_MV_*|*REF_*) for k in 1 2 3 4 5 6 7 8; do mkdir /tmp/bwa_mv_${SLURM_JOB_ID}_$k 2>/dev/null && { rs=/tmp/bwa_mv_${SLURM_JOB_ID}_$k; break; }; done; [ -z "$rs" ] && continue;; esac   # 11-19: <= 8 MV fits per node (~24 GB each)""")
open('lane.sh.new', 'w').write(s.replace(old, new)); print('wrote lane.sh.new')
