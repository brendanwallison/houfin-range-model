import sys
for p in sys.argv[1:]:
    s = open(p).read()
    a = "for d in $G/mvlock_${NC}_*; do [ -d \"$d\" ] && grep -qE '^holder_c2|^c2one' $d/who 2>/dev/null && rm -rf $d; done\n"
    assert s.count(a) == 1, p
    b = a + ("RJ=\" $(squeue -u $USER -h -t R -o %i | tr '\n' ' ') \"   # 12-09: set aside locks whose owning job is not running (stale VI lock stalled O 3.7 h)\n"
             "for d in $G/mvlock_${NC}_*; do [ -d \"$d\" ] || continue; j=$(awk '{print $2}' $d/who 2>/dev/null)\n"
             "  case \"$RJ\" in *\" $j \"*) ;; *) mv $d $G/stale_$(basename $d)_$(date +%m%d%H%M); log \"stale lock $(basename $d) ($(cat $G/stale_$(basename $d)_* 2>/dev/null | head -1)) set aside\";; esac; done\n")
    open(p, 'w').write(s.replace(a, b)); print('patched', p)
