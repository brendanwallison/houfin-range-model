import sys
s = open(sys.argv[1]).read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
R("# c2move4.sh (12-08 = c2move3.sh", "# c2move5.sh (12-08 late = c2move4 + LENT GPUs: the coordinator is chosen at the leg end among running claude_* slots NOT listed in\n#   runs/final/lent_nodes (GPU lent to the mode refits), most time left first; lent nodes never join the roster; if no slot is free it waits.)\n# c2move4.sh (12-08 = c2move3.sh")
R("# Usage: c2move4.sh NEWCNODE", "# Usage: c2move5.sh   (no argument: coordinator chosen at the leg end)")
R("L=$F/c2one_switch.log; log() { echo \"$(date '+%m-%d %T') move4: $*\" >> $L; }\nNC=${1:?new coordinator}",
  "L=$F/c2one_switch.log; log() { echo \"$(date '+%m-%d %T') move5: $*\" >> $L; }\nLENT=$F/lent_nodes; lent() { [ -f $LENT ] && grep -qx \"$1\" $LENT; }")
R('log "armed (leg-end trigger): when the current leg ends, restart with pws10 on $NC; roster built then"',
  'log "armed (leg-end trigger): when the current leg ends, restart with pws10 on the best non-lent slot; roster built then (lent: $(cat $LENT 2>/dev/null | tr \'\n\' \' \'))"')
R('NJ=$(squeue -u $USER -h -t R -w $NC -o %i | head -1); [ -n "$NJ" ] || { log "no running job on $NC; abort (old leg keeps running)"; exit 2; }',
  '''pick() { squeue -u $USER -h -t R -o "%N %i %L %j" | grep ' claude_' | while read -r n i l j; do lent $n && continue
    s=$(echo $l | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }')
    [ "${s:-0}" -ge 5400 ] && echo "$s $n $i"; done | sort -rn | head -1; }
read -r _s NC NJ < <(pick)
while [ -z "$NC" ]; do log "no non-lent slot with >= 1.5 h; waiting"; sleep 120; read -r _s NC NJ < <(pick); done''')
R('  [ "$node" = "$NC" ] && continue\n', '  [ "$node" = "$NC" ] && continue\n  lent $node && { log "skip lent $node"; continue; }\n')
open(sys.argv[2], 'w').write(s); print('ok')
