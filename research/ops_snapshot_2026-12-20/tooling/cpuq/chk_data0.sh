B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; cd $B/runs/cpuq
eval "$(grep '^DATA0=' lane.sh)"; export D0="$DATA0"
python3 - <<'PY'
import os, sys
sys.argv = ['x', 'F5', '--dry']
exec(open('mktasks_diag.py').read().split('g = sys.argv[1]')[0])
print('DATA0 == lane.sh DATA0:', DATA0 == os.environ['D0'])
PY
