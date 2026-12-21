O=/work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_fin.json
python3 -c "
import json;d=json.load(open('$O'))
def f(x,p=''):
  if isinstance(x,dict):
    for k,v in x.items():
      if any(s in k.lower() for s in ['readout','split','rank','manifold','field','amp']): print(p+k, json.dumps(v)[:200])
      f(v,p+k+'.')
f(d)"
grep -n "SPLIT_READOUT" /work/07980/bwa386/ls6/houfin/research/takeover_claude/code_cand7jr5_finherr/research/age_handoff/src/model/*.py | head -12
