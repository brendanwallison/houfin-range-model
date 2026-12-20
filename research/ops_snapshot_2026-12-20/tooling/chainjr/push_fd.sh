B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
cd $B && tar xzf finfd.tgz && rm finfd.tgz && md5sum code_cand7jr5_finfd/src/model/age_forward.py code_cand7jr5_finfd/src/model/age_priors.py code_cand7jr5_finfd/research/exp/invasion_sandbox/natal_lik.py code_cand7jr5_finfd/research/exp/invasion_sandbox/laplace_fit_diag.py | cut -c1-8 | tr '\n' ' '; echo
O=$B/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_fin.json; N=${O%_fin.json}_fdep.json
python3 - "$O" "$N" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); n=0
def walk(x):
    global n
    if isinstance(x,dict):
        if x.get('form')=='logis': x['form']='fitlogis'; n+=1
        for v in x.values(): walk(v)
    elif isinstance(x,list):
        for v in x: walk(v)
walk(d); json.dump(d,open(sys.argv[2],'w'),indent=1); print('fitlogis forms set:',n)
PY
