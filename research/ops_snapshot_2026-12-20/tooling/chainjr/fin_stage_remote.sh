B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov; S=$B/inits/fin_stage
module load python3 >/dev/null 2>&1
[ -d $B/code_cand7jr5_fin ] || cp -r $B/code_cand7jr5_fls $B/code_cand7jr5_fin
cp $S/age_priors.py $S/age_forward.py $B/code_cand7jr5_fin/src/model/; cp $S/laplace_fit_diag.py $B/code_cand7jr5_fin/research/exp/invasion_sandbox/
cd $B/code_cand7jr5_fin; md5sum src/model/age_priors.py src/model/age_forward.py research/exp/invasion_sandbox/laplace_fit_diag.py | cut -c1-8
cp $S/init_fin_KAJR.npz $B/inits/init_fin_KAJR.npz
python3 - <<'PY'
import json
D='/work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/'
def tab(o): return o['population_model']['learned_kernel']['table']
for h in ('', 'HO_'):
    base=json.load(open(D+f'OV_SCR_ddLw_c22_litad100_{h}KA_mv_FP_jr_lf.json')); lt=json.load(open(D+f'OV_SCR_ddLw_c22_litad100_{h}KA_mv_FP_jr_lt.json'))
    o=json.load(open(D+f'OV_SCR_ddLw_c22_litad100_{h}KA_mv_FP_jr_both.json'))
    lk=o['population_model']['learned_kernel']; print(h, 'both table', lk['table'], 'lt table', tab(lt), 'lt lk keys', sorted(lt['population_model']['learned_kernel']))
    lk['table']=tab(lt); lk.pop('log_floor',None)
    for k in ('log_floor',):
        assert k not in lt['population_model']['learned_kernel']
    o['population_model']['_fin_comment']='12-17 FIN (user 12-17): BOTH (n50 + founders slightly free) + native kernel shape (HOUFIN_NATK_SHAPE) + log-domain table + NO_DEPCAP/NO_AGEPRIOR/DROP_DEAD'
    json.dump(o,open(D+f'OV_SCR_ddLw_c22_litad100_{h}KA_mv_FP_jr_fin.json','w'),indent=1); print('wrote',h)
PY
