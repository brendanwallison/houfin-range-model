import json,sys
def mk(src,dst,kind):
    d=json.load(open(src,encoding='utf-8')); dp=d['population_model']['disease_prior']
    if kind=='on2':
        assert dp['onset_gate']['duration_years']==3.0; dp['onset_gate']['duration_years']=2.0
        dp['_on2_comment']='12-18 (user): 2-yr compact onset instead of 3 (ledger 1102)'
    else:
        assert dp['mortality_ceiling']==0.22; dp['mortality_ceiling']=0.25
        dp['recovery_logit_scale']=2.0; dp['recovery_tau_log_scale']=1.0
        dp['_cap25_comment']='12-18 (user): mortality ceiling .22 -> .25 (slightly above literature) + looser recovery prior (logit sd 1->2, tau log sd .5->1); ledger 1102'
    json.dump(d,open(dst,'w',encoding='utf-8'),indent=1); print('wrote',dst)
src=sys.argv[1]
for k in ('on2','cap25'): mk(src, src.replace('_fin', '_fin'+k) if '_fin_local' in src else src.replace('_fin.json','_fin'+k+'.json'), k)
