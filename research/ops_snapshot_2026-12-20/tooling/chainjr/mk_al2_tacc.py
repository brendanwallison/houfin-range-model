import json
ovd='/work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/'
d=json.load(open(ovd+'OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json')); pm=d['population_model']; ps=pm['pinned_sites']
assert abs(ps['n50_raw']+3.756179450393213)<1e-12 and abs(pm['capacity_floor_internal']-0.011551952317975496)<1e-15, (ps,pm['capacity_floor_internal'])
ps['n50_raw']=-3.0514135951980825; pm['capacity_floor_internal']=0.023103904635950998
pm['_al2_comment']='12-14 doubled-Allee arm (user approved): n50 2x pinned (route counts .0231 -> .0462), capacity floor doubled to keep 10 x n50.'
json.dump(d,open(ovd+'OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_al2.json','w'),indent=2); print('overlay ok', ps, pm['capacity_floor_internal'])
