B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; O=$B/refit1202/finch/scr/ov
python3 - $O <<'PY'
import json,sys
O=sys.argv[1]+'/OV_SCR_ddLw_c22_litad100_'
def flat(d,p=''):
    r={}
    for k,v in d.items():
        if isinstance(v,dict): r.update(flat(v,p+k+'.'))
        else: r[p+k]=v
    return r
L=lambda s:json.load(open(O+s+'.json'))
F3,F1,H3=L('KA_mv_FP_jr_finspl0k02'),L('KA_mv_FP_jr_finkf1'),L('HO_KA_mv_FP_jr_finspl0k02')
def diff(a,b):
    a,b=flat(a),flat(b); return {k:(a.get(k),b.get(k)) for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)}
d=diff(F3,F1); print('F k3->k1',d)
def setk(o):
    n=0
    for k,v in o.items():
        if isinstance(v,dict): n+=setk(v)
        elif k=='aggregation_k': o[k]=1.0; n+=1
    return n
print('set',setk(H3)); json.dump(H3,open(O+'HO_KA_mv_FP_jr_finkf1.json','w'),indent=1)
print('HO k3->k1',diff(L('HO_KA_mv_FP_jr_finspl0k02'),L('HO_KA_mv_FP_jr_finkf1')))
print('F->HO',{k:str(v)[:120] for k,v in diff(F1,L('HO_KA_mv_FP_jr_finkf1')).items()})
PY
s=$Q/04_SCR_KAJR_HERRC270SPL0K02_HO_gpu.task; t=$Q/04_SCR_KAJR_HERRC270K02VS0K1_HO_gpu.task
sed -e '1s|.*|# 12-21 VS0K1 HO = withheld twin of the unsmoothed four-field model with Allee k fixed 1; start = own F final|' -e 's/HO_KA_mv_FP_jr_finspl0k02/HO_KA_mv_FP_jr_finkf1/' -e 's/HERRC270SPL0K02/HERRC270K02VS0K1/g' $s > $t; cp $t $J/staged/; bash -n $t && diff $s $t | grep '^>' | cut -c1-220
grep -c ZSMOOTH $t
cp $J/order_extra $J/order_extra.bak_1221j; sed -i '1s/HERRC270SPL0K02_HO HERRC270K02VZS5_F /HERRC270SPL0K02_HO HERRC270K02VS0K1_HO HERRC270K02VZS5_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-150
