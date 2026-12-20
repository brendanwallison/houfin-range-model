B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; G=$Q/tasks_gpu; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov
module load python3 >/dev/null 2>&1
for h in '' HO_; do python3 - $OVD/OV_SCR_ddLw_c22_litad100_${h}KA_mv_FP_jr_amp5c.json $OVD/OV_SCR_ddLw_c22_litad100_${h}KA_mv_FP_jr_amp5l.json <<'PY'
import json,sys
o=json.load(open(sys.argv[1]))
def find(d):
    if isinstance(d,dict):
        if 'field_corr' in d: return d['field_corr']
        for v in d.values():
            r=find(v)
            if r is not None: return r
fc=find(o); p=fc['pairwise']
assert fc['deviation_sd_fields']==[.5,.5,.5,.5] and p['default_target']==.95 and p['h_floor']['default_target']==.98 and not p['targets'] and not p['h_floor']['targets']
p['default_target']=.895; p['h_floor']['default_target']=.915
fc['_amp5l_comment']='12-17 AMP5L (user 12-17, the intended AMP5C): amplitudes .5 on all four fields; every pairwise target lowered to capacity level .895, every field-vs-H floor to .915 (sd .03)'
json.dump(o,open(sys.argv[2],'w'),indent=1); print('wrote',sys.argv[2])
PY
done
for s in F HO; do sed -e 's#_jr_amp5c.json#_jr_amp5l.json#' -e 's#04_SCR_KAJR_AMP5C_#04_SCR_KAJR_AMP5L_#g' -e '1i # 12-17 AMP5L (user 12-17): amplitudes .5 + all correlation targets lowered to the capacity level (.895 pairwise, .915 vs H); AMP5C had raised capacity instead (built backwards)' $G/04_SCR_KAJR_AMP5C_${s}_gpu.task > $G/04_SCR_KAJR_AMP5L_${s}_gpu.task
 bash -n $G/04_SCR_KAJR_AMP5L_${s}_gpu.task && grep "^OV\|^INIT\|^RUNDIR" $G/04_SCR_KAJR_AMP5L_${s}_gpu.task; done
echo "AMP5L_F AMP5L_HO" >> $J/order_extra; cat $J/order_extra
cd $J && sbatch rolldev.slurm 2>&1 | tail -1
