B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
O=$B/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100_HO_KA_mv_FP_jr_fin.json; ls $O >/dev/null || exit 1
python3 $B/mk_dis_ov.py $O
python3 - $O <<'PY'
import json,sys
src=sys.argv[1]; d=json.load(open(src)); n=0
def walk(x):
    global n
    if isinstance(x,dict):
        if x.get('form')=='logis': x['form']='fitlogis'; n+=1
        for v in x.values(): walk(v)
    elif isinstance(x,list):
        for v in x: walk(v)
walk(d); dst=src.replace('_fin.json','_fdep.json'); json.dump(d,open(dst,'w'),indent=1); print('fdep HO forms',n,dst)
PY
for t in FINON205_HO FINCAP05_HO FINNP05_HO FDEP05_HO HERR05_HO FINKXPIN_HO; do o=$(grep '^OV=' $Q/04_SCR_KAJR_${t}_gpu.task | cut -d'"' -f2); echo "$t $(basename $o) $([ -e $o ] && echo exists || echo MISSING)"; done
mkdir -p $J/withdrawn; ls $J | grep -i "failed.*FINON205" ; for f in $J/failed_*FINON205_HO*; do [ -e "$f" ] && mv "$f" $J/withdrawn/ && echo "moved $(basename $f)"; done
