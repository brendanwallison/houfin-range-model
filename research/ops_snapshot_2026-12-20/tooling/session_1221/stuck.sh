R=/scratch/07980/bwa386/houfin_cpuq/SCR; cd $R; for t in 4FNA_HO/seg2 4FNB_F/seg1; do d=04_SCR_KAJR_${t%/*}_gpu/${t#*/}; echo "== $t"; ls -l --time-sort=yes $d 2>/dev/null || ls -l $d; python3 - $d/trace.jsonl <<'P'
import json,sys
L=[]
for l in open(sys.argv[1]):
    try: L.append(json.loads(l))
    except: pass
print(len(L), list(L[-1].keys())); ob=[r.get('objective') for r in L if r.get('objective')]
print('best',min(ob),'at row',ob.index(min(ob)),'of',len(ob)); n=len(L)
for i in list(range(max(0,n-600),n,max(1,min(60,n//10))))+[n-1]: print({k:(round(v,5) if isinstance(v,float) else v) for k,v in L[i].items() if not isinstance(v,(list,dict))})
P
done
