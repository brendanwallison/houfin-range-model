X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
for n in $(seq 110); do c=$(grep -l '"hours"' $X/rf_${1:-fdS0K1s1}_[012].json 2>/dev/null | wc -l); [ $c = 3 ] && break; sleep 5; done
/home/breallis/houfin/venv/bin/python -c "
import json
for i in range(3):
    j=json.load(open('$X/rf_${1:-fdS0K1s1}_%d.json'%i))
    for k,v in j.get('fd',{}).items(): print(k,round(v['total'],1),[(a,round(b)) for a,b in sorted(((a,b) for a,b in v.items() if a!='total'),key=lambda x:-abs(x[1]))[:3]])"
