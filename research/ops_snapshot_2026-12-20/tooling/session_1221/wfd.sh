X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
for n in $(seq 100); do [ "$(pgrep -fc '/fd_par\.sh')" = 0 ] && break; sleep 5; done
/home/breallis/houfin/venv/bin/python -c "
import json
for i in range(3):
    j=json.load(open('$X/rf_fdS0H10s1_%d.json'%i)); print(i,list(j),str(j.get('fd_missing')))
    for k,v in j.get('fd',{}).items():
        top=sorted(((a,b) for a,b in v.items() if a!='total'),key=lambda x:-abs(x[1]))[:4]
        print(k,round(v['total']),[(a,round(b)) for a,b in top])"
tail -4 $X/log_fdS0H10s1_0.txt | cut -c1-300
