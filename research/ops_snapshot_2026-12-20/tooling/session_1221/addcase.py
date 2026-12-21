import re,sys
d=sys.argv[1]
for f in ('fd_one.sh','terms_one.sh','ro_one.sh'):
    p=f'{d}/{f}'; t=open(p,newline='').read(); out=[]
    for l in t.split('\n'):
        out.append(l)
        for a,b in (('HERRC270K02VKF1)','HERRC270K02VS0K1)'),('HERRC270K02VH10)','HERRC270K02VS0H10)'),('HERRC270SPL0K02)','HERRC270K02VS0Z)')):
            if a in l and b not in t: out.append(l.replace(a,b))
    open(p,'w',newline='').write('\n'.join(out)); print(f,[b for b in ('VS0K1)','VS0H10)','VS0Z)') if any(b in x for x in out)])
