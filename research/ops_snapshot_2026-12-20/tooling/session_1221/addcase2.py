import sys
d=sys.argv[1]
for f in ('fd_one.sh','terms_one.sh','ro_one.sh'):
    p=f'{d}/{f}'; L=open(p,newline='').read().split('\n')
    i=[n for n,l in enumerate(L) if 'HERRC270K02VS0H10)' in l]; assert len(i)==1 and 'HOUFIN_HERR_SCALE=0.1 ' in L[i[0]],f
    if not any('VS0H25)' in l for l in L): L.insert(i[0]+1,L[i[0]].replace('VS0H10)','VS0H25)').replace('HOUFIN_HERR_SCALE=0.1 ','HOUFIN_HERR_SCALE=0.25 '))
    open(p,'w',newline='').write('\n'.join(L))
p=f'{d}/ho_auto2.sh'; L=open(p,newline='').read().split('\n'); i=[n for n,l in enumerate(L) if l.strip().startswith('HERRC270SPL0K02)')][0]
assert L[i].count('HOUFIN_HERR_SCALE=0.5')==1
for a,s in (('VS0H25','0.25'),('VS0H10','0.1')):
    if not any(a+')' in l for l in L): L.insert(i+1,L[i].replace('HERRC270SPL0K02)',f'HERRC270K02{a})').replace('HOUFIN_HERR_SCALE=0.5','HOUFIN_HERR_SCALE='+s))
open(p+'.new','w',newline='').write('\n'.join(L)); print('ok')
