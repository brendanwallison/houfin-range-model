import glob,os,re,sys
R='E:/Datasets/houfin/grid54/sandbox/ROLL'
def last(a):
    f=sorted(glob.glob(f'{R}/04_SCR_KAJR_{a}_gpu/seg*.md'),key=lambda p:int(re.search(r'seg(\d+)',p).group(1)))
    return f[-1] if f else None
def rd(p):
    t=open(p,encoding='utf-8').read(); o={}
    for k in ['leave_real_nat_juv','leave_real_nat_ad','disp_real_km_nat_juv','disp_real_km_nat_ad','lk_mean_km_juv']:
        m=re.search(r'\| '+k+r' \| ([-\d.na]+) \|',t); o[k]=m.group(1) if m else '?'
    sec=t.split('## Great Plains: habitat sinks')[1].split('##')[0]
    for era in ['1966-1993','2010-2025']:
        m=re.search(r'\| '+era+r' \| ([\d.]+) \| [\d.]+ \| ([\d.]+) \| [\d.]+ \| ([\d.]+) \|',sec)
        o['GP '+era+' land/occ/breed']='/'.join(m.groups()) if m else '?'
    return o
print('| Arm | file | '+' | '.join(['juv leave','ad leave','juv km','ad km','juv kernel km','GP sinks 66-93 l/o/b','GP sinks 10-25 l/o/b'])+' |')
for a in sys.argv[1:]:
    for s in ('F','HO'):
        p=last(f'{a}_{s}')
        if p: print(f'| {a}_{s} | {os.path.basename(p)} | '+' | '.join(rd(p).values())+' |')
