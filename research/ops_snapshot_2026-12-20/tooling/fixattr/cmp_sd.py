import json
F='E:/Datasets/houfin/grid54/sandbox/FIXATTR/'
L={a:json.load(open(F+f'rf_t_{a}_F.json'))['T'] for a in ['FIN','FINSD05','FINSD01']}
ks=[k for k in L['FIN'] if abs(L['FIN'][k])>0 or abs(L['FINSD01'][k])>0]
print('| term | FIN (SD 1.0) | SD .5 | SD .5 - FIN | SD .1 | SD .1 - FIN |'); print('|---|---|---|---|---|---|')
for k in ks: print(f"| {k} | {L['FIN'][k]:.1f} | {L['FINSD05'][k]:.1f} | {L['FINSD05'][k]-L['FIN'][k]:+.1f} | {L['FINSD01'][k]:.1f} | {L['FINSD01'][k]-L['FIN'][k]:+.1f} |")
