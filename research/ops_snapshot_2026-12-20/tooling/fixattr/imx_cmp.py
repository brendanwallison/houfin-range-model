import json, sys
O = 'E:/Datasets/houfin/grid54/sandbox/FIXATTR/'
base = json.load(open(O + 'rf_' + sys.argv[1] + '.json'))['T']
for tag in sys.argv[2:]:
    try:
        T = json.load(open(O + 'rf_' + tag + '.json'))['T']
    except FileNotFoundError:
        continue
    print('==', tag, 'vs', sys.argv[1])
    for k in base:
        d = T[k] - base[k]
        print(f"  {k:15s} {base[k]:14.4f} {T[k]:14.4f} {d:+12.4f} {'better' if d < -1e-3 else 'worse' if d > 1e-3 else 'same'}")
