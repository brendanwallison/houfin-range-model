import sys
p = sys.argv[1]; s = open(p).read()
for a in ["replace(' ', '\n", "habitat sinks\n", "light: 20 years\n"]:
    s = s.replace(a, a[:-1] + '\n')
open(p, 'w').write(s); print('fixed')
