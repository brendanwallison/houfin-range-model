import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
s = s.replace('–\n', '–' + chr(92) + 'n')
open(p, 'w', encoding='utf-8').write(s); print('fixed', s.count('–' + chr(92) + 'n'))
