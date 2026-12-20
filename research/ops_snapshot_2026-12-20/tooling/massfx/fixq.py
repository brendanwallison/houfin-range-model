import sys
p = sys.argv[1]; s = open(p, encoding='utf-8').read()
NL = chr(10); Q = chr(39)
s = s.replace('Great Plains.' + NL + Q, 'Great Plains.' + Q + ' + chr(10) + ' + Q)
s = s.replace('cap[:_i].rstrip() + ' + Q + NL + Q, 'cap[:_i].rstrip() + chr(10)')
open(p, 'w', encoding='utf-8').write(s); print('fixed')
