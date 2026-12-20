import sys
s = open(sys.argv[1]).read()
a = s.index("while [ $(grep -cE"); b = s.index('log "leg ended; restarting"')
s = s[:a] + 'log "immediate restart (a new slot started; lent nodes excluded)"\n' + s[b:]
s = s.replace("move5: ", "movenow: ").replace("# c2move5.sh (", "# c2move_now.sh = c2move5.sh without the leg-end wait (restart at once). (", 1)
open(sys.argv[2], 'w').write(s); print('ok')
