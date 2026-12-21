S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
while [ "$(pgrep -fc '/fd_par\.sh')" != 0 ]; do sleep 5; done
bash $S/fdseg.sh HERRC270SPL0K02 seg4 fdSPL0K02s4
