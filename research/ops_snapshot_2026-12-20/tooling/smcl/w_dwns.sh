# w_dwns.sh: exits when anything changes for leader SMC island dwns_i1 (start, init, new stage, alert, leg exit, crash). Re-arm after each exit.
P=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/smcl/peek.sh
o0=$(ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s < $P 2>&1)
k() { echo "$1" | grep -E '^(NST|NEX|NSTART|TB) ' | tr '\n' ' '; echo "$1" | grep -c '^INIT {'; }
k0=$(k "$o0")
for i in $(seq 1 600); do sleep 600
  o=$(ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s < $P 2>&1) || { echo "SSH FAIL"; echo "$o"; exit 1; }
  echo "$o" | grep -q '^ALERT [^n]' && { echo "== ALERT"; echo "$o"; exit 0; }
  [ "$(k "$o")" != "$k0" ] && { echo "== CHANGE"; echo "$o"; exit 0; }
  echo "$o" | grep -q '^Q $' && { echo "== NO JOBS"; echo "$o"; exit 0; }
done; echo TIMEOUT; echo "$o"
