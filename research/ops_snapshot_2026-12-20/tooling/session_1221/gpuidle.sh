# Standing idle alarm (user 12-19): exit (= wake the session) when any GPU of a running claude_* job is empty (<3000 MiB) on two
# consecutive 5-min probes, or at <5% utilization on four consecutive probes (19k-coordinate VI startup = load 3 GB + compile ~15 min).
R=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/gpuidle_remote.sh
declare -A cm cu
while true; do
  out=$(ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s < $R 2>/dev/null)
  declare -A nm nu; nm=(); nu=()
  while read -r h i m u; do [ -z "$u" ] && continue; k="$h:gpu$i"
    [ "$m" -lt 3000 ] && nm[$k]=$(( ${cm[$k]:-0} + 1 ))
    [ "$u" -lt 5 ] && nu[$k]=$(( ${cu[$k]:-0} + 1 ))
  done <<< "$out"
  cm=(); cu=(); for k in "${!nm[@]}"; do cm[$k]=${nm[$k]}; done; for k in "${!nu[@]}"; do cu[$k]=${nu[$k]}; done
  hit=""; for k in "${!cm[@]}"; do [ ${cm[$k]} -ge 2 ] && hit="$hit $k(empty)"; done; for k in "${!cu[@]}"; do [ ${cu[$k]} -ge 4 ] && hit="$hit $k(0%util)"; done
  if [ -n "$hit" ]; then echo "$(date '+%F %T') IDLE GPU(S):$hit"; echo "$out"; exit 0; fi
  [ -z "$out" ] && echo "$(date '+%T') probe empty (no claude GPU jobs or ssh down)"
  sleep 300
done
