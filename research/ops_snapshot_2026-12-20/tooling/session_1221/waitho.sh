# waitho.sh ARM : wait for the auto-scorer, then compare with both references
H=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/heldout; D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
A=$1
for n in $(seq 240); do [ -s $H/${A}_HO_rc.npz ] && [ -s $H/${A}_HO_rc_rows.npz ] && break; sleep 10; done; sleep 20
for b in FINDW05 FINDWNS05; do echo "=== $A vs $b"; bash $D/vsany.sh $A $b; done
