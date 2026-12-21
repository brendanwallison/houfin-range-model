S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$S/fixattr; E=/mnt/e/Datasets/houfin/grid54/sandbox; P=$E/ROLL/fdpts/HERRC270K02VS0H25_HO_prov.npz; SC=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H25_HO_gpu
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:$SC/seg1/best_params.npz $P || exit 1
ssh -n -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "tail -1 $SC/seg1/trace.jsonl" | grep -oE '"(iteration|objective|gradient[a-z_0-9]*)": [0-9.e+-]+' | tr '\n' ' '; echo
l=$(grep -E '^ *HERRC270K02VS0H25\)' $D/ho_auto2.sh); l=${l#*)}; l=${l%;;}; eval "$l"; echo "tree $C overlay $O"; echo "$X"
HO_OV=$O HO_CORES=8-11,13-31 HO_THREADS=20 bash $D/hojob_arm.sh HERRC270K02VS0H25P_HO_rc $P $C "$X" 2>&1 | tail -3
for b in FINDW05 FINDWNS05; do echo "=== vs $b"; bash $D/vsany.sh HERRC270K02VS0H25P $b; done
