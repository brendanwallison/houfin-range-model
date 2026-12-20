#!/bin/bash
# item 0 (ledger 686): knot-anchored 2-seed mean -> Stage F + J200 vlFA nativeMX input (ea_post.sh NOPUSH) -> push md5 + symlink (p1_inputs.sh recipe)
set -euo pipefail
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; CORES=${1:-13-24}
E=/mnt/e/Datasets/houfin/grid54/sandbox/EARLY_ANCHOR; TAG=nib_nicomjfa_ens2ka; ENS=$E/joint_nib_nicomjfa_ka_ens2
H=bwa386@ls6.tacc.utexas.edu; SS="ssh -S /home/breallis/.ssh/cm-tacc -o BatchMode=yes"; LOG=/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/ka_inputs.log
log() { echo "$(date '+%m-%d %T') $*" | tee -a $LOG; }
if [ ! -e $ENS/Z_latent_2025.npy ]; then
  ( cd /tmp && taskset -c $CORES nice -n 10 /home/breallis/houfin/venv/bin/python $SP/nomgmt/ens_mean.py $E/ENS_ka.json $ENS $TAG $E/joint_nib_nicomjfa_ka_seed1 $E/joint_nib_nicomjfa_ka_seed2 ) >> $LOG 2>&1
  cp $E/joint_nib_nicomjfa_ka_seed1/ASSIM_DONE.json $ENS/ASSIM_DONE.json
fi
test -e $ENS/Z_latent_2025.npy && test -e $ENS/ASSIM_DONE.json; log "ens2 mean done: $(cat $E/ENS_ka.json | head -c 400)"
NOPUSH=1 bash $SP/early_anchor/ea_post.sh $TAG $ENS "12-08 corrected base: knot-anchored joint whole-span field (zjoint.py --knot_anchor end; plain mean of seeds 1-2)" $CORES >> $LOG 2>&1 || { log "ea_post FAILED"; exit 1; }
dn=J200_established1951_vlFA_nativeMX_v2_$TAG; O=/mnt/e/Datasets/houfin/grid54/inputs_shape/$dn; SC=/scratch/07980/bwa386/houfin_inputs/$dn
test -e $O/metadata.pkl; log "local input $O: $(grep -a VALIDATE $LOG | tail -1)"
rsync -aL -e "$SS" $O/ $H:$SC/ </dev/null
( cd $O && find -L . -type f | sort | xargs md5sum ) > $E/md5_$dn.txt; $SS $H "cd $SC && find . -type f | sort | xargs md5sum" </dev/null > $E/md5_${dn}_tacc.txt
cmp -s $E/md5_$dn.txt $E/md5_${dn}_tacc.txt || { log "INPUT MD5 MISMATCH"; exit 1; }
$SS $H "ln -sfn $SC /work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/$dn" </dev/null
log "INPUT DONE $dn (local $O; TACC $SC, md5 OK); no finch fit queued"
