#!/bin/bash
# corrected base (knot fix only) overlays + GPU task files, from the CAND2 ones (run on the TACC login node)
set -euo pipefail
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; OVD=$B/refit1202/finch/scr/ov; T=$B/runs/cpuq/tasks_gpu
OLD=/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa_ens2\"
NEW=/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa_ens2ka\"
for s in "" _HO; do
  src=$OVD/OV_SCR_ddLw_c22_litad100$s.json; dst=$OVD/OV_SCR_ddLw_c22_litad100${s}_KA.json
  [ $(grep -c "$OLD" $src) -eq 1 ] || { echo "input_dir not unique in $src"; exit 1; }
  sed "s|$OLD|$NEW|" $src > $dst; grep -c "$NEW" $dst
done
mk() {  # mk SRC_TASK NEW_TASK OV INIT RUNDIR
  sed -e "s|^OV=.*|OV=\"$3\"|" -e "s|^INIT=.*|INIT=\"$4\"|" -e "s|^RUNDIR=.*|RUNDIR=\"$5\"|" -e "1s|^|# 12-08 corrected base = CAND2 + knot-anchored calibration field (ledger 686/694); warm start from the CAND2 MAP\n|" $T/$1.task > $T/$2.task
  grep -E '^(OV|INIT|RUNDIR|MAXIT)=' $T/$2.task
}
S=/scratch/07980/bwa386/houfin_cpuq/SCR
mk 04_SCR_CAND2_F_gpu 04_SCR_KA_F_gpu $OVD/OV_SCR_ddLw_c22_litad100_KA.json $S/04_SCR_CAND2_F_gpu/seg1/best_params.npz $S/04_SCR_KA_F_gpu
mk 04_SCR_CAND2_HO_gpu 04_SCR_KA_HO_gpu $OVD/OV_SCR_ddLw_c22_litad100_HO_KA.json $S/04_SCR_CAND2_HO_gpu/seg1/best_params.npz $S/04_SCR_KA_HO_gpu
ls -la $S/04_SCR_CAND2_F_gpu/seg1/best_params.npz $S/04_SCR_CAND2_HO_gpu/seg1/best_params.npz
