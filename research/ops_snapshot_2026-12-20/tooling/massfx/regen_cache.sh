#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; F=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits; cd $SP
export FF_CORES=20-31 FF_THREADS=12
bash finalfig_lean/run.sh readout.py --map > $SP/massfx/regen_MAP.log 2>&1; echo MAP rc $?
export FF_OVERLAY=$SP/screen/ov/OV_SCR_ddLw_c22_litad100_KA_local.json
FF_CODE=$SP/code_refit1202scrresddlg_cand2 bash finalfig_lean/run.sh readout.py --params $F/KA_F/best_params.npz --label KA_F > $SP/massfx/regen_KA_F.log 2>&1; echo KA_F rc $?
export FF_CODE=$SP/code_cand3 HOUFIN_PSI_ANNUAL=1 HOUFIN_ADULT_RES_RHOINIT=0.2 HOUFIN_LEAVE_REF=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/leave_ref_KA_F.npz
bash finalfig_lean/run.sh readout.py --params $F/KA_B1_F/best_params.npz --label KA_B1_F > $SP/massfx/regen_KA_B1_F.log 2>&1; echo B1 rc $?
HOUFIN_LEAVE_REAL=1 HOUFIN_PRES_K_BBS=1 bash finalfig_lean/run.sh readout.py --params $F/KA_A1A7B1_F/best_params.npz --label KA_A1A7B1_F > $SP/massfx/regen_KA_A1A7B1_F.log 2>&1; echo A1A7B1 rc $?
grep -h ' done ' $SP/massfx/regen_*.log
