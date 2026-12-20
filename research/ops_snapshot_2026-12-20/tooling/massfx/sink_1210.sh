SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; F=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits
cd $SP
one() { ( . $SP/screen/armcfg.sh; armcfg $1; export FF_CODE=$SCR_CODE FF_OVERLAY=$OVL FF_CORES=$2 FF_THREADS=6; bash finalfig_lean/run.sh readout.py --params $F/$1/best_params.npz --label $1 > $SP/massfx/regen_$1.log 2>&1; echo "$1 rc $?" ) }
one KA_MVA1B1RDw_F 13-18 & one KA_MVA1B1D_F 19-24 & one KA_MVA1B1Rc_F 25-30 & wait
/home/breallis/houfin/venv/bin/python massfx/status_table_args.py "MAP=CAND2 (paper)" "KA_MVA1B1_F=candidate" "KA_MVA1B1Rc_F=cand + ratio A" "KA_MVA1B1D_F=cand + strong order B" "KA_MVA1B1RDw_F=cand + weak A+B"
echo SINK_DONE
