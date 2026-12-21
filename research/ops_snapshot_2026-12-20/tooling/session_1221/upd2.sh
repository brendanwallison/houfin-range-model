VR=/scratch/07980/bwa386/houfin_vi; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
for a in HERRS50REL HERRS50 HERRS50LO; do echo "== prep $a"; tail -4 $VR/runs/h_${a}_prep_s0/run.log | cut -c1-300; ls -la --time-style=+%H:%M $VR/ref/H_${a}_mass.npz 2>&1; ls -d $VR/runs/h_${a}_mf* 2>/dev/null; done
echo "== FL2"; cat $VR/runs/dwns_flow2_s2/result.json; echo; cat $VR/runs/dwns_flow2_s1/result.json; echo
echo "== MF3"; tail -3 $VR/runs/dwns_mf_s3/run.log | cut -c1-300; tail -1 $VR/runs/dwns_mf_s3/trace.jsonl | cut -c1-300
ls -t $J/*.log $J/logs/* 2>/dev/null | head -4
for f in $(ls -t $J/lane*log $J/*/lane*log 2>/dev/null | head -6); do echo "-- $f"; tail -4 $f; done
