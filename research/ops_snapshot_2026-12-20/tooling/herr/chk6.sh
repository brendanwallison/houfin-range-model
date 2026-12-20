VR=/scratch/07980/bwa386/houfin_vi/runs; ls $VR | grep -i dwns
for d in $VR/*DWNS*MF3* $VR/*dwns*mf3* $VR/*DWNS*mf*3*; do [ -d $d ] && { echo "== $d"; ls $d; tail -4 $d/run.log; cat $d/*summary*.json 2>/dev/null | head -c 800; }; done
