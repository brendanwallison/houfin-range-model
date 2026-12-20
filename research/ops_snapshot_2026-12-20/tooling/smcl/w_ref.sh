# waits for both leader reference-comparison evals (or a FAILED marker), then pulls draws + results to VI_DWNS
c='VR=/scratch/07980/bwa386/houfin_vi/runs; for k in FM HE; do d=$VR/dwns_laplace_$k; echo "$k $( [ -f $d/result.json ] && echo done || echo no) $( [ -f $d/FAILED ] && echo FAILED ) $(tail -c 150 $d/run.log 2>/dev/null | tr "\n" " ")"; done'
for i in $(seq 1 120); do
  o=$(ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "$c" 2>&1)
  echo "$o" | grep -q FAILED && { echo "$o"; exit 1; }
  [ $(echo "$o" | grep -c ' done') -eq 2 ] && break; sleep 300
done; echo "$o"
for k in FM HE; do mkdir -p /mnt/e/Datasets/houfin/grid54/sandbox/VI_DWNS/dwns_laplace_$k
  scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_vi/runs/dwns_laplace_$k/{result.json,draws.npz} /mnt/e/Datasets/houfin/grid54/sandbox/VI_DWNS/dwns_laplace_$k/; done; echo PULLED
