# one probe: print "node gpu memMiB" for every GPU on every running claude_* GPU job
for l in $(squeue -u bwa386 -h -t R -o "%j|%P|%N" | grep '^claude_' | grep gpu); do
  n=$(echo $l | cut -d'|' -f3); for h in $(scontrol show hostnames $n); do
    ssh -n -o ConnectTimeout=20 $h "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits" 2>/dev/null | sed "s/^/$h /; s/,//g"
  done; done
