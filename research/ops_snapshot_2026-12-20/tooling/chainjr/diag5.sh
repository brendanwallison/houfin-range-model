squeue -j 3685198 -s -o "%.18i %.12j %.12M"
ssh -o BatchMode=yes v330-009 'ps -u bwa386 -o pid,ppid,etime,args --forest | grep -v grep | grep -E "lane|small_lane|laplace_fit|gpu_run|slurmstep|bash" | cut -c1-200' </dev/null
