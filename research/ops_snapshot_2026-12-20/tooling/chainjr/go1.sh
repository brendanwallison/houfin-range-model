B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; JR=$B/runs/jr
printf '12-14 13:10 READY: user go-ahead 12-14; writer identity gate passed (off2 byte-identical, all-four-on f 208,607.17); stage_jr md5 all match; mk_jr rc 0\nsmoke eval runs as job 1 step 0\n' > $JR/READY
scontrol hold 3674864 3674865 3676785 3676786; echo "hold rc $?"
sbatch --time=15:00:00 --time-min=10:00:00 $JR/jr_job1.slurm
sleep 5; squeue -u bwa386 -o "%.10i %.16j %.8T %.10L %.20R %.20S"
