X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; date; ls -la $X/rf_fdSPL0K02s3* 
ps -eo pid,etime,pcpu,args --sort=-pcpu | awk '$3>20' | grep -oE '^ *[0-9]+ +[0-9:]+ +[0-9.]+|run_[A-Za-z0-9_]+|fdSPL[A-Za-z0-9_]+' | head -20
ls -t $X/*fdSPL0K02s3*; tail -c 500 $(ls -t $X/*fdSPL0K02s3_0*log* 2>/dev/null | head -1)
