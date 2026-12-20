ps -eo pid,psr,pcpu,etime,args --sort=-pcpu | head -3 | cut -c1-300
for p in $(pgrep -f venv/bin/python); do taskset -cp $p; done
