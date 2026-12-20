ssh -n c301-004 "ps -eo pid,ppid,etime,args --cols 300 | grep -E 'python|roll|vi_' | grep -v grep | cut -c1-230"
