for p in selfwatch gpuidle ro_loop ho_auto2 resub_loop w_dwns fd_par; do echo "$p $(pgrep -fc "/$p\.sh")"; done
