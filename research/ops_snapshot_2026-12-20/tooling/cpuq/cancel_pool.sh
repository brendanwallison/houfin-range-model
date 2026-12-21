scancel 3614045 && echo "cancelled 3614045 (pending empty pool job)"
scancel 3613706 && echo "cancelled 3613706 (running pool job; its three fits now run from snapshots on GPU)"
sleep 5; squeue -u bwa386 -o '%.10i %.14j %.10P %.8T %.5D %R'
