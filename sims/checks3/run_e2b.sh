#!/bin/bash
# Experiment 2, second batch: (H) feed 20000 sweeps then leave alone; (I) nudge strength kappa = c^2 = 1 (the value
# the exponential clock law needs) and 0.5; extra seeds.   args: N T0 D c ch kappa feed sweeps mode seed cloudN prefix [feed_stop] [v0] [Rd]
cd ../checks3
./e2 97 2000 0.2 1 1 0.05 1 80000 2 1 0 out/e2_stopfeed 20000 > out/e2_stopfeed.txt
./e2 97 2000 0.2 1 1 0.05 1 80000 2 3 0 out/e2_stopfeed_seed3 20000 > out/e2_stopfeed_seed3.txt
./e2 97 2000 0.2 1 1 0.05 1 80000 0 1 0 out/e2_stopfeed_mode0 20000 > out/e2_stopfeed_mode0.txt
for s in 1 2 3; do ./e2 97 2000 0.2 1 1 1.0 1 40000 2 $s 0 out/e2_kappa1_seed$s > out/e2_kappa1_seed$s.txt; done
./e2 97 2000 0.2 1 1 0.5 1 40000 2 1 0 out/e2_kappa0.5 > out/e2_kappa0.5.txt
./e2 97 8000 0.2 1 1 1.0 1 160000 2 1 0 out/e2_kappa1_T0_8000 > out/e2_kappa1_T0_8000.txt
./e2 97 2000 0.2 1 1 1.0 1 80000 2 1 0 out/e2_kappa1_stopfeed 20000 > out/e2_kappa1_stopfeed.txt
./e2 97 2000 0.2 1 1 1.0 1 40000 0 1 0 out/e2_kappa1_mode0 > out/e2_kappa1_mode0.txt
for s in 4 5 6; do ./e2 97 2000 0.2 1 1 0.05 1 40000 2 $s 0 out/e2_mode2_seed$s > out/e2_mode2_seed$s.txt; done
echo done > out/e2b_done
