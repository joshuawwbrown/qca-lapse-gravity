#!/bin/bash
# Experiment 2 run matrix.  args: N T0 D c ch kappa feed sweeps mode seed cloudN outprefix [feed_stop] [v0] [Rd]
cd ../checks3; mkdir -p out
r(){ name=$1; shift; ./e2 "$@" out/e2_$name > out/e2_$name.txt; }
# A. three readings of the waiting rule, same parameters
for m in 0 1 2; do r mode$m 97 2000 0.2 1 1 0.05 1 40000 $m 1 0; done
for s in 2 3; do r mode2_seed$s 97 2000 0.2 1 1 0.05 1 40000 2 $s 0; done
# B. ambient T level
for T0 in 500 1000 4000 8000; do r T0_$T0 97 $T0 0.2 1 1 0.05 1 $((20*T0)) 2 1 0; done
# C. sharing rate
for D in 0.05 0.1; do r D_$D 97 2000 $D 1 1 0.05 1 40000 2 1 0; done
# D. cost per packet
for c in 2 4; do r c_$c 97 2000 0.2 $c 1 0.05 1 40000 2 1 0; done
# E. feed rate (same total fed)
r feed_0.25 97 2000 0.2 1 1 0.05 0.25 160000 2 1 0
r feed_4 97 2000 0.2 1 1 0.05 4 10000 2 1 0
# F. nudge strength
for k in 0.02 0.1; do r kappa_$k 97 2000 0.2 1 1 $k 1 40000 2 1 0; done
# G. bigger box
r N145 145 2000 0.2 1 1 0.05 1 40000 2 1 0
# H. (feed 20000 sweeps, then leave alone) is in run_e2b.sh: the first attempt here passed the arguments in the wrong order and fed nothing.
echo done > out/e2_done
