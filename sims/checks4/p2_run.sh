#!/bin/bash
# Part 2 runs.  args of p2_debt: N T0 D c ch kappa feed sweeps mode seed cloudN outprefix [feed_stop]
# feed 1 packet/sweep for F sweeps (released at rest in the central disk), then leave alone up to 40000 sweeps.
cd ../checks4
for F in 750 1500 3000 4500 9000 18000; do
  for mode in 2 3; do
    ./p2_debt 97 2000 0.2 1 1 1.0 1 40000 $mode 1 0 out2/m${mode}_F$F $F > out2/m${mode}_F$F.txt &
  done
  wait
done
./p2_debt 97 2000 0.2 1 1 1.0 1 40000 3 2 0 out2/m3_F3000_seed2 3000 > out2/m3_F3000_seed2.txt &
./p2_debt 97 4000 0.2 1 1 1.0 1 40000 3 1 0 out2/m3_F3000_T4000 3000 > out2/m3_F3000_T4000.txt &
wait
echo done > out2/done
