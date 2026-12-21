#!/bin/bash
# Experiment 1 run matrix. c = 0.5 cells/step, so v = 0.05, 0.15, 0.3 cells/step are 0.1, 0.3, 0.6 of the T wave speed.
cd ../checks3; mkdir -p out
T=4800
for v in 0 0.05 0.15 0.3; do ./e1 0 $v 0 $T 0 0 0 out/dump_wave_g0_v$v.bin > out/wave_g0_v$v.txt 2>>out/log.txt; done
for g in 0.001 0.003 0.01 0.03 0.1; do ./e1 0 0.15 $g $T 0 0 0 out/dump_wave_g${g}_v0.15.bin > out/wave_g${g}_v0.15.txt 2>>out/log.txt; done
for v in 0 0.05 0.3; do ./e1 0 $v 0.01 $T > out/wave_g0.01_v$v.txt 2>>out/log.txt; done
./e1 0 0.15 1.25 $T > out/wave_g1.25_v0.15.txt 2>>out/log.txt
for v in 0 0.05 0.15 0.3; do ./e1 1 $v 0.2 $T 0 0 0 out/dump_diff_v$v.bin > out/diff_D0.2_v$v.txt 2>>out/log.txt; done
./e1 0 0 0 $T 1 10 0.03 > out/wave_g0_osc.txt 2>>out/log.txt
echo done >> out/log.txt
