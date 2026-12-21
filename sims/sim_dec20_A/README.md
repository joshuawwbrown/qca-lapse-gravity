# Test A: clock precision ("is it integers at some base level, and would we see jagged edges?")

Plan: `/home/claude/plans/round_dec20_plan.md`, section "Version 2 after Fable critique" (A1, A4 and the static mass-precision
bounds were dropped there). Run `./run_all.sh` (about 1 minute, 2 cores; needs gcc, numpy, matplotlib).

## What is tested

The walk has no hop counter. The one number a cell applies to a packet each tick is the coin angle `theta = m f(x)`. A
finite-precision cell stores it in quanta `eps = 2^-b` rad, one register per (cell, packet kind). Two versions:

- **rounded**: apply `eps * round(theta/eps)` every tick, no memory;
- **carry**: apply `eps * floor(theta/eps)`, keep the remainder in an accumulator, add one quantum on overflow (exact 64-bit
  integer accumulator in `walk.c`).

`b` counts bits of a radian (add 2.65 for bits of a full turn).

## Files

| File | Purpose |
|---|---|
| `a_thresholds.py` | Pre-registration, written before any run; post-hoc block 1 appended after the first run of `a1_round.py`. Times and checksums in `results/thresholds_written.txt`. |
| `walk.c`, `a_lib.py`, `a_common.py` | C kernel, packet and band diagnostics, report helper. |
| `a1_round.py` | Rounded rule: free fall against bits in two geometries, redshift staircase, post-hoc noise law. |
| `a2_carry.py` | Carry rule: overlap loss against time, quantum, fraction and accumulator phases; heating; free fall. |
| `a3_budget.py` | Bit budget against tick length and the signature table (reads the two JSON files above). |
| `make_plots.py` | `plots/a_bits_vs_tick.png`, `a_round_fall.png`, `a_carry_loss.png`, `a_stair.png`. |
| `results/*_firstrun.*` | Outputs of the first runs, kept because something was corrected or added afterwards. |
| `a_arith.py`, `a_arith.txt` | Earlier quick arithmetic (includes the dropped item A1); not part of `run_all.sh`. |

## Results (all from `results/*.txt`)

Bit budget, bits of a radian needed in the coin angle:

| Constraint | Planck tick | Tick at the cell bound 8e-28 m | Per doubling of the tick |
|---|---|---|---|
| Rounded: mm clock redshift, atom-level angle (plan V2) | 159.3 | 133.7 | -1 |
| Rounded: mm clock redshift, electron angle | 141.2 | 115.6 | -1 |
| Rounded: no cliff across a 1 cm body | 123.5 | 97.9 | -1 |
| Rounded: electron angle not rounded to zero | 74.3 | 48.8 | -1 |
| Carry: 70 s matter-wave hold (loss 0.163 eps^2 per tick) | 73.6 | 60.8 | -0.5 |
| Carry: Earth heat 47 TW (heating 0.349 eps^2 hbar/tick per tick) | 149.5 | 123.9 | -1 |
| U register against clocks (no tick dependence) | 66.8 | 66.8 | 0 |
| U register, one nucleon at the Earth's radius without carry | 201.7 | 201.7 | 0 |

What jaggedness would look like:

- Rounded, tread taller than the body: no weight between treads, a kick at each; fall/exact - 1 ran from -1.0 to +3.5.
- Rounded, tread taller than an atom: clock rate against height is a staircase; two clocks on one tread show no redshift
  (measured 8.6e-4 of a quantum against 0.31 expected).
- Rounded, tread below a cell: the cell lattice aliases the staircase, so a packet does not average it away. Fall error
  about 15 x 2^-b for these packets; eta between lattice masses 0.05 and 0.0731 is 1.4e-4 at b = 14 and 5.9e-8 at b = 28,
  identical with the ring seam 8 times farther.
- Carry: every particle loses overlap at 0.16 eps^2 per tick, 97% of it to |k| > pi/4, and gains energy 0.35 eps^2 per
  tick, but only where neighbouring cells tick out of step (in step: below 0.04 eps^2 in total).
- Carry, free fall: eta = 0.14 to 0.22 x 2^-b with random start phases, 0.003 to 0.09 x 2^-b from a zero start.

## Registered expectations that failed (20 of 28 held)

- Plan: "cliff while the step exceeds the packet" as |fall error| >= 0.3 in every run: true for 89% of the 19 runs; the smallest was 0.008.
- Mine: the b >= 18 envelope is a seam artefact: wrong, the ratio with the seam 8 times farther is 1.00.
- Mine: a packet two treads wide averages the staircase to 1e-6 of a quantum: measured 1e-3.
- Mine (post-hoc block): the rounding error acts like white noise with K = 0.3 to 3 and slope -1.5 in packet size:
  K = 1.29, 0.79, 0.24 at sigma = 20, 40, 80 (slope -2.7). An explicit white error does give K = 0.83, 1.09, 1.04.
- Mine: carry loss coefficient = phi (1 - phi): that is only the floor; fractions near 1/4, 1/2, 3/4 resonate (2.58 at 1/2).
- Plan (first version): carry gives eta at the floating-point floor: it is first order in eps (3e-6 at b = 16).

## Limits

- One dimension, one packet, lattice masses 0.03 to 0.9 rad per tick; real angles are 1e-23 to 1e-17.
- The extrapolations assume the 0.16 and 0.35 coefficients hold at real angles, one packet per nucleon, and (for the 70 s
  row) dephased accumulators; accumulators created in step in the Earth's field stay in step for 2.2e29 x 2^-b s.
- The frozen-noise estimate (b > 179 if K = 1 for one nucleon) is not a bound; K falls with packet size and no 3D run exists.
- The 70 s hold, 47 TW and the 8e-28 m cell bound are taken from earlier files and were not re-checked.
