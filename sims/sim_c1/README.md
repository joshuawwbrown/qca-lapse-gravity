# sim_c1: conflict C1, regime-G burn noise through the undamped ten-tally wave layer

Plan: `/home/claude/plans/c1_noise_plan.md` (version 2). Nothing outside this folder is modified.

| File | What it does |
|---|---|
| `c1_thresholds.py` | Expectations and pass/fail limits, written before the first run (`results/thresholds_written.txt`). |
| `c1_inputs.py` | Measured numbers used, each marked looked up, recalled or copied, with its source. |
| `c1_box.py` | The box: ten independent wave fields in Fourier space, four record sources, two energy forms, constraints. |
| `test_c1_box.py` | Fast self-checks of the box. |
| `run_sources.py` | All box runs (two processes). Writes `results/sources.json`, `results/series.npz`. |
| `c1_analyse.py` | Box results against the thresholds. Writes `results/sources.txt`, `results/verdicts.json`. |
| `c1_extrapolate.py` | SI numbers: energy against critical, detector bands, what each repair needs. Writes `results/extrapolate.txt`. |
| `c1_nosig.py` | Changed Kraus operators for the breathing record and the exact no-signalling recheck. Writes `results/nosig.txt`. |
| `c1_lag_check.py` | Side check of the delay coefficient used in the time-averaging estimate (not a model run). |
| `c1_plots.py` | Writes `plots/c1_*.png`. |
| `run_all.sh` | Everything, in order. |

`results/NOTES.txt` records two launches that were stopped and why.
