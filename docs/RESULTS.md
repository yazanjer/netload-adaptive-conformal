# RESULTS - number provenance for the Study manuscript

All reported numbers come from the run on branch **`r/final`** (results commit `4f81760`), produced by code commit
**`90d07d4`** (`configs/main.json`) on a 32-vCPU machine, 19 Dec 2026.
The branch content is copied unchanged into `results/` on `main`. Aggregates are computed by `scripts/collect.py`
(-> `results/tables/`), figures by `scripts/make_figures.py`, day counts by `scripts/sky_counts.py`.
Seeds 0-4 (adoption order = `default_rng(10000+seed)`, model seeds = seed). 15 runs per scenario = 3 forecasters x 5 seeds.
A pilot run (branch `r/main`, code `0755625`, weather not time-aligned, LSTM max 150 epochs) is superseded and not reported.

| Manuscript item | Source file | Notes |
|---|---|---|
| Records, missing customer-days, kWh/home, kWp, MD5, weather shift (-1 slot; corr 0.945 vs 0.936) | `results/data_report.json` | |
| BTM share of load (9.7%; 7.4/14.1/22.5/17.0%), midday net load (129.9 -> 127.7/74.7/7.3/51.5 kW) | `results/tables/scenario_stats.csv` (from `results/scenarios/*.json`) | identical across seeds by construction (same f0 start) |
| 316 sunny / 93 cloudy test days | `results/tables/sky_counts.json` | |
| Table 2, Sec. 4.1 (MAE, bias, raw coverage, calibration raw coverage) | `results/tables/point_by_scenario_forecaster.csv` (per run: `results/runs/*.json` -> `point_test`, `point_calib`) | |
| Table 3, abstract, Sec. 4.2-4.3, conclusion (coverage, midday, night, min slot, min 30-day, width, Winkler, sunny/cloudy) | `results/tables/main_by_scenario_method.csv` | per-forecaster: `by_scenario_forecaster_method.csv` (LSTM-Q CQR S0 = 0.849) |
| Table 4a, Holm p-values, win counts | `results/tables/paired_tests.csv` | 84 tests, Holm family |
| Table 4b, Sec. 4.4 | `results/tables/sensitivity_by_scenario_method.csv` | |
| Fig. 7, penetration-bin numbers (CQR 0.812->0.602->0.633; AgACI-HoD 0.884-0.934; widths) | `results/tables/s2_coverage_by_penetration_bin.csv` | |
| Fig. 4 (slot coverage/width) | `results/daily/*.npz` (`hour__*`), `results/intervals/S2_rapid_s0_*.npz` | |
| Fig. 5 (rolling coverage, alpha_t) | `results/daily/S2_rapid_s*_lgbm.npz` (`daily__*`, `alpha_t__*`) | |
| Fig. 6 (4-7 Mar 2013: CQR 0.57/61 kW, AgACI 0.79/287 kW, AgACI-HoD 0.90/170 kW) | `results/intervals/S2_rapid_s0_lgbm.npz` | computed in `make_figures.py::fig_example` and printed in panel titles |
| Fig. 2 (data samples) | `results/data_samples.npz` | real Ausgrid data, aggregates and 3 example homes |
| Fig. 3 (scenarios) | `results/scenarios/*_s0_series.npz` | |
| Runtime (~90 s per scenario-seed; LSTM epochs 187-243) | `results/scenarios/*.json` (`seconds`), `results/runs/*lstm.json` | |

