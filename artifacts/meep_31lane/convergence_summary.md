# 31-lane Meep convergence, 10–30 px/µm

## Setup

- Geometry: `meep_31lane_geometry.json`; density from `optimized_density.npz` (450 x 3100).
- Solves: `verify_meep_31lane.py`, 100 periods.
- 20 px/µm leg: x86 host, 8 MPI ranks, single precision.
- 30 px/µm leg: ARM host, 16 MPI ranks, single precision.
- Period-count decision: 20 px/µm input 2 `p50` is under-converged (t = 77.5, lane 2 strength 0.0143). `p100` (0.430426), `p200` (0.430629), and `p500` (0.430627630635) agree within 0.05%. Thus 50 periods is insufficient, and the chosen period count is 100 periods.
- All 7 check inputs (2, 3, 11, 12, 16, 19, 23) were rerun at 20 and 30 px/µm with 100 periods. The old 50-period `monitors_r20/` and `monitors_r30/` archives are under-converged and are not used in this report.
- Metadata check: all 14 fresh archives are shape (3, 31), all values are finite, and each archive stores its resolution (20 or 30) and 100 periods.
- 10 px/µm reference: old archives in `monitors/`. They have no resolution or periods metadata (double precision) and are shown for trend only.
- Monitors: 3 lines. The script records 31 lane amplitudes on each line.
- Lane strength: mean of the absolute peak amplitude over the 3 lines.
- Lane ratio: second lane amplitude divided by peak lane amplitude, averaged over the 3 lines.
- Lane indices below are 0-based (0 to 30).
- Correlation: mean over the 3 lines of Pearson correlation of the lane amplitudes versus 20 px/µm.

Archive folders: `monitors/` (10 px/µm, old reference), `monitors_r20_p100/` (20 px/µm, 100 periods), `monitors_r30_p100/` (30 px/µm, 100 periods).

## Acceptance rule

These limits are set before any finer solves and apply to the 20 to 30 px/µm change.
They are also recorded in the freeform core acceptance line in `configs/em_solve_plan.yaml`.

- Peak strength: within ±20%.
- Mean lane ratio: within ±15%.
- Lane order: no change, unless the swapped lane ratio is within 0.05 of the old second lane (a near tie).
- A lane flip does not count when the two lanes are within 0.05 of each other.

Under this rule, all 7 inputs pass at 100 periods.

## Precision control check

Input 2 was solved at 20 px/µm and 100 periods in both single and double precision (`monitors_r20_p100/verify_in2.npz` versus `time_conv_in2_r20/p100/verify_in2.npz`).
- Peak lane: 2 in both.
- Peak strength: 0.4304262821 (single) versus 0.4304261850 (double).
- Maximum relative difference at the peak lane: 2.36e-7.
- Maximum absolute amplitude difference over all lanes and lines: 3.45e-7.

Earlier input 16 control at 20 px/µm (`monitors_r20_single/verify_in16.npz` versus `monitors_r20/verify_in16.npz`): maximum relative difference at the peak lanes 4.0e-7; maximum absolute amplitude difference 8.1e-9.
These checks show that single precision gives the same result as double precision at the same resolution.

## Results

| Input | Resolution | Peak lane | Second lane | Mean lane ratio | Peak strength | Strength vs 20 | Ratio vs 20 | Corr vs 20 |
|---|---|---|---|---|---|---|---|---|
| 2 | 10 | 2 | 3 | 0.9623 | 0.00653 | | | |
| 2 | 20 | 2 | 3 | 0.7201 | 0.43043 | | | |
| 2 | 30 | 2 | 3 | 0.7022 | 0.43204 | +0.4% | -2.5% | 0.9999 |
| 3 | 10 | 4 | 2 | 0.5865 | 0.00681 | | | |
| 3 | 20 | 3 | 4 | 0.8501 | 0.30166 | | | |
| 3 | 30 | 3 | 4 | 0.8340 | 0.30023 | -0.5% | -1.9% | 0.9999 |
| 11 | 10 | 10 | 12 | 0.7404 | 0.00789 | | | |
| 11 | 20 | 10 | 12 | 0.6943 | 0.34729 | | | |
| 11 | 30 | 10 | 12 | 0.7014 | 0.33758 | -2.8% | +1.0% | 0.9997 |
| 12 | 10 | 12 | 11 | 0.8132 | 0.00797 | | | |
| 12 | 20 | 12 | 11 | 0.7946 | 0.33180 | | | |
| 12 | 30 | 12 | 11 | 0.7701 | 0.33620 | +1.3% | -3.1% | 0.9999 |
| 16 | 10 | 16 | 15 | 0.7408 | 0.00937 | | | |
| 16 | 20 | 16 | 15 | 0.5460 | 0.47000 | | | |
| 16 | 30 | 16 | 15 | 0.5262 | 0.47335 | +0.7% | -3.6% | 0.9998 |
| 19 | 10 | 20 | 19 | 0.8481 | 0.00662 | | | |
| 19 | 20 | 19 | 18 | 0.9117 | 0.30455 | | | |
| 19 | 30 | 19 | 18 | 0.8960 | 0.30654 | +0.7% | -1.7% | 1.0000 |
| 23 | 10 | 22 | 23 | 0.5280 | 0.00757 | | | |
| 23 | 20 | 22 | 23 | 0.6633 | 0.34362 | | | |
| 23 | 30 | 22 | 23 | 0.6996 | 0.33680 | -2.0% | +5.5% | 0.9997 |

The 10 px/µm rows come from old archives without metadata and are shown for trend only.
The second lane is the same on all three lines for every 20 and 30 px/µm row.

## Per-line lane ratios at 20 and 30 px/µm

| Input | Line ratios at 20 | Line ratios at 30 |
|---|---|---|
| 2 | 0.7168, 0.7201, 0.7234 | 0.6988, 0.7022, 0.7057 |
| 3 | 0.8509, 0.8501, 0.8493 | 0.8343, 0.8340, 0.8336 |
| 11 | 0.6960, 0.6942, 0.6926 | 0.7032, 0.7014, 0.6996 |
| 12 | 0.7883, 0.7946, 0.8009 | 0.7636, 0.7702, 0.7766 |
| 16 | 0.5446, 0.5461, 0.5472 | 0.5249, 0.5263, 0.5273 |
| 19 | 0.9116, 0.9119, 0.9116 | 0.8956, 0.8962, 0.8963 |
| 23 | 0.6718, 0.6632, 0.6551 | 0.7088, 0.6994, 0.6907 |

Line order is line 0, line 1, line 2.

## Convergence verdict

Check against the acceptance rule for the 20 to 30 px/µm change (both legs at 100 periods):

- **Input 2:** Pass. Peak lane 2 and second lane 3 stay the same. Peak strength rises by 0.4%. Mean ratio falls by 2.5%. Correlation 0.9999.
- **Input 3:** Pass. Peak lane 3 and second lane 4 stay the same. Peak strength falls by 0.5%. Mean ratio falls by 1.9%. Correlation 0.9999.
- **Input 11:** Pass. Peak lane 10 and second lane 12 stay the same. Peak strength falls by 2.8%. Mean ratio rises by 1.0%. Correlation 0.9997.
- **Input 12:** Pass. Peak lane 12 and second lane 11 stay the same. Peak strength rises by 1.3%. Mean ratio falls by 3.1%. Correlation 0.9999.
- **Input 16:** Pass. Peak lane 16 and second lane 15 stay the same. Peak strength rises by 0.7%. Mean ratio falls by 3.6%. Correlation 0.9998.
- **Input 19:** Pass. Peak lane 19 and second lane 18 stay the same. Peak strength rises by 0.7%. Mean ratio falls by 1.7%. Correlation 1.0000.
- **Input 23:** Pass. Peak lane 22 and second lane 23 stay the same. Peak strength falls by 2.0%. Mean ratio rises by 5.5%. Correlation 0.9997.

The main result: at 100 periods, the 20 to 30 px/µm change is small for all 7 inputs. Peak strength changes by 2.8% or less, mean lane ratio changes by 5.5% or less, lane order does not change, and the correlation is 0.9997 or higher. The earlier 50-period failures came from under-converged runs.

The 10 px/µm rows are still far from the 20 and 30 px/µm values for every input. Use 20 px/µm or finer for design work.
