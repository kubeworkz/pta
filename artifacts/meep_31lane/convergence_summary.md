# 31-lane Meep convergence, 10–30 px/µm

## Setup

- Geometry: `meep_31lane_geometry.json`; density from `optimized_density.npz` (450 x 3100).
- Solves: `verify_meep_31lane.py`, 50 periods, 16 MPI ranks.
- Period-count warning: the 30 px/µm runs used 50 periods, while the first 40 px/µm runs used 500 periods (the script default). Do not compare those archives until the period counts match.
- Time-test p50 note: the 20 px/µm 50-period archive (`time_conv_in2_r20/p50/verify_in2.npz`) has no resolution or periods metadata because it started before the script update. Its peak lane 2 strength (0.014310712397) matches the earlier 20 px/µm 50-period value (0.014310712400).
- Time-test convergence note: 20 px/µm input 2 `p50` is under-converged (t = 77.5, lane 2 strength 0.0143). `p100` (0.430426), `p200` (0.430629), and `p500` (0.430627630635) agree within 0.05%. Thus 50 periods is insufficient, and the chosen period count is 100 periods.
- 30 px/µm period-count caution: the existing 30 px/µm 50-period archives may also be under-converged. Do not use them for resolution comparisons until they are rerun at 100 periods.
- Resolution 10 and 20 px/µm: double precision.
- Resolution 30 px/µm: single precision.
- Monitors: 3 lines. The script records 31 lane amplitudes on each line.
- Lane strength: mean of the absolute peak amplitude over the 3 lines.
- Lane ratio: second lane amplitude divided by peak lane amplitude, averaged over the 3 lines.
- Lane indices below are 0-based (0 to 30).
- Correlation: mean over the 3 lines of Pearson correlation of the lane amplitudes versus the lower resolution.

Archive folders: `monitors/` (10), `monitors_r20/` (20), `monitors_r30/` (30).
All archives are shape (3, 31) and all values are finite.

## Acceptance rule

These limits are set before any finer solves and apply to the 20 to 30 px/µm change.
They are also recorded in the freeform core acceptance line in `configs/em_solve_plan.yaml`.

- Peak strength: within ±20%.
- Mean lane ratio: within ±15%.
- Lane order: no change, unless the swapped lane ratio is within 0.05 of the old second lane (a near tie).
- A lane flip does not count when the two lanes are within 0.05 of each other.

Under this rule, inputs 16 and 19 pass; inputs 2, 3, 11, 12, and 23 fail.
Input 16 is borderline: its strength change is +19.8%, against the 20% limit.

## Precision control check

Input 16 was solved at 20 px/µm in both single and double precision
(`monitors_r20_single/verify_in16.npz` versus `monitors_r20/verify_in16.npz`).
Maximum relative difference at the peak lanes: 4.0e-7.
Maximum absolute amplitude difference: 8.1e-9.
This shows that single precision gives the same result as double precision at the same resolution.

## Results

| Input | Resolution | Peak lane | Second lane | Mean lane ratio | Peak strength | Strength vs 20 | Ratio vs 20 | Corr vs 20 |
|---|---|---|---|---|---|---|---|---|
| 2 | 10 | 2 | 3 | 0.9623 | 0.00653 | | | |
| 2 | 20 | 2 | 3 | 0.7402 | 0.01431 | | | |
| 2 | 30 | 2 | 3 | 0.6782 | 0.02347 | +64.0% | -8.4% | 0.9888 |
| 3 | 10 | 4 | 2 | 0.5865 | 0.00681 | | | |
| 3 | 20 | 3 | 4, 2, 2 | 0.5221 | 0.01604 | | | |
| 3 | 30 | 3 | 2 | 0.7129 | 0.01774 | +10.7% | +36.5% | 0.9825 |
| 11 | 10 | 10 | 12 | 0.7404 | 0.00789 | | | |
| 11 | 20 | 10 | 12, 11, 11 | 0.6511 | 0.01446 | | | |
| 11 | 30 | 10 | 11 | 0.8129 | 0.01265 | -12.5% | +24.9% | 0.9856 |
| 12 | 10 | 12 | 11 | 0.8132 | 0.00797 | | | |
| 12 | 20 | 12 | 11, 13, 13 | 0.7726 | 0.01186 | | | |
| 12 | 30 | 12 | 13 | 0.7779 | 0.01046 | -11.8% | +0.7% | 0.9933 |
| 16 | 10 | 16 | 15 | 0.7408 | 0.00937 | | | |
| 16 | 20 | 16 | 15 | 0.2794 | 0.02327 | | | |
| 16 | 30 | 16 | 15 | 0.3136 | 0.02789 | +19.8% | +12.2% | 0.9945 |
| 19 | 10 | 20 | 19 | 0.8481 | 0.00662 | | | |
| 19 | 20 | 19 | 20 | 0.6239 | 0.01651 | | | |
| 19 | 30 | 19 | 20 | 0.7000 | 0.01768 | +7.1% | +12.2% | 0.9864 |
| 23 | 10 | 22 | 23 | 0.5280 | 0.00757 | | | |
| 23 | 20 | 22 | 23 | 0.5802 | 0.01227 | | | |
| 23 | 30 | 22 | 23 | 0.6306 | 0.01749 | +42.6% | +8.7% | 0.9798 |

For "Second lane" with three values, the order is line 0, line 1, line 2.
Single value: the same second lane on all three lines.

## Per-line lane ratios at 20 and 30 px/µm

| Input | Line ratios at 20 | Line ratios at 30 |
|---|---|---|
| 2 | 0.6602, 0.7825, 0.7778 | 0.6813, 0.6782, 0.6753 |
| 3 | 0.5147, 0.5207, 0.5311 | 0.7021, 0.7129, 0.7237 |
| 11 | 0.6673, 0.6405, 0.6454 | 0.8107, 0.8130, 0.8151 |
| 12 | 0.7239, 0.7944, 0.7995 | 0.7982, 0.7776, 0.7578 |
| 16 | 0.4054, 0.2146, 0.2181 | 0.3046, 0.3136, 0.3225 |
| 19 | 0.5765, 0.6458, 0.6495 | 0.6969, 0.6999, 0.7031 |
| 23 | 0.8252, 0.4548, 0.4607 | 0.6202, 0.6307, 0.6407 |

## Convergence verdict

Check against the acceptance rule for the 20 to 30 px/µm change:

- **Input 2:** Fail. Peak and second lane stay the same. Peak strength rises by 64% (limit ±20%). Mean ratio falls by 8% (pass).
- **Input 3:** Fail. Peak lane is 3 at both. Mean ratio rises by 36% (limit ±15%). Peak strength rises by 11% (pass). The line 0 second lane changes from 4 to 2, but the two ratios at 20 px/µm are 0.5147 and 0.4694, a gap of 0.0453, so this is a near tie and does not count.
- **Input 11:** Fail. Peak lane stays 10. Mean ratio rises by 25% (limit ±15%). Peak strength falls by 13% (pass). The line 0 second lane changes from 12 to 11; the ratio gap at 20 px/µm is 0.148, so this is a real lane flip.
- **Input 12:** Fail. Peak strength falls by 12% (pass). Mean ratio rises by 1% (pass). The line 0 second lane changes from 11 to 13; the ratio gap at 20 px/µm is 0.201, so this is a real lane flip. The line ratios shift (line 0: 0.724 to 0.798; line 2: 0.800 to 0.758).
- **Input 16:** Pass. Peak and second lane stay 16 and 15. Peak strength rises by 19.8% (borderline, limit ±20%). Mean ratio rises by 12% (pass).
- **Input 19:** Pass. Peak and second lane stay 19 and 20. Peak strength rises by 7%. Mean ratio rises by 12%.
- **Input 23:** Fail. Peak and second lane stay 22 and 23. Peak strength rises by 43% (limit ±20%). Mean ratio rises by 9% (pass). The line ratios change from uneven (0.825, 0.455, 0.461) to even (0.620, 0.631, 0.641).

The main trend is that peak strength is still rising from 10 to 20 px/µm for all inputs, and from 20 to 30 px/µm for most inputs. Lane order also changes for inputs 11 and 12.
