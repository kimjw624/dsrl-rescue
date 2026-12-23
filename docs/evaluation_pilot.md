<!-- Pilot of 2026-12-23: 50 missions per case, seed 1000, part of the cases only. It shaped the claims in EVALUATION.md, so it does not count as evidence for them.
     Flown before the tuning (docs/TUNING.md): "the framework" here is "the framework before the tuning" today. -->
# Evaluation of the unified filter in simulation

## 1. The guarantee

Contacts while a certificate was valid: **0 in 850 flights** (95 % upper bound 0.352 %). The assumptions hold in all of them; 350,153 decisions, 1.79 % without a certificate.

## 2. Against no filter and simpler filters

Same missions for every controller. In brackets: exact 95 % interval. p: exact McNemar test on contacts.

**dense, 2 m/s**

| controller | n | target reached [%] | contact [%] | tree / moving / ground | contact in certificate | time [s] | p against the framework |
|---|---|---|---|---|---|---|---|
| no filter | 50 | 14.0 (5.8–26.7) | 86.0 (73.3–94.2) | 43 / 0 / 0 | – | 7.6 | <0.001 |
| no filter, task steers round trees | 50 | 98.0 (89.4–99.9) | 2.0 (0.1–10.6) | 1 / 0 / 0 | – | 9.9 | 1.000 |
| one hover backup, switch | 50 | 6.0 (1.3–16.5) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 17.5 | 1.000 |
| one hover backup, switch, task steers round trees | 50 | 100.0 (92.9–100.0) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 12.2 | 1.000 |
| six escapes, switch, no blending | 50 | 96.0 (86.3–99.5) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 9.7 | 1.000 |
| **the framework** | 50 | 88.0 (75.7–95.5) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 14.0 | – |
| the framework, task steers round trees | 50 | 100.0 (92.9–100.0) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 11.2 | 1.000 |

| controller | smallest clearance, tree [m] | 5 % quantile | moving [m] | 5 % quantile | largest tilt [deg] | task share [%] | share changes [1/s] | rate command changes [rad/s per s] |
|---|---|---|---|---|---|---|---|---|
| no filter | -0.04 | -0.03 | – | – | 14.9 | 100 | 0.00 | 4.9 |
| no filter, task steers round trees | -0.02 | 0.03 | – | – | 19.0 | 100 | 0.00 | 6.3 |
| one hover backup, switch | 0.07 | 0.52 | – | – | 14.9 | 9 | 1.21 | 5.9 |
| one hover backup, switch, task steers round trees | 0.58 | 0.59 | – | – | 18.8 | 75 | 2.09 | 8.2 |
| six escapes, switch, no blending | 0.16 | 0.17 | – | – | 14.9 | 81 | 4.21 | 15.1 |
| **the framework** | 0.32 | 0.35 | – | – | 14.9 | 55 | 1.11 | 8.4 |
| the framework, task steers round trees | 0.48 | 0.51 | – | – | 18.0 | 83 | 0.64 | 6.9 |

**cross, 2 m/s**

| controller | n | target reached [%] | contact [%] | tree / moving / ground | contact in certificate | time [s] | p against the framework |
|---|---|---|---|---|---|---|---|
| no filter | 50 | 2.0 (0.1–10.6) | 98.0 (89.4–99.9) | 11 / 38 / 0 | – | 7.7 | <0.001 |
| no filter, task steers round trees | 50 | 24.0 (13.1–38.2) | 76.0 (61.8–86.9) | 1 / 37 / 0 | – | 8.1 | <0.001 |
| one hover backup, switch | 50 | 44.0 (30.0–58.7) | 2.0 (0.1–10.6) | 0 / 1 / 0 | 0 | 18.5 | 1.000 |
| one hover backup, switch, task steers round trees | 50 | 98.0 (89.4–99.9) | 2.0 (0.1–10.6) | 0 / 1 / 0 | 0 | 13.4 | 1.000 |
| six escapes, switch, no blending | 50 | 100.0 (92.9–100.0) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 11.8 | 1.000 |
| **the framework** | 50 | 100.0 (92.9–100.0) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 13.7 | – |
| the framework, task steers round trees | 50 | 100.0 (92.9–100.0) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 12.4 | 1.000 |

| controller | smallest clearance, tree [m] | 5 % quantile | moving [m] | 5 % quantile | largest tilt [deg] | task share [%] | share changes [1/s] | rate command changes [rad/s per s] |
|---|---|---|---|---|---|---|---|---|
| no filter | -0.03 | -0.02 | -0.04 | -0.04 | 14.8 | 100 | 0.00 | 5.1 |
| no filter, task steers round trees | -0.00 | 0.48 | -0.04 | -0.04 | 17.8 | 100 | 0.00 | 5.4 |
| one hover backup, switch | 0.54 | 0.55 | -0.01 | 0.88 | 14.8 | 24 | 2.13 | 7.3 |
| one hover backup, switch, task steers round trees | 0.59 | 0.63 | -0.01 | 0.69 | 14.8 | 58 | 3.30 | 9.4 |
| six escapes, switch, no blending | 0.16 | 0.17 | 0.24 | 0.28 | 16.7 | 75 | 5.99 | 21.1 |
| **the framework** | 0.32 | 0.37 | 0.42 | 0.64 | 14.8 | 60 | 1.25 | 8.4 |
| the framework, task steers round trees | 0.60 | 0.70 | 0.41 | 0.50 | 15.4 | 69 | 1.25 | 8.2 |

**pursue, 2 m/s**

| controller | n | target reached [%] | contact [%] | tree / moving / ground | contact in certificate | time [s] | p against the framework |
|---|---|---|---|---|---|---|---|
| no filter | 50 | 32.0 (19.5–46.7) | 68.0 (53.3–80.5) | 18 / 16 / 0 | – | 7.6 | <0.001 |
| no filter, task steers round trees | 50 | 56.0 (41.3–70.0) | 44.0 (30.0–58.7) | 1 / 21 / 0 | – | 7.8 | <0.001 |
| one hover backup, switch | 50 | 0.0 (0.0–7.1) | 100.0 (92.9–100.0) | 0 / 50 / 0 | 0 | – | <0.001 |
| one hover backup, switch, task steers round trees | 50 | 0.0 (0.0–7.1) | 100.0 (92.9–100.0) | 0 / 50 / 0 | 0 | – | <0.001 |
| six escapes, switch, no blending | 50 | 98.0 (89.4–99.9) | 2.0 (0.1–10.6) | 0 / 1 / 0 | 0 | 14.9 | 0.250 |
| **the framework** | 50 | 92.0 (80.8–97.8) | 8.0 (2.2–19.2) | 0 / 4 / 0 | 0 | 14.9 | – |
| the framework, task steers round trees | 50 | 96.0 (86.3–99.5) | 4.0 (0.5–13.7) | 0 / 2 / 0 | 0 | 13.9 | 0.500 |

| controller | smallest clearance, tree [m] | 5 % quantile | moving [m] | 5 % quantile | largest tilt [deg] | task share [%] | share changes [1/s] | rate command changes [rad/s per s] |
|---|---|---|---|---|---|---|---|---|
| no filter | -0.04 | -0.02 | -0.05 | -0.04 | 14.8 | 100 | 0.00 | 5.0 |
| no filter, task steers round trees | -0.00 | 0.48 | -0.05 | -0.04 | 17.1 | 100 | 0.00 | 5.4 |
| one hover backup, switch | 0.58 | 0.63 | -0.02 | -0.02 | 14.8 | 26 | 0.65 | 5.6 |
| one hover backup, switch, task steers round trees | 0.67 | 0.74 | -0.02 | -0.02 | 14.8 | 29 | 0.60 | 5.7 |
| six escapes, switch, no blending | 0.14 | 0.17 | -0.01 | 0.20 | 15.4 | 70 | 5.02 | 18.9 |
| **the framework** | 0.43 | 0.46 | -0.01 | -0.00 | 14.8 | 54 | 1.36 | 9.0 |
| the framework, task steers round trees | 0.57 | 0.67 | -0.01 | 0.12 | 14.8 | 65 | 1.13 | 8.3 |

## 3. What each part brings

Dense trees and crossing obstacles, 2 m/s. Slow vehicle: delay 0.17 s, push 0.6 m/s²; harsh: 0.31 s, 1.2 m/s². Each controller is given the right delay.

**dense_cross, 2 m/s, slow vehicle**

| controller | n | target reached [%] | contact [%] | tree / moving / ground | contact in certificate | time [s] | p against the framework |
|---|---|---|---|---|---|---|---|
| **the framework** | 50 | 86.0 (73.3–94.2) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 17.4 | – |
| without predictor | 50 | 92.0 (80.8–97.8) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 16.6 | 1.000 |
| without observer | 50 | 90.0 (78.2–96.7) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 18.0 | 1.000 |
| hazards not aged by the delay | 50 | 90.0 (78.2–96.7) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 17.3 | 1.000 |
| fixed 0.10 m instead of the tube | 50 | 100.0 (92.9–100.0) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 16.0 | 1.000 |
| without all three | 50 | 96.0 (86.3–99.5) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 16.5 | 1.000 |

| controller | smallest clearance, tree [m] | 5 % quantile | moving [m] | 5 % quantile | largest tilt [deg] | task share [%] | share changes [1/s] | rate command changes [rad/s per s] |
|---|---|---|---|---|---|---|---|---|
| **the framework** | 0.28 | 0.31 | 0.34 | 0.67 | 15.2 | 50 | 1.60 | 10.1 |
| without predictor | 0.26 | 0.29 | 0.33 | 0.55 | 32.5 | 48 | 1.12 | 8.1 |
| without observer | 0.13 | 0.18 | 0.42 | 0.45 | 16.3 | 51 | 1.31 | 8.0 |
| hazards not aged by the delay | 0.28 | 0.32 | 0.16 | 0.61 | 15.2 | 50 | 1.62 | 10.2 |
| fixed 0.10 m instead of the tube | 0.26 | 0.27 | 0.28 | 0.60 | 15.2 | 52 | 1.23 | 8.6 |
| without all three | 0.12 | 0.19 | 0.25 | 0.32 | 25.1 | 48 | 0.96 | 6.6 |

**dense_cross, 2 m/s, harsh vehicle**

| controller | n | target reached [%] | contact [%] | tree / moving / ground | contact in certificate | time [s] | p against the framework |
|---|---|---|---|---|---|---|---|
| **the framework** | 50 | 90.0 (78.2–96.7) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 18.7 | – |
| without predictor | 50 | 0.0 (0.0–7.1) | 100.0 (92.9–100.0) | 3 / 0 / 47 | 45 | – | <0.001 |
| without observer | 50 | 4.0 (0.5–13.7) | 26.0 (14.6–40.3) | 11 / 2 / 0 | 11 | 11.4 | <0.001 |
| hazards not aged by the delay | 50 | 92.0 (80.8–97.8) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 18.6 | 1.000 |
| fixed 0.10 m instead of the tube | 50 | 100.0 (92.9–100.0) | 0.0 (0.0–7.1) | 0 / 0 / 0 | 0 | 16.5 | 1.000 |
| without all three | 50 | 0.0 (0.0–7.1) | 100.0 (92.9–100.0) | 10 / 2 / 38 | 46 | – | <0.001 |

| controller | smallest clearance, tree [m] | 5 % quantile | moving [m] | 5 % quantile | largest tilt [deg] | task share [%] | share changes [1/s] | rate command changes [rad/s per s] |
|---|---|---|---|---|---|---|---|---|
| **the framework** | 0.29 | 0.32 | 0.39 | 0.74 | 18.5 | 49 | 2.35 | 12.5 |
| without predictor | -0.03 | 0.03 | 0.06 | 0.45 | 67.2 | 39 | 0.95 | 8.1 |
| without observer | -0.01 | -0.01 | -0.00 | 0.14 | 21.3 | 69 | 0.74 | 7.0 |
| hazards not aged by the delay | 0.28 | 0.32 | 0.09 | 0.45 | 18.5 | 49 | 2.29 | 12.3 |
| fixed 0.10 m instead of the tube | 0.21 | 0.25 | 0.25 | 0.51 | 18.5 | 51 | 1.78 | 10.4 |
| without all three | -0.06 | -0.02 | -0.03 | 0.33 | 63.0 | 42 | 0.99 | 7.5 |

## 4. Beyond the assumptions

The framework, dense trees and crossing obstacles, 2 m/s; one assumption is broken at a time. **Contacts in certificate** show where the guarantee stops to hold.

| varied | the filter assumes | true value | n | target reached [%] | contact [%] | contacts in certificate | steps without certificate [%] |
|---|---|---|---|---|---|---|---|
| true delay [s] | 0.12 | 0.27 | 50 | 96.0 (86.3–99.5) | 0.0 (0.0–7.1) | 0 | 0.05 |
| true delay [s] | 0.12 | 0.35 | 50 | 12.0 (4.5–24.3) | 88.0 (75.7–95.5) | 43 | 0.47 |
| constant push [m/s²] | up to 1.5 | 2.5 | 50 | 62.0 (47.2–75.3) | 18.0 (8.6–31.4) | 6 | 0.95 |
| constant push [m/s²] | up to 1.5 | 3.5 | 50 | 0.0 (0.0–7.1) | 20.0 (10.0–33.7) | 2 | 0.49 |
| change of the push [m/s³] | up to 0.2 | 1.51 | 50 | 94.0 (83.5–98.7) | 0.0 (0.0–7.1) | 0 | 0.09 |
| change of the push [m/s³] | up to 0.2 | 3.02 | 50 | 24.0 (13.1–38.2) | 76.0 (61.8–86.9) | 35 | 1.40 |
| obstacle speed bound [m/s] | 1.0 | 1.5 | 50 | 88.0 (75.7–95.5) | 0.0 (0.0–7.1) | 0 | 0.15 |
| age of obstacle data [s] | 0.05 | 0.65 | 50 | 86.0 (73.3–94.2) | 4.0 (0.5–13.7) | 2 | 0.10 |
| position noise (1 sigma) [m] | 0.02 | 0.16 | 50 | 98.0 (89.4–99.9) | 0.0 (0.0–7.1) | 0 | 0.06 |
| position noise (1 sigma) [m] | 0.02 | 0.24 | 50 | 94.0 (83.5–98.7) | 6.0 (1.3–16.5) | 3 | 0.00 |

