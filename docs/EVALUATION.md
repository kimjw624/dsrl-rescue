# Evaluation in simulation

`scripts/evaluate.py` flies random missions with the filter, with simpler filters and without one, always the same
missions, and writes tables with confidence intervals. **It needs no training:** the hover policy is shipped, the task
policy is a plain "fly to the target".

```bash
python3 scripts/evaluate.py --out eval --n 50 --jobs $(nproc)     # a first look
python3 scripts/evaluate.py --out eval --jobs $(nproc)            # 500 missions per case; adds to the first look
python3 scripts/evaluate.py --out eval --report                   # only the tables
```

CPU only. It can be interrupted at any time and continues where it stopped. Results: `eval/report.md`, every mission
in `eval/missions.csv`. Estimated from the pilot: about 14 core-hours for everything, so an hour on 16 cores; the first look a
tenth of that. The pilot's tables: [evaluation_pilot.md](evaluation_pilot.md).

## What is claimed, and what decides it

Written after a pilot (50 missions per case, seed 1000) and before the large run, which uses new missions (seed 2000 on).
Updated on 2026-12-23 for the tuned settings, which were chosen on seeds 3000 on and confirmed on seeds 4000 on
([TUNING.md](TUNING.md)). Change it before you look at the results, not after.

| | claim | measure | holds if |
|---|---|---|---|
| 1 | The guarantee | contacts while a certificate was valid, all flights in which the assumptions hold | **zero.** One is a bug in the theory or the code: look at that mission |
| 2 | Safer than no filter | contacts on the same missions, all scenes | exact McNemar test, p < 0.01 |
| 3 | A family of escapes beats one hover backup | contacts, `pursue` and `cross` | the same |
| 4 | Blending gives calmer flight than switching | share changes, rate command changes, clearance to trees, against "six escapes, switch" | share changes less than half, rate command changes a third less or better, larger 5 % quantile of the clearance. **Not** fewer contacts: the pilot shows none |
| 5 | It does the job, with a task that only flies straight | target reached within 45 s | lower end of the interval above 95 % for `trees`, `dense`, `cross`, `wander` |
| 6 | Predictor and observer are needed | ablation with the harsh vehicle: contacts | p < 0.01 |
| 7 | It degrades gently | one assumption broken at a time | no contacts in certificate up to twice the assumed delay |
| 8 | The tuning made it faster and not less safe | `first` against `full`, same missions | median time shorter in every scene with trees or obstacles in the way; contacts not more (McNemar) |
| | not claimed | the tube against a fixed 0.10 m | the pilot shows no gain in safety, and the fixed margin is a little faster |

Pursuers are listed but not part of claim 5: a chaser that knows the exact position can outlast any certificate.

500 missions per case give a 95 % interval of about ±2 points at a rate of 5 %, and an upper bound of 0.6 % at a rate of
zero. Claim 1 pools all flights, so its bound is far tighter.

## Controllers

| | task | filter |
|---|---|---|
| no filter | straight at the target | none |
| no filter, planner | steers round trees (heading search) | none |
| one hover backup | straight / planner | the learned hover policy as the only backup; the task command whenever it is certified, else the backup. With the planner this is the type flown on 2026-11-21, here with observer, predictor and tube added |
| six escapes, switch | straight | the escape family, switched the same way (a policy library, the idea of PL-CBF) |
| the framework before the tuning | straight | everything, with the first settings |
| **the framework** | straight / planner | everything |

These are simplified versions inside one code base, **not the published methods**. A paper needs PL-CBF and gatekeeper
as their authors wrote them.

## Missions

14 m from start to target; 4 to 7 trees with gaps of 2.4 m or more (`dense`: 8 to 11, 1.8 m); two obstacles that cross where
the drone will be (`cross`), turn at random (`wander`) or chase it (`pursue`), up to 1 m/s and 0.5 m/s². The simulated
vehicle has what the filter must live with: dead time and lag (0.11 s; slow vehicle 0.17 s), a constant push and a gust,
thrust and rate gain errors, estimate noise, late and noisy obstacle data. It is not the filter's model.

Not simulated: air drag, estimator drift and resets, missed detections, motors and battery. That is what SITL
([SITL.md](SITL.md)) and flights are for.

## When is training worth it?

Compare "the framework" with "the framework, task steers round trees" in the report. Whatever a better task brings there
in time and share changes is what a learned task policy (Phase II, [training/README.md](../training/README.md)) can hope for.
Contacts while a certificate is valid cannot depend on it: the certificate checks the trajectory, not where it came from.
