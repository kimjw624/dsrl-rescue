# Evaluation in simulation

`scripts/evaluate.py` flies random missions with the filter, with simpler filters and without one, always the same
missions, and writes tables with confidence intervals. **It needs no training:** the hover policy is shipped, the task
policy is a plain "fly to the target". To evaluate a **trained task policy**, go to
[The trained policy on the Tarot](#the-trained-policy-on-the-tarot).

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

Not simulated: air drag, estimator drift and resets, missed detections, motors and battery (but for the thrust limit in `tarot`). That is what SITL
([SITL.md](SITL.md)) and flights are for.

## The trained policy on the Tarot

All parts above simulate a drone with a 0.35 m circle and a command box of 0.5 to 1.5 g and 2 rad/s, and no trained task policy.
`--part tarot` flies the Tarot 650 with the filter of `config/tarot650.yaml`: 0.52 m, its own hover policy, commands within 0.8 to
1.2 g and 1.0 rad/s. This is the evaluation of a policy trained in Phase II ([training/README.md](../training/README.md)):

```bash
python3 scripts/evaluate.py --out eval_policy --part tarot --n 1000 --jobs $(nproc)                              # the shipped policy
python3 scripts/evaluate.py --out eval_policy --part tarot --n 1000 --jobs $(nproc) --policy task_tarot650 runs/s0/policy   # and your own
python3 scripts/evaluate.py --out eval_policy --report                                                         # only the tables
```

- **Scenes:** the six kinds the policy was trained on (scattered trees; dense trees; crossing obstacles, wandering obstacles and
  two pursuers among trees; dense trees with crossing obstacles), each in calm and in windy air: 12 cases. The missions themselves are
  new: seeds 100,000 on, which training, validation and tuning never used, and different ones in every case.
- **Controllers**, all on the same missions: the straight controller and the policy, each with and without the filter, and the
  planner behind the filter for comparison.
- **Result:** the table is printed at the end and stands in `report.md`; `report.png` shows it; `missions.csv` has every mission. A
  mission that does not arrive counts with 45 s. Pursuers have their own lines and are not in the overall numbers.
- A policy that was trained again under the same name is noticed and flown again; the other controllers are not.

How many missions: `--n` is per case, and ten cases are counted together.

| `--n` | missions per controller | time difference known to | 0 contacts mean a rate below | core-hours |
|---|---|---|---|---|
| 50 | 500 | ± 0.4 s | 0.60 % | 0.13 |
| 200 | 2,000 | ± 0.2 s | 0.15 % | 0.5 |
| **1000** | **10,000** | **± 0.1 s** | **0.03 %** | **2.5** |

Two policies behind the filter hardly differ in contacts (about one in a thousand missions), so compare them by time, and without the
filter by contacts. If the policies are close, train more seeds before flying more missions: the seed is the larger uncertainty.

Result of 2026-12-27 with `--n 1000`:

| | missions | mean time [s] | against straight [s] | target reached | contacts |
|---|---|---|---|---|---|
| straight controller | 10,000 | 20.2 | | 9,958 | 10 |
| **learned policy** (`task_tarot650`) | 10,000 | **17.6** | **−2.67 ± 0.08** | 9,998 | 2 |
| planner without learning, for comparison | 10,000 | 17.7 | −2.52 ± 0.08 | 9,997 | 0 |
| straight controller, no filter | 10,000 | 40.9 | | 1,345 | 8,655 |
| learned policy, no filter | 10,000 | 24.8 | | 6,849 | 3,151 |

- No contact while a certificate was valid, in 36,000 flights behind the filter (pursuers included): a rate below 0.008 % (95 %).
- The gain grows with the difficulty: 0.4 s among scattered trees, 1.9 s among dense ones, 4.7 s when obstacles also cross.
- 2 against 10 contacts, never on the same mission: exact McNemar p = 0.04. All with moving obstacles, both of the policy's with wandering ones.
- The policy never ran out of time; the straight controller did in 32 missions.
- Pursuers, 2,000 missions each: 17 contacts with the policy, 210 with the straight controller, 81 with the planner.
- **The policy needs the filter:** alone it touches something in 32 % of the missions, among dense trees with crossing obstacles in 62 %.

Result of 2026-12-25 with other missions (seeds 20000 and 20001, 800 per controller, the first four kinds of scenes only):

| task policy | mean time [s] | target reached | contacts | without the filter: contacts |
|---|---|---|---|---|
| straight at the target | 19.5 | 797 | 1 | 679 |
| **learned residual**, seed 0 (shipped as `task_tarot650`) | **16.9** | 800 | 0 | 185 |
| learned residual, seed 1 | 17.1 | 800 | 0 | 175 |
| planner without learning, for comparison | 17.3 | 798 | 1 | |

- The narrower command box costs the straight controller nothing (19.5 s against 19.6 s with the old box, 400 missions each).
- A residual on thrust and body rates instead of the velocity command (300,000 decisions): 15.5 s, but by flying up to 1.36 m/s. At the
  same top speed the velocity residual needs 15.3 s, with half the changes of the body-rate command and 18° instead of 24° of tilt.

## When is training worth it?

For time, not for safety: see the learned residual above (Phase II, [training/README.md](../training/README.md)).
Contacts while a certificate is valid cannot depend on it: the certificate checks the trajectory, not where it came from.
