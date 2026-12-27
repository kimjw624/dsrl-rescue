# Training

## Phase I: the hover policy (`phase1_jax/`)

The filter needs a policy that brings the vehicle from speed to a hover clear of the trees. Two are shipped, both trained with
exactly this code (TD3 residual on a hover LQR, 4 million steps, width 128):

| `dsrl_rescue/data/` | for | thrust | roll / pitch, yaw rate |
|---|---|---|---|
| `hover_td3_w128` | x500 and other small drones, radius 0.35 m | 0.5 to 1.5 g | 2.0, 0.5 rad/s |
| `hover_tarot650` | the Tarot 650, radius 0.52 m | 0.8 to 1.2 g | 1.0, 0.4 rad/s |

The Tarot's limits come from its own logs: in 11 healthy flights (October and November 2026) 99 % of the roll and pitch rates
were below 1.0 rad/s, and hover took 0.64 to 0.78 of the throttle, so 1.2 g leaves the motors room for attitude control.

Train again when the vehicle, its limits or the LQR weights change (not for filter settings: the policy never sees them). Copy
`phase1_jax/tarot650.json`, edit it, then

```bash
python3 -m venv ~/jaxenv && ~/jaxenv/bin/pip install -r training/phase1_jax/requirements.txt
TASK=my_drone.json PYTHON=~/jaxenv/bin/python training/phase1_jax/train.sh my_drone 128          # half an hour on 2 CPU cores
python3 scripts/rehearse.py --config tarot650 policy:=$PWD/training/phase1_jax/runs/export/my_drone
```

It refuses to train when the hover set is not certified for the limits. The last line compares the policy with the plain LQR;
the export checks numpy against JAX. With slower rates also raise `react` in the filter: 0.1 s at 2 rad/s, 0.2 s at 1 rad/s. The
code is a subset of PS2-RL (package name `ps2rl`; "strike" is what that project calls this task), kept apart so that nothing
on the vehicle needs JAX.

## Phase II: the learned residual on the nominal controller (`phase2/`)

The nominal controller flies straight at the target. A policy adds a residual to it and learns **with the filter in the loop**
(SAC): where to go round, when to wait, and how to stay out of situations in which the filter has to step in.

```bash
python3 training/phase2/train.py --out runs/s0 --seed 0 --workers $(nproc)       # numba, numpy and jax; no GPU needed
python3 scripts/evaluate.py --out eval_policy --part tarot --n 1000 --jobs $(nproc) --policy runs/s0/policy task_tarot650
python3 scripts/rehearse.py --config tarot650 task_policy:=$PWD/runs/s0/policy
```

`runs/s0/log.csv` has the validation flights, `runs/s0/policy` the best policy so far. `evaluate.py` compares it with the straight
controller and with the shipped policy on missions it has never seen ([docs/EVALUATION.md](../docs/EVALUATION.md)). To ship it, copy
that folder to `dsrl_rescue/data/task_tarot650`.

Where the residual is added (`--kind`):

| | command | what we saw |
|---|---|---|
| `velocity` (default) | v = sat(v_nominal + residual), then the nominal velocity loop | the better one: calm, and fast by going better ways |
| `rates` | u = clip(u_nominal + residual), thrust and body rates | the form of DSRL. Learns slower, tilts more, and gains mostly by flying faster than the cruise speed |

With `velocity` the filter's go-around escapes also fly where the policy wants to go (`--no-steer` switches that off). The reward is
explained in `dsrl_rescue/env.py`, what the policy sees in `dsrl_rescue/task.py`. The guarantee does not depend on any of this: the
filter certifies a command or not, wherever it comes from.
