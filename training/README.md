# Training

## Phase I: the hover policy (`phase1_jax/`)

The filter needs one learned part: a policy that brings the vehicle from speed to a hover clear of the trees. The
shipped one, `dsrl_rescue/data/hover_td3_w128`, was trained with exactly this code (TD3 residual on a hover LQR, 4
million steps, width 128) for a command box of 0.5 to 1.5 g and 2 rad/s. **You do not need to train anything to fly.**

Train again when the vehicle cannot follow that box, or when `drone_radius`, the LQR weights or the control limits
change by much: edit `phase1_jax/task.json`, then

```bash
python3 -m venv ~/jaxenv && ~/jaxenv/bin/pip install -r training/phase1_jax/requirements.txt
PYTHON=~/jaxenv/bin/python training/phase1_jax/train.sh my_drone 128
python3 scripts/rehearse.py --config sitl_x500 policy:=$PWD/training/phase1_jax/runs/export/my_drone
```

The last line of the training compares the policy with the plain LQR; the export checks numpy against JAX. The code is
an unmodified subset of PS2-RL (package name `ps2rl`; "strike" is what that project calls this task), kept apart so
that nothing on the vehicle needs JAX.

## Phase II: a learned task policy

At present the task policy is a plain "fly to the target" (`dsrl_rescue/nominal.py`). `dsrl_rescue/env.py` is the
environment for replacing it: a batched simulation with delay, lag, wind, trees and moving obstacles and **the filter in
the loop**, so that a policy learns with the safety layer it will fly under. There is no trainer for it yet; the
docstring of `env.py` shows the interface.
